"""Extract the Open Food Facts full export: download untouched, read in chunks, keep Lebanon + France, write Parquet."""
import argparse
import hashlib
import json
import logging
import os
import re
import urllib3
import shutil
import gzip
import zlib
from datetime import date, datetime, timezone

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from dotenv import load_dotenv

from src import config

log = logging.getLogger("extract.off_export")


def get_user_agent() -> str:
    load_dotenv()
    ua = os.getenv("OFF_USER_AGENT", "")
    if not ua or "your.email" in ua:
        raise SystemExit("Put your real email in OFF_USER_AGENT in the .env file.")
    return ua

def gzip_is_valid(path) -> bool:
    """Decompress the whole file once: a damaged or spliced download fails here, not later."""
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 24):
                pass
        return True
    except (OSError, EOFError, zlib.error):
        return False


def download_export(run_dir, ua, attempts=8):
    """Save the .csv.gz untouched. Resumes only the SAME version of the file, retries, and verifies it."""
    name = "en.openfoodfacts.org.products.csv.gz"
    target = run_dir / name
    part = target.with_suffix(".part")
    meta_file = run_dir / (name + ".part.json")
    headers = {"User-Agent": ua}

    head = requests.head(config.EXPORT_URL, headers=headers, allow_redirects=True, timeout=60)
    head.raise_for_status()
    remote = {"size": int(head.headers.get("Content-Length", 0)),
              "etag": head.headers.get("ETag"),
              "last_modified": head.headers.get("Last-Modified")}
    size = remote["size"]
    version = remote["etag"] or remote["last_modified"]

    if target.exists() and size and target.stat().st_size == size:
        log.info("export already downloaded (%.2f GB), skipping", size / 1e9)
        return target

    # The export is rebuilt every day: only resume if it is still the same version.
    if part.exists():
        saved = json.loads(meta_file.read_text()) if meta_file.exists() else None
        if saved != remote:
            log.warning("the remote file changed (or its version is unknown): restarting from zero")
            part.unlink()
    meta_file.write_text(json.dumps(remote))

    for attempt in range(1, attempts + 1):
        done = part.stat().st_size if part.exists() else 0
        if size and done >= size:
            break
        req_headers = dict(headers)
        if done:
            req_headers["Range"] = f"bytes={done}-"
            if version:
                req_headers["If-Range"] = version      # if the file changed, the server sends it all again (HTTP 200)
        log.info("attempt %d: downloading from byte %d of %d", attempt, done, size)
        try:
            with requests.get(config.EXPORT_URL, headers=req_headers, stream=True, timeout=(30, 60)) as r:
                r.raise_for_status()
                mode = "ab" if (done and r.status_code == 206) else "wb"   # 200 = start over
                with open(part, mode) as f:
                    shutil.copyfileobj(r.raw, f, 1 << 20)
        except (requests.RequestException, urllib3.exceptions.HTTPError, OSError) as e:
            log.warning("download interrupted (%s), will resume", type(e).__name__)

    if size and part.stat().st_size != size:
        raise RuntimeError(f"download incomplete: {part.stat().st_size} of {size} bytes")
    part.replace(target)
    meta_file.unlink(missing_ok=True)
    log.info("checking that the file is a valid gzip (takes a minute or two)...")
    if not gzip_is_valid(target):
        target.unlink()
        raise RuntimeError("the downloaded file is damaged; it was deleted, run again")
    return target


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def keep_rows(chunk: pd.DataFrame, france_categories=None) -> pd.DataFrame:
    """Keep every Lebanese product, and French products only (optionally) in the chosen categories."""
    tags = chunk["countries_tags"].fillna("")
    lebanon = tags.str.contains(config.LEBANON_PATTERN, regex=True)
    either = tags.str.contains(config.COUNTRY_PATTERN, regex=True)
    mask = either
    if france_categories:
        cats = chunk["categories_tags"].fillna("")
        # Whole tags only: "en:beverages" must not match "en:beverages-and-beverages-preparations".
        pattern = r"(?:^|,)(?:" + "|".join(re.escape(t) for t in france_categories) + r")(?:,|$)"
        in_cat = cats.str.contains(pattern, regex=True)
        mask = lebanon | (either & in_cat)
    return chunk[mask]


def extract(gz_path, out_path, chunk_rows=100_000, limit_chunks=None, france_categories=None):
    """Read the gzip CSV in chunks; everything stays text (dtype=str) so barcodes keep their zeros."""
    reader = pd.read_csv(
        gz_path, sep="\t", compression="gzip", dtype=str,
        usecols=lambda c: c in config.WANTED_COLUMNS,
        chunksize=chunk_rows, on_bad_lines="skip",
        encoding="utf-8", encoding_errors="replace",      # <-- new: bad bytes become U+FFFD, no crash
    )
    writer, cols, rows_read, rows_kept = None, None, 0, 0
    for i, chunk in enumerate(reader, start=1):
        if limit_chunks and i > limit_chunks:
            break
        if cols is None:
            cols = list(chunk.columns)
            schema = pa.schema([(c, pa.string()) for c in cols])
            writer = pq.ParquetWriter(out_path, schema)
        rows_read += len(chunk)
        kept = keep_rows(chunk, france_categories).reindex(columns=cols)
        rows_kept += len(kept)
        if len(kept):
            writer.write_table(pa.Table.from_pandas(kept, schema=schema, preserve_index=False))
        if i % 10 == 0:
            log.info("chunk %d: read %d rows, kept %d", i, rows_read, rows_kept)
    if writer:
        writer.close()
    return rows_read, rows_kept


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--run-date", default=date.today().isoformat())
    p.add_argument("--limit-chunks", type=int, default=None, help="for quick tests only")
    p.add_argument("--no-download", action="store_true",
                   help="do not download; use the existing .csv.gz in data/raw/off/<run-date>/")
    args = p.parse_args()

    ua = get_user_agent()
    run_dir = config.RAW / "off" / args.run_date
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.no_download:
        gz = run_dir / "en.openfoodfacts.org.products.csv.gz"
        if not gz.exists():
            raise SystemExit(f"--no-download: {gz} does not exist. Run without --no-download "
                             "or use --run-date of a folder that has the export.")
        log.info("--no-download: checking that %s is a valid gzip (takes a minute or two)...", gz.name)
        if not gzip_is_valid(gz):
            raise SystemExit(f"--no-download: {gz} is not a valid gzip file (damaged or incomplete).")
    else:
        gz = download_export(run_dir, ua)
    out = run_dir / "products_lebanon_france.parquet"
    rows_read, rows_kept = extract(gz, out, limit_chunks=args.limit_chunks,
                                   france_categories=config.FRANCE_CATEGORIES)

    manifest = {
        "source": "Open Food Facts full export",
        "url": config.EXPORT_URL,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "raw_file": gz.name,
        "raw_bytes": gz.stat().st_size,
        "raw_sha256": sha256_of(gz),
        "extract_file": out.name,
        "rows_read": rows_read,
        "rows_kept": rows_kept,
        "limited_run": bool(args.limit_chunks),
        "france_categories": config.FRANCE_CATEGORIES,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("done: %s", manifest)


if __name__ == "__main__":
    main()
