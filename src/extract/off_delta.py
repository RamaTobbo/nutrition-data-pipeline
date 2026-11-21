"""Incremental extract of Open Food Facts daily delta files (Lebanon + France)."""
import argparse
import gzip
import json
import logging
import re
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from src.config import ROOT, RAW, WANTED_COLUMNS
from src.extract.off_export import get_user_agent, gzip_is_valid, sha256_of

log = logging.getLogger("off_delta")

BASE = "https://static.openfoodfacts.org/data/delta/"
DELTA_RAW = RAW / "off_delta"                      # untouched downloads
OUT_DIR = ROOT / "data" / "extracted" / "off_delta"  # one parquet per delta file
STATE_FILE = ROOT / "data" / "state" / "off_delta_watermark.json"
NAME_RE = re.compile(r"openfoodfacts_products_(\d+)_(\d+)\.json\.gz")
KEEP_COUNTRIES = {"en:lebanon", "en:france"}


def read_watermark():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())["watermark"]
    return None


def write_watermark(value):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"watermark": value,
                               "updated_at": datetime.now(timezone.utc).isoformat()}))
    tmp.replace(STATE_FILE)  # atomic: never a half-written state file


def list_files(ua):
    text = requests.get(BASE + "index.txt", headers={"User-Agent": ua}, timeout=60).text
    files = []
    for name in text.split():
        m = NAME_RE.fullmatch(name)
        if m:
            files.append((name, int(m.group(1)), int(m.group(2))))
    return sorted(files, key=lambda f: f[2])  # oldest first


def select_files(files, watermark, overlap_hours, days):
    if watermark is None:
        cutoff = time.time() - days * 86400            # first run: last N days
    else:
        cutoff = watermark - overlap_hours * 3600      # later runs: overlap window
    return [f for f in files if f[2] > cutoff]


def download(name, ua, attempts=5):
    DELTA_RAW.mkdir(parents=True, exist_ok=True)
    path = DELTA_RAW / name
    if path.exists() and gzip_is_valid(path):
        log.info("already downloaded: %s", name)
        return path
    part = path.with_suffix(path.suffix + ".part")
    for i in range(attempts):
        try:
            with requests.get(BASE + name, headers={"User-Agent": ua},
                              stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            part.replace(path)
            if not gzip_is_valid(path):
                path.unlink()
                raise OSError("downloaded file is damaged")
            return path
        except (requests.RequestException, OSError) as e:
            wait = 2 ** (i + 1)
            log.warning("download %s failed (%s), retry in %ss", name, e, wait)
            time.sleep(wait)
    raise RuntimeError(f"could not download {name}")

def nutrients_100g(p):
    """Return {'sugars_100g': 6.5, ...} from either the old or the new product format."""
    old = p.get("nutriments") or {}
    if old:
        return old
    nut = p.get("nutrition") or {}
    sets = []
    if isinstance(nut.get("aggregated_set"), dict):
        sets.append(nut["aggregated_set"])
    sets += [s for s in (nut.get("input_sets") or []) if isinstance(s, dict)]
    for s in sets:
        if s.get("per") not in (None, "100g"):
            continue
        if s.get("preparation") not in (None, "as_sold"):
            continue
        out = {}
        for name, d in (s.get("nutrients") or {}).items():
            if isinstance(d, dict):
                v = d.get("value", d.get("value_computed"))
                if v is not None:
                    out[name + "_100g"] = v
        if out:
            return out
    return {}

def to_row(p, source_file):
    nutr = nutrients_100g(p)
    row = {}
    for col in WANTED_COLUMNS:
        v = p.get(col) if col in p else nutr.get(col)
        if isinstance(v, list):
            v = ",".join(str(x) for x in v)   # same shape as the export: "en:a,en:b"
        row[col] = None if v is None else str(v)
    row["_source_file"] = source_file
    return row


def extract_file(path):
    rows, read, bad = [], 0, 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                p = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            read += 1
            if KEEP_COUNTRIES & set(p.get("countries_tags") or []):
                rows.append(to_row(p, path.name))
    df = pd.DataFrame(rows, columns=WANTED_COLUMNS + ["_source_file"]).astype("string")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / path.name.replace(".json.gz", ".parquet")
    df.to_parquet(out, index=False)             # overwritten on re-run -> idempotent
    sugar = int(df["sugars_100g"].notna().sum()) if len(df) else 0
    lebanon = int(df["countries_tags"].str.contains("en:lebanon", na=False).sum()) if len(df) else 0
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_of(path),
            "rows_read": read, "bad_lines": bad, "rows_kept": len(df),
            "lebanon_rows": lebanon, "rows_with_sugars": sugar, "parquet": out.name}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7, help="first run only: how many days back")
    ap.add_argument("--overlap-hours", type=int, default=24)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ua = get_user_agent()
    watermark = read_watermark()
    log.info("watermark: %s", watermark)
    todo = select_files(list_files(ua), watermark, args.overlap_hours, args.days)
    log.info("%d delta file(s) to process", len(todo))

    results = []
    for name, start, end in todo:
        path = download(name, ua)
        res = extract_file(path)
        res.update(start=start, end=end)
        results.append(res)
        log.info("%s", res)
        time.sleep(1)

    if results:
        new_wm = max(r["end"] for r in results)
        manifest = {"source": "openfoodfacts_delta", "run_at": datetime.now(timezone.utc).isoformat(),
                    "watermark_before": watermark, "watermark_after": new_wm,
                    "overlap_hours": args.overlap_hours, "files": results}
        mdir = DELTA_RAW / "manifests"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / f"run_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.json").write_text(
            json.dumps(manifest, indent=2))
        write_watermark(max(new_wm, watermark or 0))   # only after everything succeeded
        log.info("done. watermark is now %s", new_wm)
    else:
        log.info("nothing new")


if __name__ == "__main__":
    main()