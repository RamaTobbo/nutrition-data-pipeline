"""Extract recent Lebanese products per category from the Open Food Facts search API."""
import argparse
import json
import logging
import time
from datetime import date, datetime, timezone

import pandas as pd
import requests

from src.config import ROOT, RAW, WANTED_COLUMNS
from src.extract.off_delta import to_row
from src.extract.off_export import get_user_agent, sha256_of

log = logging.getLogger("off_api")

URL = "https://world.openfoodfacts.org/api/v2/search"
OUT_DIR = ROOT / "data" / "extracted" / "off_api"
RETRY_STATUS = {429, 500, 502, 503, 504}
PAGE_SIZE = 100
CATEGORIES = ["snacks", "dairies", "cereals-and-potatoes", "beverages", "condiments", "spreads"]
FIELDS = ",".join([
    "code", "created_t", "last_modified_t", "product_name", "quantity", "brands",
    "categories_tags", "countries_tags", "nutriscore_grade", "nova_group",
    "nutriments", "nutrition",
])


def fetch(session, ua, category, page, attempts=6):
    params = {"countries_tags_en": "lebanon", "categories_tags_en": category,
              "fields": FIELDS, "page_size": PAGE_SIZE, "page": page,
              "sort_by": "last_modified_t"}
    for i in range(attempts):
        try:
            r = session.get(URL, params=params, headers={"User-Agent": ua}, timeout=60)
            if r.status_code in RETRY_STATUS:
                raise requests.RequestException(f"HTTP {r.status_code}")
            if r.status_code in (401, 403):
                raise RuntimeError(f"API refused the request (HTTP {r.status_code}): check OFF_USER_AGENT in .env")
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            wait = min(120, 5 * 2 ** i)
            log.warning("'%s' page %s failed (%s), retry in %ss", category, page, e, wait)
            time.sleep(wait)
    raise RuntimeError(f"could not fetch '{category}' page {page}")


def load_or_fetch(session, ua, path, category, page, pause):
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            log.info("cached: %s", path.name)
            return data
        except json.JSONDecodeError:
            path.unlink()
    content = fetch(session, ua, category, page)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(content)
    tmp.replace(path)                     # raw response saved exactly as received
    time.sleep(pause)                     # respect the 10 requests/minute limit
    return json.loads(content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-date", default=date.today().isoformat())
    ap.add_argument("--pages", type=int, default=2, help="pages of 100 products per category")
    ap.add_argument("--pause", type=float, default=7.0, help="seconds between API calls")
    ap.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES,
                    help="only these categories (default: all 6)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ua = get_user_agent()
    run_dir = RAW / "off_api" / args.run_date
    run_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    rows, files = [], []
    for category in args.categories:
        for page in range(1, args.pages + 1):
            path = run_dir / f"{category}__p{page}.json"
            data = load_or_fetch(session, ua, path, category, page, args.pause)
            products = data.get("products") or []
            total = data.get("count") or 0
            if page == 1 and total == 0:
                log.warning("category '%s' returned 0 products", category)
            for p in products:
                r = to_row(p, path.name)
                r["category_query"] = category
                rows.append(r)
            files.append({"file": path.name, "category": category, "page": page,
                          "products": len(products), "total_count": total,
                          "bytes": path.stat().st_size, "sha256": sha256_of(path)})
            if page * PAGE_SIZE >= total:
                break

    df = pd.DataFrame(rows, columns=WANTED_COLUMNS + ["_source_file", "category_query"]).astype("string")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"off_api_{args.run_date}.parquet"
    df.to_parquet(out, index=False)

    summary = df.groupby("category_query")["sugars_100g"].agg(rows="size", with_sugars="count")
    log.info("rows per category:\n%s", summary)
    manifest = {"source": "openfoodfacts_search_api", "url": URL,
                "run_at": datetime.now(timezone.utc).isoformat(), "run_date": args.run_date,
                "pages": args.pages, "categories": args.categories, "rows": len(df), "parquet": out.name,
                "files": files}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("done: %d rows from %d responses -> %s", len(df), len(files), out.name)


if __name__ == "__main__":
    main()