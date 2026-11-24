"""Extract packaged-food nutrition from the USDA FoodData Central API."""
import argparse
import json
import logging
import os
import time
from datetime import date, datetime, timezone

import pandas as pd
import requests
from dotenv import load_dotenv

from src.config import ROOT, RAW
from src.extract.off_export import get_user_agent, sha256_of

log = logging.getLogger("usda")

URL = "https://api.nal.usda.gov/fdc/v1/foods/search"
OUT_DIR = ROOT / "data" / "extracted" / "usda"
RETRY_STATUS = {429, 500, 502, 503, 504}

# Small, documented mapping: our category -> USDA search terms.
CATEGORY_QUERIES = {
    "snacks": ["potato chips", "crackers", "cookies"],
    "dairies": ["yogurt", "cheese", "milk"],
    "cereals-and-potatoes": ["breakfast cereal", "pasta", "rice"],
    "beverages": ["soda", "fruit juice"],
    "condiments": ["ketchup", "mayonnaise", "salad dressing"],
    "spreads": ["jam", "chocolate spread", "peanut butter"],
}

# USDA nutrient number -> column (same names as the OFF side; sodium stays in mg).
NUTRIENTS = {
    "208": "energy-kcal_100g",
    "204": "fat_100g",
    "606": "saturated-fat_100g",
    "205": "carbohydrates_100g",
    "269": "sugars_100g",
    "269.3": "sugars_100g",
    "291": "fiber_100g",
    "203": "proteins_100g",
    "307": "sodium_mg_100g",
}
META = ["fdc_id", "description", "brand_owner", "brand_name", "gtin_upc", "data_type",
        "usda_category", "published_date", "modified_date", "category", "query"]
COLUMNS = META + list(dict.fromkeys(NUTRIENTS.values()))


def get_key():
    load_dotenv()
    key = os.getenv("USDA_API_KEY", "").strip()
    if not key:
        raise SystemExit("USDA_API_KEY is missing in .env")
    return key


def fetch(session, key, ua, query, page, attempts=6):
    params = {"query": query, "dataType": "Branded", "pageSize": 200, "pageNumber": page}
    for i in range(attempts):
        try:
            r = session.get(URL, params=params, timeout=60,
                            headers={"X-Api-Key": key, "User-Agent": ua})
            if r.status_code in RETRY_STATUS:
                raise requests.RequestException(f"HTTP {r.status_code}")
            if r.status_code in (400, 401, 403):
                raise RuntimeError(f"USDA refused the request (HTTP {r.status_code}): check USDA_API_KEY")
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            wait = min(60, 2 ** (i + 2))
            log.warning("request '%s' p%s failed (%s), retry in %ss", query, page, e, wait)
            time.sleep(wait)
    raise RuntimeError(f"could not fetch '{query}' page {page}")


def load_or_fetch(session, key, ua, path, query, page, pause):
    """Reuse a saved response if present (saves API quota, makes re-runs safe)."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            log.info("cached: %s", path.name)
            return data
        except json.JSONDecodeError:
            path.unlink()
    content = fetch(session, key, ua, query, page)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(content)
    tmp.replace(path)                  # raw response saved exactly as received
    time.sleep(pause)
    return json.loads(content)


def flatten(food, category, query):
    row = {
        "fdc_id": food.get("fdcId"), "description": food.get("description"),
        "brand_owner": food.get("brandOwner"), "brand_name": food.get("brandName"),
        "gtin_upc": food.get("gtinUpc"), "data_type": food.get("dataType"),
        "usda_category": food.get("foodCategory"),
        "published_date": food.get("publishedDate"), "modified_date": food.get("modifiedDate"),
        "category": category, "query": query,
    }
    for n in food.get("foodNutrients") or []:
        col = NUTRIENTS.get(str(n.get("nutrientNumber")))
        if col and n.get("value") is not None:
            row.setdefault(col, n["value"])    # first match wins
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-date", default=date.today().isoformat())
    ap.add_argument("--pages", type=int, default=2, help="pages of 200 foods per search term")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between API calls")
    ap.add_argument("--categories", nargs="+", choices=list(CATEGORY_QUERIES), default=list(CATEGORY_QUERIES),
                    help="only these categories (default: all 6)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    key, ua = get_key(), get_user_agent()
    run_dir = RAW / "usda" / args.run_date
    run_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    rows, files = [], []
    for category in args.categories:
        queries = CATEGORY_QUERIES[category]
        for q in queries:
            for page in range(1, args.pages + 1):
                path = run_dir / f"{category}__{q.replace(' ', '-')}__p{page}.json"
                data = load_or_fetch(session, key, ua, path, q, page, args.pause)
                foods = data.get("foods") or []
                rows += [flatten(f, category, q) for f in foods]
                files.append({"file": path.name, "category": category, "query": q, "page": page,
                              "foods": len(foods), "total_hits": data.get("totalHits"),
                              "bytes": path.stat().st_size, "sha256": sha256_of(path)})
                if page >= (data.get("totalPages") or 1):
                    break

    df = pd.DataFrame(rows, columns=COLUMNS).astype("string")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"usda_foods_{args.run_date}.parquet"
    df.to_parquet(out, index=False)

    per_cat = df.groupby("category")["sugars_100g"].agg(rows="size", with_sugars="count")
    log.info("rows per category:\n%s", per_cat)
    manifest = {"source": "usda_fdc_search", "url": URL, "run_at": datetime.now(timezone.utc).isoformat(),
                "run_date": args.run_date, "data_type": "Branded", "pages": args.pages, "categories": args.categories,
                "rows": len(df), "parquet": out.name, "files": files}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("done: %d rows from %d responses -> %s", len(df), len(files), out.name)


if __name__ == "__main__":
    main()