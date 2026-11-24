"""Load the staging tables into a DuckDB star schema: data/warehouse/nutrition.duckdb

    python -m src.load.build_warehouse [--load-date YYYY-MM-DD]

Reads data/staging/products_passed.parquet and usda_passed.parquet (written by the quality step).

The database file is shared with the quality step (quarantine_products, quarantine_usda,
quality_log). This module never deletes or recreates the file and never drops a table:
it only creates its own tables if they do not exist, and replaces only ref_usda_food.

Star schema
    fact_product_nutrition   GRAIN: one row per product x country x load date
    dim_product              SCD type 2 (history of product_name, brands, quantity)
    dim_country, dim_category, dim_nutriscore, dim_date
Also
    ref_usda_food            US reference foods (replaced on every run)
    load_log                 one row per run, with row counts
    v_category_comparison, v_nutriscore_distribution   views on the latest load date

The quality step is the only gate: main() loads products_passed / usda_passed as they are
(exclude_flagged=False), so rows flagged but passed on purpose (e.g. USDA foods whose only
issue is an invalid barcode, rule BR8) are kept. build_warehouse(exclude_flagged=True), the
default, also drops rows with has_issue = True and counts them in load_log.
The whole load runs in one transaction. The fact rows of the load date are deleted and
inserted again, and dim_product is not changed by a same-day re-run, so running twice
gives the same result.
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, datetime, timezone

import duckdb
import pandas as pd

from src import config
from src.transform.clean_off import STUDY_CATEGORIES

log = logging.getLogger("load.build_warehouse")

STAGING = config.ROOT / "data" / "staging"
DB_PATH = config.ROOT / "data" / "warehouse" / "nutrition.duckdb"

COUNTRIES = {"france": "France", "lebanon": "Lebanon"}
CATEGORIES = STUDY_CATEGORIES + ["other"]
GRADES = ["a", "b", "c", "d", "e", "unknown"]
NUTRIENTS = ["energy_kcal_100g", "fat_100g", "saturated_fat_100g", "carbohydrates_100g",
             "sugars_100g", "fiber_100g", "proteins_100g", "salt_100g", "sodium_100g"]
TRACKED = ["product_name", "brands", "quantity"]      # SCD2 attributes of dim_product
PRODUCT_COLUMNS = (["gtin14", "country", "study_category", "nutriscore_grade", "source", "nova_group",
                    "last_modified_at", "has_issue"] + TRACKED + NUTRIENTS)
MIN_COMPARABLE = 30     # both countries need at least this many values in a category
OPEN_END = "9999-12-31"

DDL = f"""
CREATE TABLE IF NOT EXISTS dim_country (
    country_key INTEGER PRIMARY KEY, country VARCHAR NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS dim_category (
    category_key INTEGER PRIMARY KEY, study_category VARCHAR NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS dim_nutriscore (
    nutriscore_key INTEGER PRIMARY KEY, grade VARCHAR NOT NULL UNIQUE, sort_order INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS dim_date (
    date_key INTEGER PRIMARY KEY, date DATE NOT NULL, year INTEGER, month INTEGER,
    month_name VARCHAR, day INTEGER, day_of_week VARCHAR);
CREATE SEQUENCE IF NOT EXISTS seq_product_key START 1;
CREATE TABLE IF NOT EXISTS dim_product (
    product_key BIGINT PRIMARY KEY DEFAULT nextval('seq_product_key'),
    gtin14 VARCHAR NOT NULL, product_name VARCHAR, brands VARCHAR, quantity VARCHAR,
    row_hash VARCHAR NOT NULL, valid_from DATE NOT NULL, valid_to DATE NOT NULL,
    is_current BOOLEAN NOT NULL);
CREATE TABLE IF NOT EXISTS fact_product_nutrition (
    date_key INTEGER NOT NULL, product_key BIGINT NOT NULL, country_key INTEGER NOT NULL,
    category_key INTEGER NOT NULL, nutriscore_key INTEGER NOT NULL,
    gtin14 VARCHAR NOT NULL, source VARCHAR, nova_group INTEGER,
    {", ".join(f"{c} DOUBLE" for c in NUTRIENTS)},
    last_modified_at TIMESTAMP,
    PRIMARY KEY (date_key, product_key, country_key));
CREATE SEQUENCE IF NOT EXISTS seq_load_id START 1;
CREATE TABLE IF NOT EXISTS load_log (
    load_id BIGINT PRIMARY KEY DEFAULT nextval('seq_load_id'), load_date DATE NOT NULL,
    loaded_at TIMESTAMP NOT NULL, products_rows_in BIGINT, products_rows_loaded BIGINT,
    products_rows_excluded_has_issue BIGINT, product_versions_inserted BIGINT,
    product_versions_closed BIGINT, usda_rows_in BIGINT, usda_rows_loaded BIGINT,
    usda_rows_excluded_has_issue BIGINT);
-- older databases were created without this column
ALTER TABLE load_log ADD COLUMN IF NOT EXISTS usda_rows_excluded_has_issue BIGINT;
"""

VIEWS = f"""
CREATE OR REPLACE VIEW v_category_comparison AS
WITH latest AS (SELECT max(date_key) AS date_key FROM fact_product_nutrition),
per_group AS (
    SELECT c.country, k.study_category,
           count(*)             AS n_products,
           count(f.sugars_100g) AS n_with_sugars,
           count(f.salt_100g)   AS n_with_salt,
           avg(f.sugars_100g)   AS avg_sugars_100g,   -- avg() skips missing values
           avg(f.salt_100g)     AS avg_salt_100g
    FROM fact_product_nutrition f
    JOIN dim_country c  ON c.country_key = f.country_key
    JOIN dim_category k ON k.category_key = f.category_key
    WHERE f.date_key = (SELECT date_key FROM latest)
    GROUP BY c.country, k.study_category)
SELECT *,
       count(*) OVER w = 2 AND min(n_with_sugars) OVER w >= {MIN_COMPARABLE} AS comparable_sugar,
       count(*) OVER w = 2 AND min(n_with_salt)   OVER w >= {MIN_COMPARABLE} AS comparable_salt
FROM per_group
WINDOW w AS (PARTITION BY study_category);

CREATE OR REPLACE VIEW v_nutriscore_distribution AS
SELECT c.country, k.study_category, n.grade, count(*) AS n_products
FROM fact_product_nutrition f
JOIN dim_country c    ON c.country_key = f.country_key
JOIN dim_category k   ON k.category_key = f.category_key
JOIN dim_nutriscore n ON n.nutriscore_key = f.nutriscore_key
WHERE f.date_key = (SELECT max(date_key) FROM fact_product_nutrition)
GROUP BY c.country, k.study_category, n.grade, n.sort_order
ORDER BY c.country, k.study_category, n.sort_order;
"""


def snake(name: str) -> str:
    return name.replace("-", "_").lower()


def prepare_products(df: pd.DataFrame) -> pd.DataFrame:
    """Rename to snake_case, fix types, and map country / grade / category to the dimension values."""
    df = df.rename(columns=snake)
    missing = [c for c in PRODUCT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"products table is missing columns: {missing}")
    df = df[PRODUCT_COLUMNS].copy()

    for c in NUTRIENTS:      # Float64 keeps NaN as a real NULL in DuckDB
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Float64")
    df["nova_group"] = pd.to_numeric(df["nova_group"], errors="coerce").astype("Int64")
    for c in ["gtin14", "source", "study_category", "nutriscore_grade"] + TRACKED:
        df[c] = df[c].astype("string")
    ts = pd.to_datetime(df["last_modified_at"], utc=True, errors="coerce")
    df["last_modified_at"] = ts.dt.tz_convert(None)                     # stored as UTC
    df["has_issue"] = df["has_issue"].astype("boolean").fillna(True).astype(bool)   # unknown -> flagged

    country = df["country"].astype("string").str.strip().str.lower()
    unknown = sorted(set(country.dropna()) - set(COUNTRIES))
    if unknown or country.isna().any():
        raise ValueError(f"unexpected country values in products: {unknown or 'NULL'}")
    df["country"] = country.map(COUNTRIES)

    df["study_category"] = df["study_category"].fillna("other")
    bad_cat = sorted(set(df["study_category"]) - set(CATEGORIES))
    if bad_cat:
        raise ValueError(f"unexpected study_category values: {bad_cat}")

    grade = df["nutriscore_grade"].str.strip().str.lower()
    df["nutriscore_grade"] = grade.where(grade.isin(GRADES[:5]), "unknown")   # NULL, not-applicable...
    return df


def prepare_usda(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=snake).copy()
    for c in [c for c in NUTRIENTS + ["sodium_mg_100g"] if c in df.columns]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Float64")
    df["has_issue"] = df["has_issue"].astype("boolean").fillna(True).astype(bool)
    return df


def _run(con, sql, params=None) -> list:
    """Execute and fetch everything (DuckDB 2 wants each result finished before the next call)."""
    return con.execute(sql, params or []).fetchall()


def _count(con, sql, params=None) -> int:
    return _run(con, sql, params)[0][0]


def build_warehouse(db_path, products_df: pd.DataFrame, usda_df: pd.DataFrame, load_date: date,
                    exclude_flagged: bool = True) -> dict:
    """Load one day into the warehouse. Returns the load_log row as a dict.

    exclude_flagged=True leaves out rows with has_issue = True (counted as excluded in load_log).
    exclude_flagged=False loads them too (excluded = 0): use it when the input already went
    through the quality step.
    """
    load_date = pd.Timestamp(load_date).date()
    date_key = int(load_date.strftime("%Y%m%d"))
    products = prepare_products(products_df)
    usda = prepare_usda(usda_df)

    rows_in = len(products)
    drop = products["has_issue"] if exclude_flagged else pd.Series(False, index=products.index)
    excluded = int(drop.sum())
    good = products[~drop].drop(columns="has_issue")
    if good.duplicated(["gtin14", "country"]).any():
        raise ValueError("the same gtin14 appears twice for one country: staging should keep one row")
    log.info("products: %d rows in, %d excluded (has_issue), %d to load%s", rows_in, excluded, len(good),
             "" if exclude_flagged else " (exclude_flagged=False: the quality step is the gate)")

    con = duckdb.connect(str(db_path))
    try:
        _run(con, "BEGIN TRANSACTION")
        _run(con, DDL)

        # ---- small dimensions ----
        for i, name in enumerate(sorted(COUNTRIES.values()), start=1):
            _run(con, "INSERT INTO dim_country VALUES (?, ?) ON CONFLICT DO NOTHING", [i, name])
        for i, name in enumerate(CATEGORIES, start=1):
            _run(con, "INSERT INTO dim_category VALUES (?, ?) ON CONFLICT DO NOTHING", [i, name])
        for i, grade in enumerate(GRADES, start=1):
            _run(con, "INSERT INTO dim_nutriscore VALUES (?, ?, ?) ON CONFLICT DO NOTHING", [i, grade, i])
        _run(con, """
            INSERT INTO dim_date
            SELECT ?, d, year(d), month(d), monthname(d), day(d), dayname(d)
            FROM (SELECT CAST(? AS DATE) AS d) ON CONFLICT DO NOTHING""", [date_key, load_date])

        latest = _count(con, "SELECT max(valid_from) FROM dim_product")
        if latest is not None and load_date < latest:
            raise ValueError(f"load date {load_date} is before the last product history date {latest}; "
                             "loading the past would break the SCD2 history")

        # ---- dim_product: SCD type 2 ----
        con.register("good_rows", good)
        _run(con, """
            CREATE OR REPLACE TEMP TABLE stg_product AS
            SELECT gtin14, product_name, brands, quantity,
                   md5(to_json([product_name, brands, quantity])) AS row_hash   -- NULL != 'null'
            FROM good_rows
            QUALIFY row_number() OVER (PARTITION BY gtin14
                    ORDER BY last_modified_at DESC NULLS LAST, product_name, brands, quantity) = 1""")
        changed = """FROM stg_product s
            WHERE d.gtin14 = s.gtin14 AND d.is_current AND d.row_hash <> s.row_hash"""
        # a version that started today is corrected in place (same-day re-run)
        _run(con, f"""UPDATE dim_product d SET product_name = s.product_name, brands = s.brands,
            quantity = s.quantity, row_hash = s.row_hash {changed} AND d.valid_from = ?""", [load_date])
        closed = _count(con, f"""UPDATE dim_product d SET valid_to = ?, is_current = false
            {changed} AND d.valid_from < ?""", [load_date, load_date])
        inserted = _count(con, f"""
            INSERT INTO dim_product (gtin14, product_name, brands, quantity, row_hash,
                                     valid_from, valid_to, is_current)
            SELECT s.gtin14, s.product_name, s.brands, s.quantity, s.row_hash, ?, DATE '{OPEN_END}', true
            FROM stg_product s
            WHERE NOT EXISTS (SELECT 1 FROM dim_product d WHERE d.gtin14 = s.gtin14 AND d.is_current)""",
                          [load_date])
        log.info("dim_product: %d versions inserted, %d closed", inserted, closed)

        # ---- fact: delete this date, insert again ----
        _run(con, "DELETE FROM fact_product_nutrition WHERE date_key = ?", [date_key])
        loaded = _count(con, f"""
            INSERT INTO fact_product_nutrition
            SELECT ?, p.product_key, c.country_key, k.category_key, n.nutriscore_key,
                   g.gtin14, g.source, g.nova_group, {", ".join("g." + c for c in NUTRIENTS)},
                   g.last_modified_at
            FROM good_rows g
            JOIN dim_product p    ON p.gtin14 = g.gtin14 AND p.is_current
            JOIN dim_country c    ON c.country = g.country
            JOIN dim_category k   ON k.study_category = g.study_category
            JOIN dim_nutriscore n ON n.grade = g.nutriscore_grade""", [date_key])
        if rows_in != loaded + excluded:
            raise AssertionError(f"products: {rows_in} rows in != {loaded} loaded + {excluded} excluded")
        log.info("fact_product_nutrition: %d rows for date_key %d", loaded, date_key)

        # ---- USDA reference table ----
        con.register("usda_rows", usda)
        where = "WHERE NOT has_issue" if exclude_flagged else ""
        _run(con, f"CREATE OR REPLACE TABLE ref_usda_food AS SELECT * FROM usda_rows {where}")
        usda_loaded = _count(con, "SELECT count(*) FROM ref_usda_food")
        usda_excluded = int(usda["has_issue"].sum()) if exclude_flagged else 0
        if len(usda) != usda_loaded + usda_excluded:
            raise AssertionError(f"usda: {len(usda)} rows in != {usda_loaded} loaded + {usda_excluded} excluded")
        log.info("ref_usda_food: %d of %d rows (%d excluded)", usda_loaded, len(usda), usda_excluded)

        _run(con, VIEWS)
        entry = {"load_date": load_date, "products_rows_in": rows_in, "products_rows_loaded": loaded,
                 "products_rows_excluded_has_issue": excluded, "product_versions_inserted": inserted,
                 "product_versions_closed": closed, "usda_rows_in": len(usda), "usda_rows_loaded": usda_loaded,
                 "usda_rows_excluded_has_issue": usda_excluded}
        loaded_at = datetime.now(timezone.utc).replace(tzinfo=None)      # UTC
        _run(con, f"""INSERT INTO load_log ({", ".join(entry)}, loaded_at)
                        VALUES ({", ".join("?" * (len(entry) + 1))})""", [*entry.values(), loaded_at])
        _run(con, "COMMIT")
    except Exception:
        _run(con, "ROLLBACK")
        raise
    finally:
        con.close()
    log.info("load done: %s", entry)
    return entry


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Load data/staging into the DuckDB warehouse.")
    p.add_argument("--load-date", type=date.fromisoformat, default=date.today(),
                   help="YYYY-MM-DD (default: today)")
    args = p.parse_args()

    # The quality step writes these: rows that passed the data tests (quarantined rows are left out).
    files = {name: STAGING / f"{name}.parquet" for name in ["products_passed", "usda_passed"]}
    missing = [f.name for f in files.values() if not f.exists()]
    if missing:
        raise SystemExit(f"{', '.join(missing)} not found in {STAGING}. "
                         "Run the quality step first: python -m src.quality.run_quality")
    products = pd.read_parquet(files["products_passed"])
    usda = pd.read_parquet(files["usda_passed"])
    log.info("read %d products and %d USDA rows from %s", len(products), len(usda), STAGING)

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    # The passed files are the quality step's output: load them as they are (the quality step is the gate).
    build_warehouse(DB_PATH, products, usda, args.load_date, exclude_flagged=False)
    log.info("warehouse: %s", DB_PATH)


if __name__ == "__main__":
    main()
