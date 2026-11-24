"""Tests for src/load/build_warehouse.py. Small hand-made tables and a temp DuckDB file, no real data."""
from datetime import date

import duckdb
import pandas as pd
import pytest

from src.load.build_warehouse import build_warehouse

DAY1 = date(2026, 11, 20)
DAY2 = date(2026, 11, 21)
TABLES = ["dim_country", "dim_category", "dim_nutriscore", "dim_date", "dim_product",
          "fact_product_nutrition", "ref_usda_food"]


def product(gtin, country="france", category="snacks", sugars=10.0, salt=1.0, **extra):
    row = {"gtin14": gtin, "country": country, "study_category": category, "nutriscore_grade": "c",
           "source": "off_export", "nova_group": 4, "last_modified_t": 1700000000,
           "last_modified_at": pd.Timestamp("2025-01-01", tz="UTC"), "has_issue": False,
           "product_name": f"Product {gtin}", "brands": "Brand", "quantity": "100 g",
           "energy-kcal_100g": 400.0, "fat_100g": 20.0, "saturated-fat_100g": 5.0,
           "carbohydrates_100g": 50.0, "sugars_100g": sugars, "fiber_100g": 2.0,
           "proteins_100g": 6.0, "salt_100g": salt, "sodium_100g": None if salt is None else salt / 2.5}
    row.update(extra)
    return row


def products(rows):
    return pd.DataFrame(rows)


def usda(n=3, n_issue=1):
    rows = [{"fdc_id": str(i), "description": f"FOOD {i}", "brand_owner": "Owner", "gtin14": f"{i:014d}",
             "study_category": "snacks", "energy-kcal_100g": 400.0, "fat_100g": 20.0,
             "saturated-fat_100g": 5.0, "carbohydrates_100g": 50.0, "sugars_100g": 10.0, "fiber_100g": 2.0,
             "proteins_100g": 6.0, "sodium_100g": 0.4, "salt_100g": 1.0, "has_issue": i < n_issue,
             "source": "usda", "country": "usa"} for i in range(n)]
    return pd.DataFrame(rows)


def counts(db):
    with duckdb.connect(str(db)) as con:
        return {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES}


def query(db, sql):
    with duckdb.connect(str(db)) as con:
        return con.execute(sql).fetchall()


BASIC = [product("00000000000001"), product("00000000000002", country="lebanon", category="dairies"),
         product("00000000000003", nutriscore_grade=None), product("00000000000004", category="other")]


def test_loading_twice_on_the_same_day_gives_the_same_tables(tmp_path):
    db = tmp_path / "w.duckdb"
    build_warehouse(db, products(BASIC), usda(), DAY1)
    first = counts(db)
    build_warehouse(db, products(BASIC), usda(), DAY1)
    assert counts(db) == first
    assert first["fact_product_nutrition"] == 4 and first["dim_product"] == 4
    assert query(db, "SELECT count(*) FROM load_log") == [(2,)]       # one log row per run


def test_scd2_changed_brand_gives_a_new_version(tmp_path):
    db = tmp_path / "w.duckdb"
    build_warehouse(db, products(BASIC), usda(), DAY1)
    changed = [dict(r) for r in BASIC]
    changed[0]["brands"] = "New Brand"
    entry = build_warehouse(db, products(changed), usda(), DAY2)
    assert entry["product_versions_closed"] == 1 and entry["product_versions_inserted"] == 1

    rows = query(db, """SELECT brands, valid_from, valid_to, is_current FROM dim_product
                        WHERE gtin14 = '00000000000001' ORDER BY valid_from""")
    assert rows == [("Brand", DAY1, DAY2, False), ("New Brand", DAY2, date(9999, 12, 31), True)]
    # the DAY2 fact row points to the new version, the DAY1 row keeps the old one
    facts = query(db, """SELECT f.date_key, p.brands FROM fact_product_nutrition f
                         JOIN dim_product p USING (product_key)
                         WHERE f.gtin14 = '00000000000001' ORDER BY f.date_key""")
    assert facts == [(20261120, "Brand"), (20261121, "New Brand")]
    # a re-run of DAY2 changes nothing in the history
    build_warehouse(db, products(changed), usda(), DAY2)
    assert query(db, "SELECT count(*) FROM dim_product WHERE gtin14 = '00000000000001'") == [(2,)]


def test_one_scd2_current_row_per_gtin14(tmp_path):
    db = tmp_path / "w.duckdb"
    build_warehouse(db, products(BASIC), usda(), DAY1)
    assert query(db, """SELECT count(*) FROM (SELECT gtin14 FROM dim_product WHERE is_current
                        GROUP BY gtin14 HAVING count(*) > 1)""") == [(0,)]


def test_fact_has_no_duplicate_keys(tmp_path):
    db = tmp_path / "w.duckdb"
    build_warehouse(db, products(BASIC), usda(), DAY1)
    build_warehouse(db, products(BASIC), usda(), DAY2)
    assert query(db, """SELECT count(*) FROM (SELECT 1 FROM fact_product_nutrition
                        GROUP BY date_key, product_key, country_key HAVING count(*) > 1)""") == [(0,)]


def test_every_fact_foreign_key_exists(tmp_path):
    db = tmp_path / "w.duckdb"
    build_warehouse(db, products(BASIC), usda(), DAY1)
    orphans = query(db, """
        SELECT count(*) FROM fact_product_nutrition f
        WHERE f.date_key       NOT IN (SELECT date_key FROM dim_date)
           OR f.product_key    NOT IN (SELECT product_key FROM dim_product)
           OR f.country_key    NOT IN (SELECT country_key FROM dim_country)
           OR f.category_key   NOT IN (SELECT category_key FROM dim_category)
           OR f.nutriscore_key NOT IN (SELECT nutriscore_key FROM dim_nutriscore)""")
    assert orphans == [(0,)]
    # a missing Nutri-Score is stored as 'unknown'
    assert query(db, """SELECT n.grade FROM fact_product_nutrition f JOIN dim_nutriscore n
                        USING (nutriscore_key) WHERE f.gtin14 = '00000000000003'""") == [("unknown",)]


def test_rows_with_issue_are_excluded_and_counted(tmp_path):
    db = tmp_path / "w.duckdb"
    rows = BASIC + [product("00000000000009", has_issue=True)]
    entry = build_warehouse(db, products(rows), usda(), DAY1)
    assert query(db, "SELECT count(*) FROM fact_product_nutrition WHERE gtin14 = '00000000000009'") == [(0,)]
    log_row = query(db, """SELECT products_rows_in, products_rows_loaded, products_rows_excluded_has_issue,
                                  usda_rows_in, usda_rows_loaded FROM load_log""")
    assert log_row == [(5, 4, 1, 3, 2)]
    assert entry["products_rows_in"] == entry["products_rows_loaded"] + entry["products_rows_excluded_has_issue"]


FLAGGED = BASIC + [product("00000000000009", has_issue=True)]


def test_exclude_flagged_false_loads_flagged_rows(tmp_path):
    db = tmp_path / "w.duckdb"
    entry = build_warehouse(db, products(FLAGGED), usda(n=3, n_issue=1), DAY1, exclude_flagged=False)
    assert query(db, "SELECT count(*) FROM fact_product_nutrition WHERE gtin14 = '00000000000009'") == [(1,)]
    assert query(db, """SELECT products_rows_in, products_rows_loaded, products_rows_excluded_has_issue,
                               usda_rows_in, usda_rows_loaded, usda_rows_excluded_has_issue FROM load_log""") \
        == [(5, 5, 0, 3, 3, 0)]
    assert entry["products_rows_excluded_has_issue"] == 0 and entry["usda_rows_excluded_has_issue"] == 0
    # ref_usda_food keeps the has_issue column, so flagged-but-passed foods stay visible
    assert query(db, "SELECT count(*) FROM ref_usda_food WHERE has_issue") == [(1,)]


def test_exclude_flagged_default_still_excludes(tmp_path):
    db = tmp_path / "w.duckdb"
    entry = build_warehouse(db, products(FLAGGED), usda(n=3, n_issue=1), DAY1)
    assert query(db, "SELECT count(*) FROM fact_product_nutrition WHERE gtin14 = '00000000000009'") == [(0,)]
    assert (entry["products_rows_excluded_has_issue"], entry["usda_rows_excluded_has_issue"]) == (1, 1)
    assert query(db, "SELECT count(*) FROM ref_usda_food WHERE has_issue") == [(0,)]


def test_reload_keeps_tables_owned_by_the_quality_step(tmp_path):
    db = tmp_path / "w.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE quarantine_products (gtin14 VARCHAR, quarantine_reason VARCHAR)")
        con.execute("INSERT INTO quarantine_products VALUES ('00000000000042', 'nutrient_range')")
    build_warehouse(db, products(BASIC), usda(), DAY1)
    build_warehouse(db, products(BASIC), usda(), DAY1)
    assert query(db, "SELECT * FROM quarantine_products") == [("00000000000042", "nutrient_range")]


def _snacks(country, n, start):
    return [product(f"{start + i:014d}", country=country, sugars=10.0 + i) for i in range(n)]


def _comparable(db):
    return query(db, """SELECT DISTINCT comparable_sugar FROM v_category_comparison
                        WHERE study_category = 'snacks'""")


@pytest.mark.parametrize("n_lebanon, expected", [(29, False), (30, True)])
def test_view_comparable_sugar_needs_30_values_in_both_countries(tmp_path, n_lebanon, expected):
    db = tmp_path / "w.duckdb"
    rows = _snacks("france", 40, 1000) + _snacks("lebanon", n_lebanon, 2000)
    rows += [product("00000000009999", country="lebanon", sugars=None)]     # no value: does not count
    build_warehouse(db, products(rows), usda(), DAY1)
    assert _comparable(db) == [(expected,)]
    n_with, avg = query(db, """SELECT n_with_sugars, avg_sugars_100g FROM v_category_comparison
                               WHERE study_category = 'snacks' AND country = 'Lebanon'""")[0]
    assert n_with == n_lebanon
    assert avg == pytest.approx(10.0 + (n_lebanon - 1) / 2)          # missing value not averaged as 0
