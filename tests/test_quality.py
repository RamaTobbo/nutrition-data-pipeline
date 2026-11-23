"""Unit tests for the quality step (src/quality)."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from src.quality import checks as qc
from src.quality.run_quality import QualityStop, run_staging, run_warehouse


def products(n=20):
    """n valid products, alternating Lebanon / France, all snacks."""
    return pd.DataFrame([{
        "code": str(3000000000000 + i),
        "gtin14": "0" + str(3000000000000 + i),
        "country": "Lebanon" if i % 2 == 0 else "France",
        "source": "off_export",
        "product_name": f"Product {i}",
        "nutriscore_grade": "c",
        "study_category": "snacks",
        "fat_100g": 20.0, "saturated-fat_100g": 5.0, "carbohydrates_100g": 60.0,
        "sugars_100g": 30.0, "fiber_100g": 2.0, "proteins_100g": 6.0,
        "salt_100g": 0.5, "sodium_100g": 0.2,
    } for i in range(n)])


def usda(n=20):
    return pd.DataFrame([{
        "fdc_id": str(100000 + i), "description": f"Food {i}", "study_category": "dairies",
        "country": "USA", "fat_100g": 3.0, "saturated-fat_100g": 2.0,
        "carbohydrates_100g": 5.0, "sugars_100g": 5.0, "fiber_100g": 0.0,
        "proteins_100g": 3.0, "salt_100g": 0.1, "sodium_100g": 0.04,
    } for i in range(n)])


def result(report, name):
    return next(r for r in report.results if r.name == name)


# ----------------------------------------------------------------- products

def test_clean_products_pass_every_stop_and_quarantine_check():
    rep = qc.check_products(products())
    assert rep.stops == []
    assert all(r.passed for r in rep.results if r.severity == qc.QUARANTINE)
    assert len(rep.passed) == 20 and rep.quarantined.empty


def test_duplicate_barcode_in_same_country_stops():
    df = products()
    df.loc[2, "gtin14"] = df.loc[0, "gtin14"]          # both Lebanon
    assert not result(qc.check_products(df), "barcode_unique_per_country").passed


def test_same_barcode_in_two_countries_is_allowed():
    df = products()
    df.loc[1, "gtin14"] = df.loc[0, "gtin14"]          # Lebanon and France
    assert result(qc.check_products(df), "barcode_unique_per_country").passed


def test_16_digit_barcode_is_quarantined():
    df = products()
    df.loc[0, "code"] = "1234567890123456"
    rep = qc.check_products(df)
    assert rep.quarantined["quarantine_reason"].tolist() == ["barcode_format"]


def test_impossible_sugar_is_quarantined_but_missing_sugar_is_not():
    df = products()
    df.loc[0, "sugars_100g"] = 224.0
    df.loc[1, "sugars_100g"] = np.nan
    rep = qc.check_products(df)
    assert rep.quarantined["code"].tolist() == [df.loc[0, "code"]]


def test_sugars_above_carbohydrates_is_quarantined():
    df = products()
    df.loc[0, "sugars_100g"] = 70.0                    # carbs are 60
    assert "sugars_le_carbohydrates" in qc.check_products(df).quarantined["quarantine_reason"].iloc[0]


def test_saturated_fat_above_fat_is_quarantined():
    df = products()
    df.loc[0, "saturated-fat_100g"] = 25.0             # fat is 20
    assert qc.check_products(df).quarantined["quarantine_reason"].iloc[0] == "saturated_fat_le_fat"


def test_all_reasons_are_kept_when_a_row_fails_several_checks():
    df = products()
    df.loc[0, "sugars_100g"] = 150.0                   # > 100 and > carbs
    reason = qc.check_products(df).quarantined["quarantine_reason"].iloc[0]
    assert reason == "nutrient_range; sugars_le_carbohydrates"


def test_missing_name_and_odd_nutriscore_only_warn():
    df = products()
    df.loc[0, "product_name"] = None
    df.loc[1, "nutriscore_grade"] = "unknown"
    rep = qc.check_products(df)
    assert result(rep, "product_name_present").n_failed == 1
    assert result(rep, "nutriscore_values").n_failed == 1
    assert len(rep.passed) == 20                       # warnings keep the rows


def test_category_outside_the_mapping_stops():
    df = products()
    df.loc[0, "study_category"] = "meat"
    assert not result(qc.check_products(df), "relationships_category").passed


def test_other_category_and_missing_category_are_allowed():
    df = products()
    df.loc[0, "study_category"] = "other"
    df.loc[1, "study_category"] = None
    assert result(qc.check_products(df), "relationships_category").passed


def test_unknown_country_stops():
    df = products()
    df.loc[0, "country"] = "Germany"
    assert not result(qc.check_products(df), "relationships_country").passed


def test_row_counts_add_up():
    df = products()
    df.loc[0, "sugars_100g"] = 224.0
    rep = qc.check_products(df)
    assert len(rep.passed) + len(rep.quarantined) == len(df)
    assert result(rep, "row_counts_add_up").passed


def test_pass_rate_below_90_percent_stops():
    df = products()
    df.loc[0:2, "sugars_100g"] = 224.0                 # 3 of 20 = 85% pass
    assert not result(qc.check_products(df), "pass_rate").passed


def test_min_30_products_per_country_and_category():
    df = products(60)                                  # 30 Lebanon + 30 France snacks
    rep = qc.check_products(df)
    check = result(rep, "min_products_per_category")
    assert check.extra["counts"].loc["snacks", "Lebanon"] == 30
    assert "snacks" not in check.extra["too_small"]
    df.loc[0, "sugars_100g"] = np.nan                  # Lebanon drops to 29 with sugars
    assert "snacks" in result(qc.check_products(df), "min_products_per_category").extra["too_small"]


def test_missing_column_stops_instead_of_passing_silently():
    df = products().drop(columns=["country"])
    assert not result(qc.check_products(df), "relationships_country").passed


# --------------------------------------------------------------------- usda

def test_usda_checks():
    df = usda()
    df.loc[3, "study_category"] = "other"               # food group left out by the mapping
    assert qc.check_usda(df).stops == []
    df.loc[1, "fdc_id"] = df.loc[0, "fdc_id"]
    df.loc[2, "study_category"] = "meat"
    rep = qc.check_usda(df)
    assert {r.name for r in rep.stops} == {"fdc_id_unique", "relationships_category"}


# ---------------------------------------------------------------- warehouse

def build_warehouse(con):
    for key, dim in qc.FOREIGN_KEYS:
        con.execute(f"CREATE TABLE {dim} ({key} INTEGER)")
        con.execute(f"INSERT INTO {dim} VALUES (1)")
    con.execute("ALTER TABLE dim_product ADD COLUMN gtin14 VARCHAR")
    con.execute("ALTER TABLE dim_product ADD COLUMN is_current BOOLEAN")
    con.execute("UPDATE dim_product SET gtin14 = '0300', is_current = TRUE")
    con.execute("CREATE TABLE fact_product_nutrition (product_key INTEGER, country_key INTEGER, "
                "category_key INTEGER, nutriscore_key INTEGER, date_key INTEGER)")
    con.execute("INSERT INTO fact_product_nutrition VALUES (1, 1, 1, 1, 1), (1, 1, NULL, NULL, 1)")


def test_warehouse_relationships_pass_on_a_correct_star():
    con = duckdb.connect()
    build_warehouse(con)
    assert all(r.passed for r in qc.warehouse_relationships(con))


def test_fact_row_pointing_to_a_missing_category_stops():
    con = duckdb.connect()
    build_warehouse(con)
    con.execute("INSERT INTO fact_product_nutrition VALUES (1, 1, 99, 1, 1)")
    failed = [r.name for r in qc.warehouse_relationships(con) if not r.passed]
    assert failed == ["relationships_fact_dim_category"]


def test_two_current_versions_of_a_product_stops():
    con = duckdb.connect()
    build_warehouse(con)
    con.execute("INSERT INTO dim_product VALUES (2, '0300', TRUE)")
    failed = [r.name for r in qc.warehouse_relationships(con) if not r.passed]
    assert failed == ["history_one_current_version"]


# ------------------------------------------------------- end to end (files)

def write_staging(tmp_path, prod, us):
    staging = tmp_path / "staging"
    staging.mkdir()
    prod.to_parquet(staging / "products_clean.parquet", index=False)
    us.to_parquet(staging / "usda_clean.parquet", index=False)
    return staging


def test_run_staging_writes_passed_and_quarantine(tmp_path):
    prod = products()
    prod.loc[0, "sugars_100g"] = 224.0
    staging = write_staging(tmp_path, prod, usda())
    db = tmp_path / "warehouse" / "nutrition.duckdb"
    run_staging(staging, db, tmp_path / "no_mapping.csv")
    assert len(pd.read_parquet(staging / "products_passed.parquet")) == 19
    with duckdb.connect(str(db)) as con:
        assert con.execute("SELECT count(*) FROM quarantine_products").fetchone()[0] == 1
        assert con.execute("SELECT count(*) FROM quality_log").fetchone()[0] > 8
    run_staging(staging, db, tmp_path / "no_mapping.csv")   # running twice gives the same result
    with duckdb.connect(str(db)) as con:
        assert con.execute("SELECT count(*) FROM quarantine_products").fetchone()[0] == 1


def test_run_staging_stops_and_writes_no_passed_file(tmp_path):
    prod = products()
    prod.loc[0, "country"] = "Germany"
    staging = write_staging(tmp_path, prod, usda())
    with pytest.raises(QualityStop):
        run_staging(staging, tmp_path / "w.duckdb", tmp_path / "no_mapping.csv")
    assert not (staging / "products_passed.parquet").exists()


def test_run_warehouse_stops_on_orphan(tmp_path):
    db = tmp_path / "w.duckdb"
    with duckdb.connect(str(db)) as con:
        build_warehouse(con)
        con.execute("INSERT INTO fact_product_nutrition VALUES (7, 1, 1, 1, 1)")
    with pytest.raises(QualityStop):
        run_warehouse(db)
"""Unit tests for the quality step (src/quality)."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from src.quality import checks as qc
from src.quality.run_quality import QualityStop, run_staging, run_warehouse


def products(n=20):
    """n valid products, alternating Lebanon / France, all snacks."""
    return pd.DataFrame([{
        "code": str(3000000000000 + i),
        "gtin14": "0" + str(3000000000000 + i),
        "country": "Lebanon" if i % 2 == 0 else "France",
        "source": "off_export",
        "product_name": f"Product {i}",
        "nutriscore_grade": "c",
        "study_category": "snacks",
        "fat_100g": 20.0, "saturated-fat_100g": 5.0, "carbohydrates_100g": 60.0,
        "sugars_100g": 30.0, "fiber_100g": 2.0, "proteins_100g": 6.0,
        "salt_100g": 0.5, "sodium_100g": 0.2,
    } for i in range(n)])


def usda(n=20):
    return pd.DataFrame([{
        "fdc_id": str(100000 + i), "description": f"Food {i}", "study_category": "dairies",
        "country": "USA", "fat_100g": 3.0, "saturated-fat_100g": 2.0,
        "carbohydrates_100g": 5.0, "sugars_100g": 5.0, "fiber_100g": 0.0,
        "proteins_100g": 3.0, "salt_100g": 0.1, "sodium_100g": 0.04,
    } for i in range(n)])


def result(report, name):
    return next(r for r in report.results if r.name == name)


# ----------------------------------------------------------------- products

def test_clean_products_pass_every_stop_and_quarantine_check():
    rep = qc.check_products(products())
    assert rep.stops == []
    assert all(r.passed for r in rep.results if r.severity == qc.QUARANTINE)
    assert len(rep.passed) == 20 and rep.quarantined.empty


def test_duplicate_barcode_in_same_country_stops():
    df = products()
    df.loc[2, "gtin14"] = df.loc[0, "gtin14"]          # both Lebanon
    assert not result(qc.check_products(df), "barcode_unique_per_country").passed


def test_same_barcode_in_two_countries_is_allowed():
    df = products()
    df.loc[1, "gtin14"] = df.loc[0, "gtin14"]          # Lebanon and France
    assert result(qc.check_products(df), "barcode_unique_per_country").passed


def test_16_digit_barcode_is_quarantined():
    df = products()
    df.loc[0, "code"] = "1234567890123456"
    rep = qc.check_products(df)
    assert rep.quarantined["quarantine_reason"].tolist() == ["barcode_format"]


def test_impossible_sugar_is_quarantined_but_missing_sugar_is_not():
    df = products()
    df.loc[0, "sugars_100g"] = 224.0
    df.loc[1, "sugars_100g"] = np.nan
    rep = qc.check_products(df)
    assert rep.quarantined["code"].tolist() == [df.loc[0, "code"]]


def test_sugars_above_carbohydrates_is_quarantined():
    df = products()
    df.loc[0, "sugars_100g"] = 70.0                    # carbs are 60
    assert "sugars_le_carbohydrates" in qc.check_products(df).quarantined["quarantine_reason"].iloc[0]


def test_saturated_fat_above_fat_is_quarantined():
    df = products()
    df.loc[0, "saturated-fat_100g"] = 25.0             # fat is 20
    assert qc.check_products(df).quarantined["quarantine_reason"].iloc[0] == "saturated_fat_le_fat"


def test_all_reasons_are_kept_when_a_row_fails_several_checks():
    df = products()
    df.loc[0, "sugars_100g"] = 150.0                   # > 100 and > carbs
    reason = qc.check_products(df).quarantined["quarantine_reason"].iloc[0]
    assert reason == "nutrient_range; sugars_le_carbohydrates"


def test_missing_name_and_odd_nutriscore_only_warn():
    df = products()
    df.loc[0, "product_name"] = None
    df.loc[1, "nutriscore_grade"] = "unknown"
    rep = qc.check_products(df)
    assert result(rep, "product_name_present").n_failed == 1
    assert result(rep, "nutriscore_values").n_failed == 1
    assert len(rep.passed) == 20                       # warnings keep the rows


def test_category_outside_the_mapping_stops():
    df = products()
    df.loc[0, "study_category"] = "meat"
    assert not result(qc.check_products(df), "relationships_category").passed


def test_other_category_and_missing_category_are_allowed():
    df = products()
    df.loc[0, "study_category"] = "other"
    df.loc[1, "study_category"] = None
    assert result(qc.check_products(df), "relationships_category").passed


def test_unknown_country_stops():
    df = products()
    df.loc[0, "country"] = "Germany"
    assert not result(qc.check_products(df), "relationships_country").passed


def test_row_counts_add_up():
    df = products()
    df.loc[0, "sugars_100g"] = 224.0
    rep = qc.check_products(df)
    assert len(rep.passed) + len(rep.quarantined) == len(df)
    assert result(rep, "row_counts_add_up").passed


def test_pass_rate_below_90_percent_stops():
    df = products()
    df.loc[0:2, "sugars_100g"] = 224.0                 # 3 of 20 = 85% pass
    assert not result(qc.check_products(df), "pass_rate").passed


def test_min_30_products_per_country_and_category():
    df = products(60)                                  # 30 Lebanon + 30 France snacks
    rep = qc.check_products(df)
    check = result(rep, "min_products_per_category")
    assert check.extra["counts"].loc["snacks", "Lebanon"] == 30
    assert "snacks" not in check.extra["too_small"]
    df.loc[0, "sugars_100g"] = np.nan                  # Lebanon drops to 29 with sugars
    assert "snacks" in result(qc.check_products(df), "min_products_per_category").extra["too_small"]


def test_missing_column_stops_instead_of_passing_silently():
    df = products().drop(columns=["country"])
    assert not result(qc.check_products(df), "relationships_country").passed


# --------------------------------------------------------------------- usda

def test_usda_checks():
    df = usda()
    df.loc[3, "study_category"] = "other"               # food group left out by the mapping
    assert qc.check_usda(df).stops == []
    df.loc[1, "fdc_id"] = df.loc[0, "fdc_id"]
    df.loc[2, "study_category"] = "meat"
    rep = qc.check_usda(df)
    assert {r.name for r in rep.stops} == {"fdc_id_unique", "relationships_category"}


# ---------------------------------------------------------------- warehouse

def build_warehouse(con):
    for key, dim in qc.FOREIGN_KEYS:
        con.execute(f"CREATE TABLE {dim} ({key} INTEGER)")
        con.execute(f"INSERT INTO {dim} VALUES (1)")
    con.execute("ALTER TABLE dim_product ADD COLUMN gtin14 VARCHAR")
    con.execute("ALTER TABLE dim_product ADD COLUMN is_current BOOLEAN")
    con.execute("UPDATE dim_product SET gtin14 = '0300', is_current = TRUE")
    con.execute("CREATE TABLE fact_product_nutrition (product_key INTEGER, country_key INTEGER, "
                "category_key INTEGER, nutriscore_key INTEGER, date_key INTEGER)")
    con.execute("INSERT INTO fact_product_nutrition VALUES (1, 1, 1, 1, 1), (1, 1, NULL, NULL, 1)")


def test_warehouse_relationships_pass_on_a_correct_star():
    con = duckdb.connect()
    build_warehouse(con)
    assert all(r.passed for r in qc.warehouse_relationships(con))


def test_fact_row_pointing_to_a_missing_category_stops():
    con = duckdb.connect()
    build_warehouse(con)
    con.execute("INSERT INTO fact_product_nutrition VALUES (1, 1, 99, 1, 1)")
    failed = [r.name for r in qc.warehouse_relationships(con) if not r.passed]
    assert failed == ["relationships_fact_dim_category"]


def test_two_current_versions_of_a_product_stops():
    con = duckdb.connect()
    build_warehouse(con)
    con.execute("INSERT INTO dim_product VALUES (2, '0300', TRUE)")
    failed = [r.name for r in qc.warehouse_relationships(con) if not r.passed]
    assert failed == ["history_one_current_version"]


# ------------------------------------------------------- end to end (files)

def write_staging(tmp_path, prod, us):
    staging = tmp_path / "staging"
    staging.mkdir()
    prod.to_parquet(staging / "products_clean.parquet", index=False)
    us.to_parquet(staging / "usda_clean.parquet", index=False)
    return staging


def test_run_staging_writes_passed_and_quarantine(tmp_path):
    prod = products()
    prod.loc[0, "sugars_100g"] = 224.0
    staging = write_staging(tmp_path, prod, usda())
    db = tmp_path / "warehouse" / "nutrition.duckdb"
    run_staging(staging, db, tmp_path / "no_mapping.csv")
    assert len(pd.read_parquet(staging / "products_passed.parquet")) == 19
    with duckdb.connect(str(db)) as con:
        assert con.execute("SELECT count(*) FROM quarantine_products").fetchone()[0] == 1
        assert con.execute("SELECT count(*) FROM quality_log").fetchone()[0] > 8
    run_staging(staging, db, tmp_path / "no_mapping.csv")   # running twice gives the same result
    with duckdb.connect(str(db)) as con:
        assert con.execute("SELECT count(*) FROM quarantine_products").fetchone()[0] == 1


def test_run_staging_stops_and_writes_no_passed_file(tmp_path):
    prod = products()
    prod.loc[0, "country"] = "Germany"
    staging = write_staging(tmp_path, prod, usda())
    with pytest.raises(QualityStop):
        run_staging(staging, tmp_path / "w.duckdb", tmp_path / "no_mapping.csv")
    assert not (staging / "products_passed.parquet").exists()


def test_run_warehouse_stops_on_orphan(tmp_path):
    db = tmp_path / "w.duckdb"
    with duckdb.connect(str(db)) as con:
        build_warehouse(con)
        con.execute("INSERT INTO fact_product_nutrition VALUES (7, 1, 1, 1, 1)")
    with pytest.raises(QualityStop):
        run_warehouse(db)


def test_rows_flagged_by_cleaning_are_quarantined():
    df = products()
    df["has_issue"] = False
    df["quality_issues"] = ""
    df.loc[0, ["has_issue", "quality_issues"]] = [True, "barcode_invalid"]
    q = qc.check_products(df).quarantined
    assert q["quarantine_reason"].tolist() == ["cleaning_flags"]
    assert q["quality_issues"].tolist() == ["barcode_invalid"]   # the cleaning reason is kept
