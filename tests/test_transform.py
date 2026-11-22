"""Tests for src/transform/clean_off.py. No network, no real data: a tiny fake table."""
import pandas as pd
import pytest

from src import config
from src.transform import clean_off
from src.transform.clean_off import clean


def raw(rows):
    """Build a raw table like the extract step writes (all text)."""
    df = pd.DataFrame(rows)
    for col in config.WANTED_COLUMNS + ["source"]:
        if col not in df.columns:
            df[col] = None
    df["source"] = df["source"].fillna("off_export")
    return df.astype("string")


def test_product_in_both_countries_counts_as_lebanon():
    df = clean(raw([{"code": "5281023000023", "countries_tags": "en:france,en:lebanon", "last_modified_t": "100"}]))
    assert list(df["country"]) == ["lebanon"]
    assert df["sold_in_both"].all()


def test_product_in_both_countries_split_when_switched_on(monkeypatch):
    monkeypatch.setattr(clean_off, "SPLIT_BOTH_COUNTRIES", True)
    df = clean(raw([{"code": "5281023000023", "countries_tags": "en:france,en:lebanon", "last_modified_t": "100"}]))
    assert sorted(df["country"]) == ["france", "lebanon"]


def test_other_countries_are_dropped():
    rows = [{"code": str(5281023000000 + i), "countries_tags": "en:lebanon", "last_modified_t": "1"}
            for i in range(9)]
    rows.append({"code": "4000000000000", "countries_tags": "en:germany", "last_modified_t": "1"})
    df = clean(raw(rows))
    assert set(df["country"]) == {"lebanon"}
    assert len(df) == 9


def test_keep_latest_version_per_barcode_and_country():
    df = clean(raw([
        {"code": "5281023000023", "countries_tags": "en:lebanon", "last_modified_t": "100", "sugars_100g": "5"},
        {"code": "5281023000023", "countries_tags": "en:lebanon", "last_modified_t": "200", "sugars_100g": "7",
         "source": "off_delta"},
    ]))
    assert len(df) == 1
    assert df.loc[0, "sugars_100g"] == 7
    assert df.loc[0, "source"] == "off_delta"


def test_same_product_with_and_without_leading_zeros_is_one_product():
    df = clean(raw([
        {"code": "0054074200", "countries_tags": "en:lebanon", "last_modified_t": "100"},
        {"code": "54074200", "countries_tags": "en:lebanon", "last_modified_t": "200", "source": "off_api"},
    ]))
    assert len(df) == 1
    assert df.loc[0, "gtin14"] == "00000054074200"


def test_barcode_keeps_leading_zeros():
    df = clean(raw([{"code": "0788930470833", "countries_tags": "en:lebanon", "last_modified_t": "1"}]))
    assert df.loc[0, "code"] == "0788930470833"


def test_placeholders_become_missing():
    df = clean(raw([{"code": "5281023000023", "countries_tags": "en:lebanon", "last_modified_t": "1",
                     "nutriscore_grade": "unknown", "brands": "  ", "product_name": "."}]))
    assert pd.isna(df.loc[0, "nutriscore_grade"])
    assert pd.isna(df.loc[0, "brands"])
    assert pd.isna(df.loc[0, "product_name"])


def test_nutriscore_is_lowercase_a_to_e():
    df = clean(raw([
        {"code": "1111111111116", "countries_tags": "en:lebanon", "last_modified_t": "1", "nutriscore_grade": "B"},
        {"code": "2222222222222", "countries_tags": "en:lebanon", "last_modified_t": "1", "nutriscore_grade": "z"},
    ]))
    assert set(df["nutriscore_grade"].dropna()) == {"b"}


def test_impossible_values_are_flagged_not_deleted():
    df = clean(raw([{"code": "0417296003", "countries_tags": "en:france", "last_modified_t": "1",
                     "sugars_100g": "224", "carbohydrates_100g": "50"}]))
    assert len(df) == 1
    assert "sugars_100g > 100" in df.loc[0, "quality_issues"]
    assert "sugars > carbohydrates" in df.loc[0, "quality_issues"]


def test_missing_value_is_not_an_issue():
    df = clean(raw([{"code": "5281023000023", "countries_tags": "en:lebanon", "last_modified_t": "1"}]))
    assert not df.loc[0, "has_issue"]


def test_missing_salt_stays_missing():
    df = clean(raw([{"code": "5281023000023", "countries_tags": "en:lebanon", "last_modified_t": "1",
                     "sodium_100g": "0.4"}]))
    assert pd.isna(df.loc[0, "salt_100g"])


def test_invalid_barcode_is_flagged():
    df = clean(raw([{"code": "1234567890123456", "countries_tags": "en:lebanon", "last_modified_t": "1"}]))
    assert "invalid barcode" in df.loc[0, "quality_issues"]


def test_stop_if_too_few_barcodes_reach_staging():
    rows = [{"code": str(1000000000000 + i), "countries_tags": "en:lebanon", "last_modified_t": "1"}
            for i in range(5)]
    rows += [{"code": str(2000000000000 + i), "countries_tags": "en:germany", "last_modified_t": "1"}
             for i in range(5)]
    with pytest.raises(SystemExit):
        clean(raw(rows))


def test_one_study_category_per_product():
    df = clean(raw([
        {"code": "1111111111116", "countries_tags": "en:lebanon", "last_modified_t": "1",
         "categories_tags": "en:beverages,en:dairies,en:milks"},
        {"code": "2222222222222", "countries_tags": "en:lebanon", "last_modified_t": "1",
         "categories_tags": "en:snacks,en:salty-snacks"},
        {"code": "3333333333333", "countries_tags": "en:lebanon", "last_modified_t": "1",
         "categories_tags": "en:frozen-foods"},
    ])).set_index("code")
    assert df.loc["1111111111116", "study_category"] == "dairies"      # dairies comes before beverages
    assert df.loc["1111111111116", "n_study_categories"] == 2
    assert df.loc["2222222222222", "study_category"] == "snacks"
    assert df.loc["3333333333333", "study_category"] == "other"


def test_arabic_name_detected():
    df = clean(raw([{"code": "5285004340139", "countries_tags": "en:lebanon", "last_modified_t": "1",
                     "product_name": "عبد الكريم"}]))
    assert df.loc[0, "name_has_arabic"]
