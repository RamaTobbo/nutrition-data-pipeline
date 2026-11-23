import pandas as pd
import pytest

from src.transform import clean_usda

MAPPING = pd.DataFrame({"study_category": ["dairies", "dairies", "snacks"],
                        "off_category_tag": ["en:dairies", "en:dairies", "en:snacks"],
                        "usda_category": ["Milk", "Cheese", "Chips, Pretzels & Snacks"],
                        "note": ["", "", ""]})


def clean(raw_df):
    return clean_usda.clean(raw_df, MAPPING)

COLUMNS = ["fdc_id", "description", "brand_owner", "brand_name", "gtin_upc", "data_type",
           "usda_category", "published_date", "modified_date", "category", "query",
           "energy-kcal_100g", "fat_100g", "saturated-fat_100g", "carbohydrates_100g",
           "sugars_100g", "fiber_100g", "proteins_100g", "sodium_mg_100g"]


def raw(rows):
    """Build a raw table like src/extract/usda.py writes (all text)."""
    df = pd.DataFrame(rows)
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = None
    df["category"] = df["category"].fillna("snacks")
    return df[COLUMNS].astype("string")


def test_sodium_mg_becomes_salt_g():
    df = clean(raw([{"fdc_id": "1", "gtin_upc": "032792120048", "sodium_mg_100g": "400"}]))
    assert abs(df.loc[0, "sodium_100g"] - 0.4) < 1e-9
    assert abs(df.loc[0, "salt_100g"] - 1.0) < 1e-9


def test_missing_sodium_gives_missing_salt():
    df = clean(raw([{"fdc_id": "1", "gtin_upc": "032792120048"}]))
    assert pd.isna(df.loc[0, "salt_100g"])


def test_barcode_kept_as_text_and_padded_key():
    df = clean(raw([{"fdc_id": "1", "gtin_upc": "032792120048"}]))
    assert df.loc[0, "gtin_upc"] == "032792120048"
    assert df.loc[0, "gtin14"] == "00032792120048"


def test_food_found_by_two_searches_kept_once_with_priority_category():
    df = clean(raw([
        {"fdc_id": "7", "gtin_upc": "032792120048", "category": "dairies", "query": "milk"},
        {"fdc_id": "7", "gtin_upc": "032792120048", "category": "beverages", "query": "milk drink"},
    ]))
    assert len(df) == 1
    assert df.loc[0, "search_category"] == "dairies"     # dairies comes before beverages
    assert df.loc[0, "n_study_categories"] == 2


def test_study_category_comes_from_usda_category_not_the_search_word():
    df = clean(raw([
        {"fdc_id": "1", "gtin_upc": "032792120048", "category": "dairies", "usda_category": "Milk"},
        {"fdc_id": "2", "gtin_upc": "032792120055", "category": "dairies",
         "usda_category": "Chips, Pretzels & Snacks"},     # cheese-flavoured chips found by "cheese"
        {"fdc_id": "3", "gtin_upc": "032792120062", "category": "dairies", "usda_category": "Chocolate"},
    ])).set_index("fdc_id")
    assert df.loc["1", "study_category"] == "dairies"
    assert df.loc["2", "study_category"] == "snacks"
    assert df.loc["3", "study_category"] == "other"      # not in the mapping table: not compared


def test_impossible_values_flagged_not_deleted():
    df = clean(raw([{"fdc_id": "1", "gtin_upc": "032792120048", "sugars_100g": "150",
                     "carbohydrates_100g": "60"}]))
    assert len(df) == 1
    assert "sugars_100g > 100" in df.loc[0, "quality_issues"]
    assert "sugars > carbohydrates" in df.loc[0, "quality_issues"]


def test_placeholders_become_missing():
    df = clean(raw([{"fdc_id": "1", "gtin_upc": "032792120048", "brand_name": "N/A", "description": " "}]))
    assert pd.isna(df.loc[0, "brand_name"])
    assert pd.isna(df.loc[0, "description"])


def test_rows_without_fdc_id_are_dropped_and_checked():
    rows = [{"fdc_id": str(i), "gtin_upc": "032792120048"} for i in range(9)] + [{"fdc_id": ""}]
    df = clean(raw(rows))
    assert len(df) == 9


def test_check_stops_on_duplicate_fdc_id():
    check = clean_usda.check
    good = clean(raw([{"fdc_id": "1", "gtin_upc": "032792120048"}]))
    doubled = pd.concat([good, good], ignore_index=True)
    with pytest.raises(SystemExit):
        check(raw([{"fdc_id": "1"}]), doubled)


def test_mapping_join_is_logged_with_row_counts():
    df, stg, joins, steps = clean_usda.clean_with_details(raw([
        {"fdc_id": "1", "gtin_upc": "032792120048", "usda_category": "Milk"},
        {"fdc_id": "2", "gtin_upc": "032792120055", "usda_category": "Chocolate"},
    ]), MAPPING)
    assert len(stg) == 2
    assert (joins[0]["rows_before"], joins[0]["rows_after"], joins[0]["matched"]) == (2, 2, 1)
    assert steps["after_mapping_join"] == steps["after_dedup_fdc_id"] == 2


def test_usda_category_twice_in_the_mapping_stops_the_join():
    doubled = pd.concat([MAPPING, MAPPING.iloc[[0]].assign(study_category="beverages")])
    with pytest.raises(SystemExit):
        clean_usda.clean(raw([{"fdc_id": "1", "usda_category": "Milk"}]), doubled)
