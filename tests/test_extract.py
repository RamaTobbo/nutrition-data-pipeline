import gzip
import json
import time

import pandas as pd

from src.extract import off_api, off_delta, usda
from src.extract.off_export import keep_rows


# ---------- nutrients_100g: old and new Open Food Facts formats ----------
def test_nutrients_old_format_is_returned_as_is():
    p = {"nutriments": {"sugars_100g": 5.0}}
    assert off_delta.nutrients_100g(p) == {"sugars_100g": 5.0}


def test_nutrients_new_format_reads_per_100g_values():
    p = {"nutrition": {"input_sets": [{
        "preparation": "as_sold", "per": "100g",
        "nutrients": {"sugars": {"value": 12.5}, "salt": {"value_computed": 2.3}}}]}}
    assert off_delta.nutrients_100g(p) == {"sugars_100g": 12.5, "salt_100g": 2.3}


def test_nutrients_ignores_per_serving_sets():
    p = {"nutrition": {"input_sets": [{
        "preparation": "as_sold", "per": "serving",
        "nutrients": {"sugars": {"value": 99}}}]}}
    assert off_delta.nutrients_100g(p) == {}


def test_nutrients_empty_product():
    assert off_delta.nutrients_100g({}) == {}


# ---------- to_row ----------
def test_to_row_joins_lists_and_keeps_missing_as_none():
    row = off_delta.to_row({"code": "0012", "countries_tags": ["en:lebanon", "en:egypt"]}, "f.json.gz")
    assert row["code"] == "0012"                       # barcode stays text
    assert row["countries_tags"] == "en:lebanon,en:egypt"
    assert row["product_name"] is None
    assert row["_source_file"] == "f.json.gz"


# ---------- watermark and overlap window ----------
def test_select_files_first_run_uses_days_back():
    now = time.time()
    files = [("old", 0, int(now - 10 * 86400)), ("recent", 0, int(now - 3600))]
    chosen = off_delta.select_files(files, None, overlap_hours=24, days=7)
    assert [f[0] for f in chosen] == ["recent"]


def test_select_files_later_run_uses_overlap_window():
    w = 1_000_000
    files = [("too_old", 0, w - 90_000), ("in_overlap", 0, w - 3_600), ("new", 0, w + 86_400)]
    chosen = off_delta.select_files(files, w, overlap_hours=24, days=7)
    assert [f[0] for f in chosen] == ["in_overlap", "new"]


def test_watermark_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(off_delta, "STATE_FILE", tmp_path / "state" / "wm.json")
    assert off_delta.read_watermark() is None
    off_delta.write_watermark(123)
    assert off_delta.read_watermark() == 123


# ---------- extract_file end to end (no network) ----------
def test_extract_file_filters_countries_and_keeps_barcode_text(tmp_path, monkeypatch):
    monkeypatch.setattr(off_delta, "OUT_DIR", tmp_path / "out")
    def nut(v):
        return {"input_sets": [{"preparation": "as_sold", "per": "100g",
                                "nutrients": {"sugars": {"value": v}}}]}
    lines = [
        json.dumps({"code": "0012345678905", "countries_tags": ["en:lebanon"], "nutrition": nut(10)}),
        json.dumps({"code": "3017620422003", "countries_tags": ["en:france"], "nutrition": nut(56)}),
        json.dumps({"code": "4001234567890", "countries_tags": ["en:germany"], "nutrition": nut(1)}),
        "this is not json",
    ]
    path = tmp_path / "openfoodfacts_products_1_2.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\n".join(lines))
    res = off_delta.extract_file(path)
    assert (res["rows_read"], res["bad_lines"], res["rows_kept"]) == (3, 1, 2)
    assert res["lebanon_rows"] == 1 and res["rows_with_sugars"] == 2
    df = pd.read_parquet(tmp_path / "out" / res["parquet"])
    assert "0012345678905" in df["code"].tolist()      # leading zero preserved


# ---------- bulk export filter ----------
def test_keep_rows_keeps_only_lebanon_and_france():
    chunk = pd.DataFrame({
        "code": ["1", "2", "3", "4"],
        "countries_tags": ["en:lebanon", "en:france", "en:germany", "en:france,en:lebanon"],
        "categories_tags": ["en:snacks"] * 4,
    })
    assert keep_rows(chunk)["code"].tolist() == ["1", "2", "4"]


def _keep_with_france_categories(countries, categories):
    from src.config import FRANCE_CATEGORIES
    chunk = pd.DataFrame({"code": ["1"], "countries_tags": [countries], "categories_tags": [categories]})
    return len(keep_rows(chunk, FRANCE_CATEGORIES)) == 1


def test_keep_rows_france_in_listed_category_is_kept():
    assert _keep_with_france_categories("en:france", "en:plant-based-foods,en:snacks,en:sweet-snacks")


def test_keep_rows_france_in_other_category_is_dropped():
    assert not _keep_with_france_categories("en:france", "en:meats,en:sausages")


def test_keep_rows_lebanon_without_category_is_kept():
    assert _keep_with_france_categories("en:lebanon", None)


def test_keep_rows_both_countries_counts_as_lebanese():
    assert _keep_with_france_categories("en:france,en:lebanon", "en:meats")


def test_keep_rows_category_must_match_whole_tag():
    chunk = pd.DataFrame({"code": ["1"], "countries_tags": ["en:france"],
                          "categories_tags": ["en:beverages-and-beverages-preparations"]})
    assert len(keep_rows(chunk, ["en:beverages"])) == 0


def test_keep_rows_whole_tag_among_others_is_kept():
    assert _keep_with_france_categories("en:france", "en:snacks,en:salty-snacks")


# ---------- USDA ----------
def test_usda_flatten_maps_nutrient_numbers():
    food = {"fdcId": 1, "description": "X", "foodNutrients": [
        {"nutrientNumber": "269", "value": 12.5},
        {"nutrientNumber": "269.3", "value": 99},          # second sugar entry must not overwrite
        {"nutrientNumber": "307", "value": 400},
        {"nutrientNumber": "999", "value": 1},             # unknown nutrient is ignored
    ]}
    row = usda.flatten(food, "snacks", "crackers")
    assert row["sugars_100g"] == 12.5
    assert row["sodium_mg_100g"] == 400
    assert row["category"] == "snacks" and row["fdc_id"] == 1
    assert 999 not in row and "999" not in row


def test_category_mapping_is_consistent_between_sources():
    assert set(usda.CATEGORY_QUERIES) == set(off_api.CATEGORIES)
    assert all(queries for queries in usda.CATEGORY_QUERIES.values())