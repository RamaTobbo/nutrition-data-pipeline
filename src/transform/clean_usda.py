"""Transform step for USDA FoodData Central: staging table, then deduplication and the mapping join.

    python -m src.transform.clean_usda

A. STAGING -> data/staging/stg_usda.parquet
 1. Load every USDA extract file and turn placeholders into missing values.
 2. Keep fdc_id and gtin_upc as text; add `gtin14` (barcode padded to 14 digits),
    the same key as in clean_off.py.
 3. Convert nutrients to numbers and sodium in mg to salt in g
    (salt_100g = sodium_mg_100g / 1000 x 2.5, business rule BR5), so values compare with
    Open Food Facts.

B. CLEAN -> data/staging/usda_clean.parquet
 4. A food found by several searches appears several times: keep one row per fdc_id.
    `search_category` is the category of the search that found it (priority order of clean_off.py).
 5. `study_category` comes from USDA's own food category, through a checked join with the
    documented table mapping/category_to_usda.csv (business rule BR4; row counts before and
    after are logged in usda_clean_report.json). Keyword searches bring in wrong foods ("cheese" finds cheese
    popcorn, "milk" finds milk chocolate), so the search word is NOT used for the comparison.
    Foods whose USDA category is not in the table get "other" and are not compared.
 6. Flag impossible values in `quality_issues` with the same rules as clean_off.py
    (rows are kept; src/quality quarantines them).
 7. Stop if an fdc_id is still duplicated, or if fewer than 90% of the foods reach staging.

Missing nutrients stay missing: nothing is filled in.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from src import config
from src.transform.joins import checked_join
from src.transform.clean_off import (MIN_KEPT_SHARE, PLACEHOLDERS, STUDY_CATEGORIES,
                                     flag_issues)

log = logging.getLogger("clean_usda")

STAGING = config.ROOT / "data" / "staging"
USDA_DIR = config.ROOT / "data" / "extracted" / "usda"
MAPPING_FILE = config.ROOT / "mapping" / "category_to_usda.csv"

TEXT_COLUMNS = ["fdc_id", "description", "brand_owner", "brand_name", "gtin_upc", "data_type",
                "usda_category", "category", "query"]
NUMERIC_COLUMNS = ["energy-kcal_100g", "fat_100g", "saturated-fat_100g", "carbohydrates_100g",
                   "sugars_100g", "fiber_100g", "proteins_100g", "sodium_mg_100g"]


def load() -> pd.DataFrame:
    files = sorted(USDA_DIR.glob("*.parquet"))
    if not files:
        raise SystemExit("No USDA file found in data/extracted/usda/. Run python -m src.extract.usda first.")
    log.info("usda: %d file(s)", len(files))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for col in TEXT_COLUMNS + NUMERIC_COLUMNS + ["published_date", "modified_date"]:
        if col not in df.columns:
            df[col] = pd.NA
    return df


def load_mapping() -> pd.DataFrame:
    if not MAPPING_FILE.exists():
        raise SystemExit(f"Mapping table not found: {MAPPING_FILE}")
    return pd.read_csv(MAPPING_FILE, dtype=str)


def to_missing(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.mask(s.str.lower().isin(PLACEHOLDERS))


def stage(raw: pd.DataFrame) -> pd.DataFrame:
    """The USDA staging table: standardize, cast types, convert sodium to salt."""
    df = raw.copy()
    for col in TEXT_COLUMNS:
        df[col] = to_missing(df[col])
    df = df[df["fdc_id"].notna()]
    df["category"] = df["category"].str.lower()

    # Barcode: keep as text, add the same 14-digit key as Open Food Facts.
    digits = df["gtin_upc"].str.fullmatch(r"[0-9]+").fillna(False).astype(bool)
    df["barcode_valid"] = digits & df["gtin_upc"].str.len().isin([8, 12, 13, 14])
    df["gtin14"] = df["gtin_upc"].where(~digits, df["gtin_upc"].str.zfill(14))

    # Numbers, and sodium (mg) -> sodium and salt (g), as in Open Food Facts.
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Float64")
    df["sodium_100g"] = df["sodium_mg_100g"] / 1000
    df["salt_100g"] = df["sodium_100g"] * 2.5
    df["published_date"] = pd.to_datetime(df["published_date"], errors="coerce")
    df["modified_date"] = pd.to_datetime(df["modified_date"], errors="coerce")
    return df.reset_index(drop=True)


def clean_with_details(raw: pd.DataFrame, mapping: pd.DataFrame | None = None):
    """All cleaning steps. Returns (clean foods, staging table, join log, step counts)."""
    if mapping is None:
        mapping = load_mapping()
    stg = stage(raw)
    df = stg.copy()
    steps = {"staged": len(df)}

    # One row per food: the first study category in the priority order wins,
    # then the most recently modified record.
    rank = {cat: i for i, cat in enumerate(STUDY_CATEGORIES)}
    df["_rank"] = df["category"].map(rank).fillna(len(rank))
    df["n_study_categories"] = df.groupby("fdc_id")["category"].transform("nunique")
    df = (df.sort_values(["_rank", "modified_date"], ascending=[True, False], na_position="last")
            .drop_duplicates("fdc_id", keep="first")
            .drop(columns="_rank"))
    steps["after_dedup_fdc_id"] = len(df)
    df["search_category"] = df["category"].where(df["category"].isin(STUDY_CATEGORIES), "other")

    lookup = pd.DataFrame({
        "usda_category": mapping["usda_category"].astype("string").str.strip(),
        "study_category": mapping["study_category"].astype("string").str.strip(),
    }).dropna(subset=["usda_category"])
    df, join = checked_join(df, lookup, on="usda_category",
                            name="usda foods x mapping table", how="left")
    df["study_category"] = df["study_category"].fillna("other").astype("string")
    steps["after_mapping_join"] = len(df)

    df = flag_issues(df)
    df["source"] = "usda"
    df["country"] = "usa"
    df = df.drop(columns="category").sort_values(["study_category", "fdc_id"]).reset_index(drop=True)
    check(raw, df)
    return df, stg, [join], {k: int(v) for k, v in steps.items()}


def clean(raw: pd.DataFrame, mapping: pd.DataFrame | None = None) -> pd.DataFrame:
    """All cleaning steps on a raw USDA DataFrame (also used by the tests)."""
    return clean_with_details(raw, mapping)[0]


def check(raw: pd.DataFrame, df: pd.DataFrame) -> None:
    """Stop if the output cannot be trusted; warn about data gaps."""
    dup = df["fdc_id"].duplicated().sum()
    if dup:
        raise SystemExit(f"STOP: {dup} fdc_id values appear twice after cleaning.")
    raw_ids = to_missing(raw["fdc_id"]).dropna().nunique()
    kept = df["fdc_id"].nunique()
    if raw_ids and kept / raw_ids < MIN_KEPT_SHARE:
        raise SystemExit(f"STOP: only {kept}/{raw_ids} USDA foods ({kept / raw_ids:.1%}) reached staging, "
                         f"below {MIN_KEPT_SHARE:.0%}.")
    log.warning("usda: %d foods not in the mapping table (study_category 'other'), "
                "%d foods with no sugar value, %d with no sodium value, %d without a barcode, "
                "%d flagged for quarantine", (df["study_category"] == "other").sum(), df["sugars_100g"].isna().sum(), df["sodium_mg_100g"].isna().sum(),
                df["gtin_upc"].isna().sum(), df["has_issue"].sum())


def make_report(raw: pd.DataFrame, df: pd.DataFrame, joins: list | None = None,
                steps: dict | None = None) -> dict:
    return {
        "rows_in": int(len(raw)),
        "rows_by_step": steps or {},
        "joins": joins or [],
        "foods_in": int(to_missing(raw["fdc_id"]).dropna().nunique()),
        "rows_out": int(len(df)),
        "found_by_several_searches": int((df["n_study_categories"] > 1).sum()),
        "with_issue": int(df["has_issue"].sum()),
        "missing_pct": {c: round(float(df[c].isna().mean() * 100), 1)
                        for c in ["gtin_upc", "sugars_100g", "salt_100g", "fat_100g"]},
        "study_category": {k: int(v) for k, v in df["study_category"].value_counts().items()},
        "search_vs_study_category": {f"{a} -> {b}": int(n) for (a, b), n in
                                     df.groupby(["search_category", "study_category"]).size().items()},
        "data_type": {k: int(v) for k, v in df["data_type"].value_counts(dropna=False).items()
                      if pd.notna(k)},
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raw = load()
    log.info("rows loaded: %d", len(raw))
    df, stg, joins, steps = clean_with_details(raw)

    STAGING.mkdir(parents=True, exist_ok=True)
    stg.to_parquet(STAGING / "stg_usda.parquet", index=False)   # the staging table for this source
    log.info("wrote stg_usda.parquet (%d rows)", len(stg))
    out = STAGING / "usda_clean.parquet"
    df.to_parquet(out, index=False)
    report = make_report(raw, df, joins, steps)
    (STAGING / "usda_clean_report.json").write_text(json.dumps(report, indent=2, default=str))
    log.info("wrote %s (%d rows)", out, len(df))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
