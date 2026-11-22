"""

What it does, in order:
 1. Load the bulk export, the delta files and the API pulls; add a `source` column.
 2. Turn placeholders ("unknown", "not-applicable", "", ...) into real missing values.
 3. Keep the barcode as text (`code`) and add `gtin14`, the barcode left-padded
    to 14 digits (the standard GS1 form), so the same product matches across sources.
 4. Country: see SPLIT_BOTH_COUNTRIES below.
 5. Keep only the latest version per barcode and country (highest last_modified_t).
 6. Convert nutrients to numbers and timestamps to dates.
 7. Clean Nutri-Score (a-e) and NOVA group (1-4).
 8. Flag impossible values in `quality_issues` (rows are kept; src/quality quarantines them).
 9. Give each product exactly one of the 6 study categories, or "other".
10. Stop if a barcode is duplicated in a country, or if fewer than 90% of the
    raw barcodes reach staging.

Missing nutrients stay missing: nothing is filled in.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from src import config

log = logging.getLogger("clean_off")

STAGING = config.ROOT / "data" / "staging"
EXTRACTED = config.ROOT / "data" / "extracted"


STUDY_CATEGORIES = ["snacks", "dairies", "cereals-and-potatoes", "beverages", "condiments", "spreads"]

# Country rule for a product tagged with BOTH Lebanon and France:
#   True  -> one row for Lebanon and one row for France (it is on both shelves)
#   False -> counted as Lebanon only (team rule 6: "tagged Lebanon -> Lebanon, otherwise France")
SPLIT_BOTH_COUNTRIES = False

MIN_KEPT_SHARE = 0.90   # stop if fewer than 90% of raw barcodes reach staging

PLACEHOLDERS = {"", ".", "n", "-", "unknown", "not-applicable", "not applicable",
                "none", "null", "nan", "n/a"}

GRAM_COLUMNS = ["fat_100g", "saturated-fat_100g", "carbohydrates_100g", "sugars_100g",
                "fiber_100g", "proteins_100g", "salt_100g", "sodium_100g"]
NUMERIC_COLUMNS = ["energy-kcal_100g"] + GRAM_COLUMNS
TEXT_COLUMNS = ["code", "product_name", "quantity", "brands", "categories_en",
                "categories_tags", "countries_en", "countries_tags", "nutriscore_grade", "nova_group"]

# Used when two sources have the same product with the same timestamp.
SOURCE_PRIORITY = {"off_delta": 0, "off_api": 1, "off_export": 2}

COUNTRIES = {
    "lebanon": r"(?:^|,)en:lebanon(?:,|$)",
    "france": r"(?:^|,)en:france(?:,|$)",
}


# ---------------------------------------------------------------- loading
def latest_export() -> Path | None:
    files = sorted(config.RAW.glob("off/*/products_lebanon_france.parquet"))
    return files[-1] if files else None


def load_sources() -> pd.DataFrame:
    parts = []
    export = latest_export()
    if export is None:
        raise SystemExit("No export found in data/raw/off/*/products_lebanon_france.parquet. "
                         "Run the extract step first (python -m src.extract.off_export).")
    log.info("export: %s", export)
    parts.append(pd.read_parquet(export).assign(source="off_export"))

    for name in ["off_delta", "off_api"]:
        files = sorted((EXTRACTED / name).glob("*.parquet"))
        log.info("%s: %d file(s)", name, len(files))
        for f in files:
            parts.append(pd.read_parquet(f).assign(source=name))

    df = pd.concat(parts, ignore_index=True)
   
    for col in config.WANTED_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[config.WANTED_COLUMNS + ["source"]]


# ---------------------------------------------------------------- cleaning steps
def to_missing(s: pd.Series) -> pd.Series:
    """Strip text and turn placeholders into real missing values."""
    s = s.astype("string").str.strip()
    return s.mask(s.str.lower().isin(PLACEHOLDERS))


def add_gtin14(df: pd.DataFrame) -> pd.DataFrame:
    """Keep `code` as it is; add `gtin14` for matching and `barcode_valid`."""
    digits = df["code"].str.fullmatch(r"[0-9]+").fillna(False).astype(bool)
    length = df["code"].str.len()
    df["barcode_valid"] = digits & length.isin([8, 12, 13, 14])
    df["gtin14"] = df["code"].where(~digits, df["code"].str.zfill(14))
    return df


def split_countries(df: pd.DataFrame) -> pd.DataFrame:
    """Add the `country` column (see SPLIT_BOTH_COUNTRIES)."""
    tags = df["countries_tags"].fillna("")
    in_lb = tags.str.contains(COUNTRIES["lebanon"], regex=True).fillna(False).astype(bool)
    in_fr = tags.str.contains(COUNTRIES["france"], regex=True).fillna(False).astype(bool)
    df = df.assign(sold_in_both=in_lb & in_fr)
    if SPLIT_BOTH_COUNTRIES:
        out = pd.concat([df[in_lb].assign(country="lebanon"), df[in_fr].assign(country="france")],
                        ignore_index=True)
    else:
        out = pd.concat([df[in_lb].assign(country="lebanon"), df[in_fr & ~in_lb].assign(country="france")],
                        ignore_index=True)
    return out


def keep_latest(df: pd.DataFrame) -> pd.DataFrame:
    """Latest last_modified_t per barcode and country (README rule)."""
    df["_prio"] = df["source"].map(SOURCE_PRIORITY)
    df = df.sort_values(["last_modified_t", "_prio"], ascending=[False, True], na_position="last")
    df = df.drop_duplicates(["gtin14", "country"], keep="first")
    return df.drop(columns="_prio")


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Float64")
    for col in ["created_t", "last_modified_t"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df["created_at"] = pd.to_datetime(df["created_t"], unit="s", utc=True)
    df["last_modified_at"] = pd.to_datetime(df["last_modified_t"], unit="s", utc=True)

    grade = df["nutriscore_grade"].str.lower()
    df["nutriscore_grade"] = grade.where(grade.isin(list("abcde")))

    nova = pd.to_numeric(df["nova_group"], errors="coerce")
    df["nova_group"] = nova.where(nova.isin([1, 2, 3, 4])).astype("Int64")
    return df


def flag_issues(df: pd.DataFrame) -> pd.DataFrame:
    """Write the reasons a row looks impossible. Missing values are NOT issues."""
    checks = {}
    for col in GRAM_COLUMNS:
        checks[f"{col} > 100"] = df[col] > 100
        checks[f"{col} < 0"] = df[col] < 0
    checks["energy-kcal_100g > 900"] = df["energy-kcal_100g"] > 900
    checks["energy-kcal_100g < 0"] = df["energy-kcal_100g"] < 0
    checks["sugars > carbohydrates"] = df["sugars_100g"] > df["carbohydrates_100g"] + 0.5
    checks["saturated-fat > fat"] = df["saturated-fat_100g"] > df["fat_100g"] + 0.5
    checks["invalid barcode"] = ~df["barcode_valid"]

    issues = pd.Series("", index=df.index, dtype="string")
    for reason, hit in checks.items():
        hit = hit.fillna(False).astype(bool)
        issues = issues.mask(hit, issues + reason + "; ")
    issues = issues.str.rstrip("; ")
    df["quality_issues"] = issues.mask(issues == "")
    df["has_issue"] = df["quality_issues"].notna()
    return df


def assign_category(df: pd.DataFrame) -> pd.DataFrame:
    tags = df["categories_tags"].fillna("")
    df["study_category"] = pd.Series(pd.NA, index=df.index, dtype="string")
    matched = pd.Series(0, index=df.index)
    for cat in STUDY_CATEGORIES:
        hit = tags.str.contains(rf"(?:^|,)en:{cat}(?:,|$)", regex=True).fillna(False).astype(bool)
        matched += hit
        df.loc[hit & df["study_category"].isna(), "study_category"] = cat
    df["n_study_categories"] = matched
    df["study_category"] = df["study_category"].fillna("other")
    return df


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """All cleaning steps on a raw DataFrame (also used by the tests)."""
    df = raw.copy()
    for col in TEXT_COLUMNS:
        df[col] = to_missing(df[col])
    df = df[df["code"].notna()]
    df = add_gtin14(df)
    df = split_countries(df)
    df["last_modified_t"] = pd.to_numeric(df["last_modified_t"], errors="coerce")
    df = keep_latest(df)
    df = convert_types(df)
    df = flag_issues(df)
    df = assign_category(df)
    df["name_has_arabic"] = df["product_name"].str.contains("[\u0600-\u06FF]", regex=True).fillna(False)
    df = df.sort_values(["country", "gtin14"]).reset_index(drop=True)
    check(raw, df)
    return df


def check(raw: pd.DataFrame, df: pd.DataFrame) -> None:
    """Stop the pipeline if the output cannot be trusted; warn about data gaps."""
    dup = df.duplicated(["gtin14", "country"]).sum()
    if dup:
        raise SystemExit(f"STOP: {dup} barcodes appear twice in the same country after cleaning.")

    raw_codes = raw["code"].astype("string").str.strip()
    raw_codes = raw_codes[raw_codes.notna() & (raw_codes != "")]
    is_digits = raw_codes.str.fullmatch(r"[0-9]+").fillna(False).astype(bool)
    raw_keys = raw_codes.where(~is_digits, raw_codes.str.zfill(14)).nunique()
    kept = df["gtin14"].nunique()
    if raw_keys and kept / raw_keys < MIN_KEPT_SHARE:
        raise SystemExit(f"STOP: only {kept}/{raw_keys} barcodes ({kept / raw_keys:.1%}) reached staging, "
                         f"below {MIN_KEPT_SHARE:.0%}.")

    for country, part in df.groupby("country"):
        log.warning("%s: %d products with no name, %d with no Nutri-Score, %d in category 'other', "
                    "%d flagged for quarantine", country, part["product_name"].isna().sum(),
                    part["nutriscore_grade"].isna().sum(), (part["study_category"] == "other").sum(),
                    part["has_issue"].sum())


# ---------------------------------------------------------------- report and main
def make_report(raw: pd.DataFrame, df: pd.DataFrame) -> dict:
    report = {
        "rows_in": int(len(raw)),
        "rows_in_by_source": {k: int(v) for k, v in raw["source"].value_counts().items()},
        "rows_out": int(len(df)),
        "sold_in_both_countries": int(df.loc[df["country"] == "lebanon", "sold_in_both"].sum()),
        "split_both_countries": SPLIT_BOTH_COUNTRIES,
        "barcodes_raw": int(raw["code"].nunique()),
        "barcodes_staged": int(df["gtin14"].nunique()),
        "by_country": {},
    }
    for country, part in df.groupby("country"):
        report["by_country"][country] = {
            "products": int(len(part)),
            "with_issue": int(part["has_issue"].sum()),
            "missing_pct": {c: round(float(part[c].isna().mean() * 100), 1)
                            for c in ["product_name", "brands", "categories_tags", "nutriscore_grade",
                                      "sugars_100g", "salt_100g"]},
            "study_category": {k: int(v) for k, v in part["study_category"].value_counts().items()},
        }
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raw = load_sources()
    log.info("rows loaded: %d", len(raw))
    df = clean(raw)

    STAGING.mkdir(parents=True, exist_ok=True)
    out = STAGING / "products_clean.parquet"
    df.to_parquet(out, index=False)
    report = make_report(raw, df)
    (STAGING / "clean_report.json").write_text(json.dumps(report, indent=2, default=str))

    log.info("wrote %s (%d rows)", out, len(df))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
