"""Transform step for Open Food Facts: one staging table per source, then the merge.

    python -m src.transform.clean_off

A. STAGING, once per source (export, delta, API) -> data/staging/stg_off_<source>.parquet
 1. Turn placeholders ("unknown", "not-applicable", "", ...) into real missing values.
 2. Keep the barcode as text (`code`) and add `gtin14`, the barcode left-padded
    to 14 digits (the standard GS1 form), so the same product matches across sources.
 3. Cast nutrients to numbers and timestamps to dates; clean Nutri-Score (a-e) and NOVA (1-4).
 4. Remove duplicates inside the source (the same product in several delta files):
    keep the latest version of each barcode (per set of country tags).

B. MERGE -> data/staging/products_clean.parquet
 5. Stack the three staging tables. Country: see SPLIT_BOTH_COUNTRIES below.
 6. Keep only the latest version per barcode and country (business rule BR2).
 7. Flag impossible values in `quality_issues` (rows are kept; src/quality quarantines them).
 8. Join the products with the study-category table (business rule BR3), with row counts
    before and after each join (src/transform/joins.py). Each product gets exactly one of
    the 6 study categories, or "other".
 9. Stop if a barcode is duplicated in a country, if a join multiplies rows, or if fewer
    than 90% of the raw barcodes reach staging.

Missing nutrients stay missing: nothing is filled in. The row counts of every step and
every join are written to data/staging/clean_report.json.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from src import config
from src.transform.joins import checked_join

log = logging.getLogger("clean_off")

STAGING = config.ROOT / "data" / "staging"
EXTRACTED = config.ROOT / "data" / "extracted"


SOURCES = ["off_export", "off_delta", "off_api"]

# Business rule BR3: a product tagged with several study categories gets the FIRST one in this
# order (e.g. a milk drink tagged dairies and beverages counts as dairies).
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


def category_table() -> pd.DataFrame:
    """Lookup table of the 6 study categories, with their Open Food Facts tag and priority (BR3)."""
    return pd.DataFrame({
        "off_category_tag": pd.array([f"en:{c}" for c in STUDY_CATEGORIES], dtype="string"),
        "study_category": pd.array(STUDY_CATEGORIES, dtype="string"),
        "category_priority": range(1, len(STUDY_CATEGORIES) + 1),
    })


def assign_category(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Give each product one study category through two checked joins:
    1. its category tags x the category table (inner: tags that are not study categories drop out),
    2. the products x the best match per product (left: every product is kept, unmatched -> "other").
    """
    df = df.reset_index(drop=True)
    df["_row"] = df.index
    tags = (df["categories_tags"].fillna("").str.split(",").explode().str.strip()
            .rename("off_category_tag").astype("string"))
    tags = tags[tags != ""].rename_axis("_row").reset_index().drop_duplicates()

    hits, join_tags = checked_join(tags, category_table(), on="off_category_tag",
                                   name="category tags x study-category table", how="inner")
    best = (hits.sort_values(["_row", "category_priority"])
                .drop_duplicates("_row")[["_row", "study_category"]])
    best["n_study_categories"] = hits.groupby("_row")["study_category"].nunique().reindex(best["_row"]).values

    df, join_products = checked_join(df, best, on="_row",
                                     name="products x study category", how="left")
    df["study_category"] = df["study_category"].fillna("other").astype("string")
    df["n_study_categories"] = df["n_study_categories"].fillna(0).astype(int)
    return df.drop(columns="_row"), [join_tags, join_products]


# ---------------------------------------------------------------- staging and merge
def stage_source(part: pd.DataFrame) -> pd.DataFrame:
    """One staging table for one source: standardize, cast types, remove duplicates."""
    df = part.copy()
    for col in TEXT_COLUMNS:
        df[col] = to_missing(df[col])
    df = df[df["code"].notna()]
    df = add_gtin14(df)
    df = convert_types(df)
    # The same product repeated in one source (e.g. in several daily delta files): keep its latest
    # version. Versions with different country tags are all kept; the merge decides per country.
    df = df.sort_values("last_modified_t", ascending=False, na_position="last", kind="stable")
    return df.drop_duplicates(["gtin14", "countries_tags"], keep="first").reset_index(drop=True)


def merge_sources(staged: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[dict], dict]:
    """Stack the staging tables, apply the business rules and the category joins."""
    steps = {}
    df = pd.concat(list(staged.values()), ignore_index=True)
    steps["stacked"] = len(df)
    df = split_countries(df)
    steps["after_country_rule"] = len(df)
    df = keep_latest(df)
    steps["after_latest_version"] = len(df)
    df = flag_issues(df)
    df, joins = assign_category(df)
    steps["after_category_join"] = len(df)
    df["name_has_arabic"] = df["product_name"].str.contains("[\u0600-\u06FF]", regex=True).fillna(False)
    df = df.sort_values(["country", "gtin14"]).reset_index(drop=True)
    return df, joins, {k: int(v) for k, v in steps.items()}


def clean_with_details(raw: pd.DataFrame):
    """All cleaning steps. Returns (products, staging tables per source, join log, step counts)."""
    staged = {src: stage_source(raw[raw["source"] == src])
              for src in SOURCES if (raw["source"] == src).any()}
    df, joins, steps = merge_sources(staged)
    check(raw, df)
    return df, staged, joins, steps


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """All cleaning steps on a raw DataFrame (also used by the tests)."""
    return clean_with_details(raw)[0]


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
def make_report(raw: pd.DataFrame, df: pd.DataFrame, staged: dict | None = None,
                joins: list | None = None, steps: dict | None = None) -> dict:
    report = {
        "rows_in": int(len(raw)),
        "rows_in_by_source": {k: int(v) for k, v in raw["source"].value_counts().items()},
        "rows_staged_by_source": {k: int(len(v)) for k, v in (staged or {}).items()},
        "rows_by_step": steps or {},
        "joins": joins or [],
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
    df, staged, joins, steps = clean_with_details(raw)

    STAGING.mkdir(parents=True, exist_ok=True)
    for src, part in staged.items():                       # one staging table per source
        part.to_parquet(STAGING / f"stg_{src}.parquet", index=False)
        log.info("wrote stg_%s.parquet (%d rows)", src, len(part))
    out = STAGING / "products_clean.parquet"
    df.to_parquet(out, index=False)
    report = make_report(raw, df, staged, joins, steps)
    (STAGING / "clean_report.json").write_text(json.dumps(report, indent=2, default=str))

    log.info("wrote %s (%d rows)", out, len(df))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
