"""Data tests for the staging tables and the warehouse.

Every check has a severity:
  stop       -> the pipeline halts (nothing is written to the "passed" files)
  quarantine -> the failing rows go to a quarantine table, with the reason
  warn       -> the pipeline continues; the problem is printed and logged

The functions here are pure (DataFrame in, CheckResult out), so they are easy
to unit-test. run_quality.py reads the files, runs them and writes the results.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

STOP = "stop"
QUARANTINE = "quarantine"
WARN = "warn"

STUDY_CATEGORIES = frozenset(
    {"snacks", "dairies", "cereals-and-potatoes", "beverages", "condiments", "spreads"}
)
NO_CATEGORY = "other"
COUNTRIES = frozenset({"lebanon", "france"})
NUTRISCORE_GRADES = frozenset({"a", "b", "c", "d", "e"})
NUTRIENT_COLUMNS = [
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "salt_100g",
    "sodium_100g",
]
MIN_PRODUCTS = 30      # Dr. Audi: compare a category only with >= 30 products per country
MIN_PASS_RATE = 0.90   # rule 9: at least 90% of the staged rows must pass
TOLERANCE = 0.01       # grams; avoids flagging rounding (sugars 10.0 vs carbs 9.995)


@dataclass
class CheckResult:
    name: str
    severity: str
    description: str
    n_failed: int
    failed_rows: pd.Series | None = None  # True for each failing row (row-level checks)
    detail: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.n_failed == 0


@dataclass
class DatasetReport:
    name: str
    n_in: int
    results: list[CheckResult]
    passed: pd.DataFrame
    quarantined: pd.DataFrame

    @property
    def stops(self) -> list[CheckResult]:
        return [r for r in self.results if r.severity == STOP and not r.passed]


def _row_result(name, severity, description, failed, detail=""):
    failed = failed.fillna(False).astype(bool)
    return CheckResult(name, severity, description, int(failed.sum()), failed, detail)


def _missing_column(name, severity, description, df, columns):
    """A check whose column is absent fails loudly instead of passing silently."""
    missing = [c for c in columns if c not in df.columns]
    if not missing:
        return None
    return CheckResult(name, STOP, description, 1, None, f"missing column(s): {missing}")


# ---------------------------------------------------------------- row-level checks

def unique_key(df, columns, name="unique_key"):
    """STOP: the key columns identify one row. Rows with an empty key are ignored here
    (the barcode-format check catches them)."""
    desc = f"{' + '.join(columns)} is unique"
    if (m := _missing_column(name, STOP, desc, df, columns)):
        return m
    failed = df.duplicated(subset=columns, keep=False) & df[columns].notna().all(axis=1)
    return _row_result(name, STOP, desc, failed)


def barcode_format(df, column="code"):
    """QUARANTINE: a barcode is 8 to 14 digits (EAN-8, UPC-12, EAN-13, GTIN-14)."""
    desc = f"{column} has 8 to 14 digits"
    if (m := _missing_column("barcode_format", QUARANTINE, desc, df, [column])):
        return m
    code = df[column].astype("string").str.strip()
    ok = code.str.fullmatch(r"\d{8,14}").fillna(False).astype(bool)
    return _row_result("barcode_format", QUARANTINE, desc, ~ok)


def name_present(df, column, name="product_name_present"):
    """WARN: the product has a name (placeholders were already made missing in cleaning)."""
    desc = f"{column} is not empty"
    if (m := _missing_column(name, WARN, desc, df, [column])):
        return m
    text = df[column].astype("string").str.strip()
    failed = text.isna() | (text == "")
    return _row_result(name, WARN, desc, failed)


def nutrient_range(df, columns=NUTRIENT_COLUMNS, low=0, high=100):
    """QUARANTINE: every nutrient per 100 g is between 0 and 100. Missing values pass."""
    present = [c for c in columns if c in df.columns]
    failed = pd.Series(False, index=df.index)
    parts = []
    for c in present:
        v = pd.to_numeric(df[c], errors="coerce")
        bad = (v < low) | (v > high)
        if bad.any():
            parts.append(f"{c}: {int(bad.sum())}")
        failed |= bad
    return _row_result(
        "nutrient_range", QUARANTINE, f"nutrients per 100 g between {low} and {high}",
        failed, ", ".join(parts),
    )


def not_greater_than(df, part, whole, name):
    """QUARANTINE: a part cannot exceed its whole (sugars <= carbohydrates,
    saturated fat <= fat). Rows with a missing value pass."""
    desc = f"{part} <= {whole}"
    if (m := _missing_column(name, QUARANTINE, desc, df, [part, whole])):
        return m
    p = pd.to_numeric(df[part], errors="coerce")
    w = pd.to_numeric(df[whole], errors="coerce")
    return _row_result(name, QUARANTINE, desc, p > w + TOLERANCE)


def allowed_values(df, column, allowed, name, severity, allow_missing=True):
    """Value must be in a reference list (case-insensitive). Used for the Nutri-Score
    (warn) and for the relationship tests on category and country (stop)."""
    desc = f"{column} in {sorted(allowed)}" + (" or missing" if allow_missing else "")
    if (m := _missing_column(name, severity, desc, df, [column])):
        return m
    v = df[column].astype("string").str.strip().str.lower()
    allowed_lower = {str(a).lower() for a in allowed}
    failed = ~v.isin(allowed_lower).fillna(False).astype(bool)
    if allow_missing:
        failed &= v.notna()
    bad_values = sorted(v[failed].dropna().unique().tolist())[:5]
    detail = f"unexpected values: {bad_values}" if bad_values else ""
    return _row_result(name, severity, desc, failed, detail)


def cleaning_flags(df, column="has_issue", ignore=frozenset()):
    """QUARANTINE: every row the cleaning step flagged (has_issue = True) is set aside;
    the cleaning reasons stay in the quality_issues column. A file without the column
    passes (nothing was flagged).

    `ignore` lists cleaning reasons that do not matter for this table: a row whose only
    reasons are in it is kept (for USDA: "invalid barcode", since USDA is never joined
    by barcode)."""
    desc = f"rows flagged by the cleaning step ({column} = True)"
    if ignore:
        desc += f", except only {sorted(ignore)}"
    if column not in df.columns:
        return CheckResult("cleaning_flags", QUARANTINE, desc, 0, None, f"no {column} column")
    flagged = df[column].astype("boolean").fillna(False).astype(bool)
    if ignore and "quality_issues" in df.columns:
        def matters(text):
            reasons = [r.strip() for r in str(text).split(";") if r.strip()]
            return not reasons or any(r not in ignore for r in reasons)
        issues = df["quality_issues"].astype("string").fillna("")
        flagged &= issues.map(matters).astype(bool)
    return _row_result("cleaning_flags", QUARANTINE, desc, flagged)


# ------------------------------------------------------------ dataset-level checks

def min_products_per_group(df, value_column="sugars_100g", minimum=MIN_PRODUCTS,
                           categories=STUDY_CATEGORIES):
    """WARN: a category is compared only if each country has >= `minimum` products
    with a value. Fails once per category that is too small in at least one country."""
    desc = f">= {minimum} products with {value_column} per country and category"
    cols = ["country", "study_category", value_column]
    if (m := _missing_column("min_products_per_category", WARN, desc, df, cols)):
        return m
    countries = sorted(df["country"].dropna().unique().tolist())
    d = df[df["study_category"].isin(categories)]
    d = d[pd.to_numeric(d[value_column], errors="coerce").notna()]
    counts = (
        d.groupby(["study_category", "country"]).size().unstack(fill_value=0)
        .reindex(index=sorted(categories), columns=countries, fill_value=0)
    )
    too_small = [
        f"{cat} ({', '.join(f'{c} {int(counts.loc[cat, c])}' for c in countries if counts.loc[cat, c] < minimum)})"
        for cat in counts.index if (counts.loc[cat] < minimum).any()
    ]
    return CheckResult(
        "min_products_per_category", WARN,
        f">= {minimum} products with {value_column} per country and category",
        len(too_small), None,
        ("not comparable: " + "; ".join(too_small)) if too_small else "",
        {"counts": counts, "too_small": [t.split(" (")[0] for t in too_small]},
    )


def row_counts_add_up(n_in, n_passed, n_quarantined):
    """STOP: every staged row ends up either passed or quarantined, never lost or doubled."""
    ok = n_in == n_passed + n_quarantined
    return CheckResult(
        "row_counts_add_up", STOP, "staged rows = passed + quarantined", 0 if ok else 1,
        None, f"{n_in} in, {n_passed} passed, {n_quarantined} quarantined",
    )


def pass_rate(n_in, n_passed, minimum=MIN_PASS_RATE):
    """STOP: at least 90% of the staged rows pass. Also stops on an empty file."""
    rate = n_passed / n_in if n_in else 0.0
    return CheckResult(
        "pass_rate", STOP, f">= {minimum:.0%} of staged rows pass", 0 if rate >= minimum else 1,
        None, f"{rate:.1%} passed",
    )


# ---------------------------------------------------------------- split and run

def split_rows(df, results):
    """Rows failing any QUARANTINE check go to quarantine, with all their reasons."""
    flags = [r for r in results
             if r.severity == QUARANTINE and r.failed_rows is not None and r.n_failed]
    reasons = np.full(len(df), "", dtype=object)
    for r in flags:
        f = r.failed_rows.to_numpy()
        reasons[f] = np.where(reasons[f] == "", r.name, reasons[f] + "; " + r.name)
    is_q = reasons != ""
    quarantined = df[is_q].copy()
    quarantined["quarantine_reason"] = reasons[is_q]
    quarantined["severity"] = QUARANTINE
    return df[~is_q].copy(), quarantined


def _finish(name, df, results):
    passed, quarantined = split_rows(df, results)
    results = results + [
        row_counts_add_up(len(df), len(passed), len(quarantined)),
        pass_rate(len(df), len(passed)),
    ]
    return DatasetReport(name, len(df), results, passed, quarantined)


def check_products(df, mapping_categories=STUDY_CATEGORIES):
    """All data tests for products_clean.parquet (Open Food Facts, Lebanon and France)."""
    categories = set(mapping_categories) | {NO_CATEGORY}
    results = [
        unique_key(df, ["gtin14", "country"], "barcode_unique_per_country"),
        barcode_format(df, "code"),
        cleaning_flags(df),
        name_present(df, "product_name"),
        nutrient_range(df),
        not_greater_than(df, "sugars_100g", "carbohydrates_100g", "sugars_le_carbohydrates"),
        not_greater_than(df, "saturated-fat_100g", "fat_100g", "saturated_fat_le_fat"),
        allowed_values(df, "nutriscore_grade", NUTRISCORE_GRADES, "nutriscore_values", WARN),
        allowed_values(df, "study_category", categories, "relationships_category", STOP),
        allowed_values(df, "country", COUNTRIES, "relationships_country", STOP),
        min_products_per_group(df),
    ]
    return _finish("products", df, results)


def check_usda(df, mapping_categories=STUDY_CATEGORIES):
    """All data tests for usda_clean.parquet (the US reference)."""
    results = [
        unique_key(df, ["fdc_id"], "fdc_id_unique"),
        # USDA is a nutrition reference, never joined by barcode: a bad barcode alone is fine
        cleaning_flags(df, ignore={"invalid barcode"}),
        name_present(df, "description", "description_present"),
        nutrient_range(df),
        not_greater_than(df, "sugars_100g", "carbohydrates_100g", "sugars_le_carbohydrates"),
        not_greater_than(df, "saturated-fat_100g", "fat_100g", "saturated_fat_le_fat"),
        # "other" = a USDA food group that the mapping table leaves out on purpose
        # (for example popcorn found by the "cheese" search); kept, ignored in the analysis
        allowed_values(df, "study_category", set(mapping_categories) | {NO_CATEGORY},
                       "relationships_category", STOP),
    ]
    return _finish("usda", df, results)


# ------------------------------------------------------------- warehouse checks

FOREIGN_KEYS = [
    ("product_key", "dim_product"),
    ("country_key", "dim_country"),
    ("category_key", "dim_category"),
    ("nutriscore_key", "dim_nutriscore"),
    ("date_key", "dim_date"),
]


def warehouse_relationships(con):
    """STOP: every key in the fact table exists in its dimension table (the lines of
    the star), and the History table has one current version per product."""
    results = []
    for key, dim in FOREIGN_KEYS:
        n = con.execute(
            f"SELECT count(*) FROM fact_product_nutrition f "
            f"LEFT JOIN {dim} d ON f.{key} = d.{key} "
            f"WHERE f.{key} IS NOT NULL AND d.{key} IS NULL"
        ).fetchone()[0]
        results.append(CheckResult(
            f"relationships_fact_{dim}", STOP,
            f"every fact_product_nutrition.{key} exists in {dim}", int(n),
        ))
    n = con.execute(
        "SELECT count(*) FROM (SELECT gtin14 FROM dim_product WHERE is_current "
        "GROUP BY gtin14 HAVING count(*) > 1)"
    ).fetchone()[0]
    results.append(CheckResult(
        "history_one_current_version", STOP,
        "dim_product has one current version per gtin14", int(n),
    ))
    return results
