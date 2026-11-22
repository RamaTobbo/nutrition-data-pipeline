"""Read the warehouse for the dashboard. Pure functions that return pandas DataFrames (no Dash code).

Only the views v_category_comparison and v_nutriscore_distribution are used. The database is
opened read-only, so the dashboard can never change the warehouse.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

WAREHOUSE_PATH = Path(__file__).resolve().parent.parent / "data" / "warehouse" / "nutrition.duckdb"

STUDY_CATEGORIES = ["snacks", "dairies", "cereals-and-potatoes", "beverages", "condiments", "spreads"]
GRADES = ["a", "b", "c", "d", "e", "unknown"]
COUNTRIES = ["Lebanon", "France"]
MIN_COMPARABLE = 30
METRICS = {   # metric -> columns in v_category_comparison
    "sugar": {"avg": "avg_sugars_100g", "n": "n_with_sugars", "ok": "comparable_sugar"},
    "salt": {"avg": "avg_salt_100g", "n": "n_with_salt", "ok": "comparable_salt"},
}


def warehouse_exists(db_path=WAREHOUSE_PATH) -> bool:
    return Path(db_path).exists()


def _query(sql: str, params=None, db_path=WAREHOUSE_PATH) -> pd.DataFrame:
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.execute(sql, params or []).df()


def _comparison(db_path) -> pd.DataFrame:
    return _query("SELECT * FROM v_category_comparison", db_path=db_path)


def category_comparison(metric: str, db_path=WAREHOUSE_PATH) -> pd.DataFrame:
    """Average sugar or salt (g/100 g) per category and country, only for comparable categories.

    Columns: study_category, country, avg_100g, n (products with a value). 'other' is left out.
    The view's averages already skip products without a value.
    """
    cols = METRICS[metric]
    df = _comparison(db_path)
    df = df[df["study_category"].isin(STUDY_CATEGORIES) & df[cols["ok"]].astype(bool)]
    out = df.rename(columns={cols["avg"]: "avg_100g", cols["n"]: "n"})[
        ["study_category", "country", "avg_100g", "n"]]
    return _order(out)


def not_compared(metric: str, db_path=WAREHOUSE_PATH) -> pd.DataFrame:
    """The study categories left out of chart 1, with each country's number of values and the reason."""
    cols = METRICS[metric]
    df = _comparison(db_path)
    df = df[df["study_category"].isin(STUDY_CATEGORIES)]
    wide = (df.pivot_table(index="study_category", columns="country", values=cols["n"], aggfunc="sum")
              .reindex(index=STUDY_CATEGORIES, columns=COUNTRIES).fillna(0).astype(int))
    ok = df.groupby("study_category")[cols["ok"]].all().reindex(STUDY_CATEGORIES).fillna(False).astype(bool)
    wide = wide[~ok]

    def reason(row):
        low = [c for c in COUNTRIES if row[c] < MIN_COMPARABLE]
        return f"fewer than {MIN_COMPARABLE} products with a value in {' and '.join(low)}"

    out = wide.reset_index().rename(columns={"Lebanon": "n_lebanon", "France": "n_france"})
    out["reason"] = [reason(r) for _, r in wide.iterrows()]
    return out[["study_category", "n_lebanon", "n_france", "reason"]]


def nutriscore_distribution(category: str, db_path=WAREHOUSE_PATH) -> pd.DataFrame:
    """Nutri-Score grades in one category: country, grade, n_products, pct (adds up to 100 per country)."""
    df = _query("SELECT country, grade, n_products FROM v_nutriscore_distribution WHERE study_category = ?",
                [category], db_path=db_path)
    full = pd.MultiIndex.from_product([COUNTRIES, GRADES], names=["country", "grade"])
    df = df.set_index(["country", "grade"]).reindex(full, fill_value=0).reset_index()
    df["n_products"] = df["n_products"].astype(int)
    totals = df.groupby("country")["n_products"].transform("sum")
    df["pct"] = (100 * df["n_products"] / totals.where(totals > 0)).fillna(0.0)
    return df


def category_counts(db_path=WAREHOUSE_PATH) -> pd.DataFrame:
    """Products with a sugar value per category and country (for the 'minimum 30' chart)."""
    df = _comparison(db_path)
    df = df[df["study_category"].isin(STUDY_CATEGORIES)]
    return _order(df.rename(columns={"n_with_sugars": "n"})[["study_category", "country", "n"]])


def totals(db_path=WAREHOUSE_PATH) -> dict:
    """Products loaded per country (latest load) and Lebanese products with no study category."""
    df = _comparison(db_path)
    per_country = df.groupby("country")["n_products"].sum().reindex(COUNTRIES).fillna(0).astype(int)
    other = df[(df["country"] == "Lebanon") & (df["study_category"] == "other")]["n_products"].sum()
    return {"products": per_country.to_dict(), "lebanon_other": int(other)}


def _order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(study_category=pd.Categorical(df["study_category"], STUDY_CATEGORIES),
                   country=pd.Categorical(df["country"], COUNTRIES))
    return (df.sort_values(["study_category", "country"])
              .assign(study_category=lambda d: d["study_category"].astype(str),
                      country=lambda d: d["country"].astype(str))
              .reset_index(drop=True))
