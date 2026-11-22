"""Tests for dashboard/queries.py on a small temporary warehouse built with build_warehouse()."""
from datetime import date

import pandas as pd
import pytest

from dashboard import queries as q
from src.load.build_warehouse import build_warehouse
from tests.test_warehouse import product, usda


def _rows(country, category, n, start, grade="c"):
    return [product(f"{start + i:014d}", country=country, category=category, nutriscore_grade=grade)
            for i in range(n)]


@pytest.fixture
def db(tmp_path):
    rows = (_rows("france", "snacks", 35, 1000) + _rows("lebanon", "snacks", 30, 2000)        # comparable
            + _rows("france", "dairies", 40, 3000) + _rows("lebanon", "dairies", 5, 4000)     # too few in LB
            + _rows("france", "other", 40, 5000) + _rows("lebanon", "other", 40, 6000)        # 'other'
            + _rows("lebanon", "snacks", 10, 7000, grade=None)                                # no Nutri-Score
            + _rows("lebanon", "snacks", 3, 8000, grade="a"))
    path = tmp_path / "w.duckdb"
    build_warehouse(path, pd.DataFrame(rows), usda(), date(2026, 11, 22))
    return path


def test_category_comparison_excludes_other_and_not_comparable(db):
    df = q.category_comparison("sugar", db_path=db)
    assert set(df["study_category"]) == {"snacks"}
    assert set(df["country"]) == {"Lebanon", "France"}
    assert df.set_index("country").loc["Lebanon", "n"] == 43
    assert list(q.not_compared("sugar", db_path=db)["study_category"]) == [
        "dairies", "cereals-and-potatoes", "beverages", "condiments", "spreads"]


def test_nutriscore_percentages_add_up_to_100(db):
    df = q.nutriscore_distribution("snacks", db_path=db)
    assert set(df["grade"]) == set(q.GRADES)
    sums = df.groupby("country")["pct"].sum()
    assert sums["Lebanon"] == pytest.approx(100) and sums["France"] == pytest.approx(100)
    lebanon = df[df["country"] == "Lebanon"].set_index("grade")["n_products"]
    assert lebanon["unknown"] == 10 and lebanon["a"] == 3


def test_missing_warehouse_is_detected(tmp_path):
    assert not q.warehouse_exists(tmp_path / "nope.duckdb")
