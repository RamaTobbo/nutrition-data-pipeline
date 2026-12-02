"""Tests for dashboard/queries.py on a small temporary warehouse built with build_warehouse()."""
from datetime import date

import duckdb
import numpy as np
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


# ---------------------------------------------------------------------------------------------
# Pure calculations (DataFrame in, DataFrame out)
# ---------------------------------------------------------------------------------------------
def _values(groups):
    """groups: {(category, country): [sugar values]} -> long values table like fetch_values()."""
    return pd.DataFrame([{"study_category": cat, "country": c, "sugars_100g": v, "salt_100g": 1.0}
                         for (cat, c), vals in groups.items() for v in vals])


def test_summarise_median_mean_and_skips_missing():
    df = q.summarise(_values({("snacks", "Lebanon"): [1, 2, 3, 100, None],
                              ("snacks", "France"): [4, 4, 4, 4]}), "sugar").set_index("country")
    assert df.loc["Lebanon", "n"] == 4                       # the missing value is skipped
    assert df.loc["Lebanon", "median"] == pytest.approx(2.5)
    assert df.loc["Lebanon", "mean"] == pytest.approx(26.5)
    assert df.loc["France", "ci_low"] == pytest.approx(4) and df.loc["France", "ci_high"] == pytest.approx(4)


def test_t_quantile_matches_table_values():
    # Student t 97.5% quantiles from statistical tables
    for df, expected in [(9, 2.262), (29, 2.045), (99, 1.984), (100_000, 1.960)]:
        assert q.t_quantile_975(df) == pytest.approx(expected, abs=2e-3)


def test_mean_ci_bootstrap_small_group_is_inside_the_data_and_repeatable():
    x = np.array([0.0] * 35 + [0.1, 0.2, 5.0, 12.0, 20.0])      # skewed, like salt in beverages
    low, high, method = q.mean_ci(x)
    assert method == "bootstrap"
    assert 0 <= low < x.mean() < high <= x.max()             # a t-interval would go below 0 here
    assert q.mean_ci(x)[:2] == (low, high)                   # fixed seed
    assert np.isnan(q.mean_ci(np.array([3.0]))[0])           # n < 2: no interval


def test_mean_ci_t_interval_for_large_groups():
    rng = np.random.default_rng(0)
    x = rng.normal(10, 2, size=q.BOOTSTRAP_MAX_N + 1)
    low, high, method = q.mean_ci(x)
    half = q.t_quantile_975(len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    assert method == "t"
    assert (low, high) == pytest.approx((x.mean() - half, x.mean() + half))


def test_min_rule_needs_30_in_both_countries():
    vals = _values({("snacks", "Lebanon"): [1] * 30, ("snacks", "France"): [1] * 30,      # 30/30: yes
                    ("dairies", "Lebanon"): [1] * 29, ("dairies", "France"): [1] * 500,   # 29: no
                    ("spreads", "France"): [1] * 100})                                    # one country: no
    ok = q.apply_min_rule(q.summarise(vals, "sugar")).groupby("study_category")["comparable"].all()
    assert ok.to_dict() == {"dairies": False, "snacks": True, "spreads": False}


def test_min_rule_agrees_with_the_warehouse_view(db):
    with q.connect(db) as con:
        values, comparison = q.fetch_values(con), q.fetch_comparison(con)
    for metric, cols in q.METRICS.items():
        mine = q.apply_min_rule(q.summarise(values, metric)).groupby("study_category")["comparable"].all()
        view = (comparison[comparison["study_category"].isin(mine.index)]
                .groupby("study_category")[cols["ok"]].all().astype(bool))
        assert mine.to_dict() == view.to_dict()


def test_comparison_takeaway_only_states_comparable_differences():
    stats = q.apply_min_rule(q.summarise(_values({
        ("snacks", "Lebanon"): [20] * 40, ("snacks", "France"): [10] * 40,
        ("dairies", "Lebanon"): [99] * 5, ("dairies", "France"): [1] * 40}), "sugar"))
    text = q.comparison_takeaway(stats, "sugar", "median")
    assert "snacks have 100% more sugar" in text and "dairies" not in text
    none = q.apply_min_rule(q.summarise(_values({("snacks", "Lebanon"): [1] * 5,
                                                 ("snacks", "France"): [1] * 50}), "sugar"))
    assert "not compared" in q.comparison_takeaway(none, "sugar", "mean")


NUTRI = pd.DataFrame({"country": ["Lebanon"] * 3 + ["France"] * 2,
                      "grade": ["a", "e", "unknown", "b", "unknown"],
                      "n_products": [30, 10, 60, 50, 50]})


def test_nutriscore_shares_graded_only_sum_to_100():
    df = q.nutriscore_shares(NUTRI, include_unknown=False)
    assert set(df["grade"]) == set("abcde")
    assert df.groupby("country")["pct"].sum().to_dict() == pytest.approx({"Lebanon": 100, "France": 100})
    lb = df[df["country"] == "Lebanon"].set_index("grade")
    assert lb.loc["a", "pct"] == pytest.approx(75) and lb.loc["a", "n_total"] == 40


def test_nutriscore_shares_with_no_score_sum_to_100():
    df = q.nutriscore_shares(NUTRI, include_unknown=True)
    assert set(df["grade"]) == set(q.GRADES)
    assert df.groupby("country")["pct"].sum().to_dict() == pytest.approx({"Lebanon": 100, "France": 100})
    lb = df[df["country"] == "Lebanon"].set_index("grade")
    assert lb.loc["unknown", "pct"] == pytest.approx(60) and lb.loc["a", "n_total"] == 100


def test_nutriscore_shares_country_with_no_products_is_zero_not_nan():
    df = q.nutriscore_shares(NUTRI[NUTRI["country"] == "France"], include_unknown=False)
    assert df[df["country"] == "Lebanon"]["pct"].eq(0).all()


def test_nutriscore_takeaway_needs_30_graded_per_country():
    assert q.nutriscore_takeaway(NUTRI, "snacks").startswith("Among graded snacks, 75% of Lebanese and 100%")
    few = NUTRI.assign(n_products=[3, 1, 60, 50, 50])
    assert q.nutriscore_takeaway(few, "snacks").startswith("Not comparable: Lebanon has 4 snacks")


def test_usda_reference_excludes_other():
    usda_vals = pd.DataFrame({"study_category": ["snacks", "snacks", "snacks", "other", "other", None],
                              "sugars_100g": [10.0, 20.0, 60.0, 1000.0, 1000.0, 1000.0],
                              "salt_100g": [1.0] * 6})
    df = q.usda_reference(usda_vals, "sugar")
    assert list(df["study_category"]) == ["snacks"]
    row = df.iloc[0]
    assert row["n"] == 3 and row["mean"] == pytest.approx(30) and row["median"] == pytest.approx(20)


def test_usda_reference_from_the_warehouse_excludes_other(db):
    with q.connect(db) as con:
        cats = set(q.usda_reference(q.fetch_usda_values(con), "salt")["study_category"])
    assert cats and cats <= set(q.STUDY_CATEGORIES)


def test_category_order_by_french_products():
    comp = pd.DataFrame({"country": ["France"] * 4 + ["Lebanon"],
                         "study_category": ["snacks", "dairies", "spreads", "other", "beverages"],
                         "n_products": [10, 50, 50, 999, 999]})
    # dairies and spreads tie (50): STUDY_CATEGORIES order; then snacks; then the ones France lacks
    assert q.category_order(comp) == ["dairies", "spreads", "snacks", "cereals-and-potatoes",
                                      "beverages", "condiments"]


# ---------------------------------------------------------------------------------------------
# KPIs on a tiny in-memory DuckDB
# ---------------------------------------------------------------------------------------------
def _kpi_db(run_log=True):
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE dim_country AS SELECT * FROM (VALUES (1, 'France'), (2, 'Lebanon')) t(country_key, country)")
    con.execute("CREATE TABLE dim_category AS SELECT * FROM (VALUES (1, 'snacks'), (2, 'other')) "
                "t(category_key, study_category)")
    con.execute("CREATE TABLE dim_nutriscore AS SELECT * FROM (VALUES (1, 'a'), (2, 'unknown')) t(nutriscore_key, grade)")
    con.execute("CREATE TABLE fact_product_nutrition (date_key INT, country_key INT, category_key INT, "
                "nutriscore_key INT, gtin14 VARCHAR)")
    old = [(20261101, 2, 1, 1)] * 50                                 # an older load: must be ignored
    lebanon = ([(20261122, 2, 2, 2)] * 6                             # 'other', no score   (L0-L5)
               + [(20261122, 2, 1, 2)] * 2                           # snacks, no score    (L6-L7)
               + [(20261122, 2, 1, 1)] * 2)                          # snacks, A  (L8-L9) -> 10 Lebanese
    france = [(20261122, 1, 1, 1)] * 7
    rows = ([(*r, f"O{i}") for i, r in enumerate(old)] + [(*r, f"L{i}") for i, r in enumerate(lebanon)]
            + [(*r, f"F{i}") for i, r in enumerate(france)])
    con.executemany("INSERT INTO fact_product_nutrition VALUES (?, ?, ?, ?, ?)", rows)
    con.execute("CREATE TABLE quarantine_products (gtin14 VARCHAR, checked_at TIMESTAMP)")
    con.executemany("INSERT INTO quarantine_products VALUES (?, ?)",
                    [("1", "2026-11-22 05:00:00")] * 4 + [("2", "2026-11-01 05:00:00")] * 9)
    con.execute("CREATE TABLE quarantine_usda (fdc_id VARCHAR, checked_at TIMESTAMP)")
    con.execute("INSERT INTO quarantine_usda VALUES ('9', '2026-11-22 05:00:00')")
    con.execute("CREATE TABLE load_log (load_id INT, loaded_at TIMESTAMP)")
    con.execute("INSERT INTO load_log VALUES (1, '2026-11-22 03:00:00'), (2, '2026-11-23 03:00:00')")
    if run_log:
        con.execute("CREATE TABLE run_log (run_id INT, started_at TIMESTAMP, finished_at TIMESTAMP, "
                    "status VARCHAR, failed_steps VARCHAR)")
        con.execute("INSERT INTO run_log VALUES (1, '2026-11-22 02:00:00', '2026-11-22 04:00:00', 'success', ''), "
                    "(2, '2026-11-24 02:00:00', '2026-11-24 04:00:00', 'failed', 'quality')")
    return con


# categories_tags for the Lebanese products L0-L9 of _kpi_db (as read from the staging file):
# L0-L3 NULL, L4 blank, L5 tagged but outside the 6 categories, L6-L8 tagged, L9 not in staging
TAGS = pd.DataFrame({"gtin14": [f"L{i}" for i in range(9)],
                     "categories_tags": [None, None, None, None, "  ", "en:pet-foods",
                                         "en:snacks", "en:snacks", "en:snacks,en:sweet-snacks"]})


def test_kpis_category_coverage_on_a_tiny_in_memory_warehouse():
    with _kpi_db() as con:
        cov = q.compute_kpis(con, TAGS)["coverage"]
    assert cov["total"] == 10
    assert (cov["no_tags"], cov["pct_no_tags"]) == (6, pytest.approx(60))   # 4 NULL + 1 blank + 1 unmatched
    assert cov["tags_unmatched"] == 1
    assert (cov["in_study"], cov["pct_in_study"]) == (4, pytest.approx(40))  # the 4 snacks, not 'other'


def test_kpis_category_coverage_without_tags():
    with _kpi_db() as con:
        cov = q.compute_kpis(con)["coverage"]
    assert cov["no_tags"] is None and cov["pct_no_tags"] is None
    assert cov["in_study"] == 4


def test_kpis_latest_run_status():
    with _kpi_db() as con:
        run = q.compute_kpis(con)["latest_run"]
    assert run == {"status": "failed", "at": pd.Timestamp("2026-11-24 04:00:00"), "failed_steps": "quality"}
    with _kpi_db(run_log=False) as con:
        assert q.compute_kpis(con)["latest_run"] is None


def test_fetch_category_tags_reads_lebanese_rows_from_staging(tmp_path):
    path = tmp_path / "products_passed.parquet"
    pd.DataFrame({"gtin14": ["1", "2", "3"], "country": ["lebanon", "france", "Lebanon"],
                  "categories_tags": ["en:snacks", "en:dairies", None]}).to_parquet(path)
    with duckdb.connect(":memory:") as con:
        tags = q.fetch_category_tags(con, path)
        assert sorted(tags["gtin14"]) == ["1", "3"]
        assert q.fetch_category_tags(con, tmp_path / "missing.parquet") is None


def test_kpis_on_a_tiny_in_memory_warehouse():
    with _kpi_db() as con:
        k = q.compute_kpis(con)
    assert k["products"] == {"Lebanon": 10, "France": 7}              # latest load date only
    assert (k["lebanon_other"], k["pct_lebanon_other"]) == (6, pytest.approx(60))
    assert (k["lebanon_no_score"], k["pct_lebanon_no_score"]) == (8, pytest.approx(80))
    assert (k["quarantined_products"], k["quarantined_usda"]) == (4, 1)   # latest quality run only
    assert k["quality_run_at"] == pd.Timestamp("2026-11-22 05:00:00")
    assert k["last_updated"] == pd.Timestamp("2026-11-22 04:00:00")   # latest SUCCESSFUL run
    assert k["last_updated_source"] == "run_log"


def test_kpis_last_updated_falls_back_to_load_log():
    with _kpi_db(run_log=False) as con:
        k = q.compute_kpis(con)
    assert k["last_updated"] == pd.Timestamp("2026-11-23 03:00:00")
    assert k["last_updated_source"] == "load_log"


def test_kpis_on_the_fixture_warehouse(db):
    with q.connect(db) as con:
        k = q.compute_kpis(con)
    assert k["products"] == {"Lebanon": 88, "France": 115}
    assert k["lebanon_other"] == 40 and k["lebanon_no_score"] == 10
    assert k["quarantined_products"] is None and k["last_updated_source"] == "load_log"


# ---------------------------------------------------------------------------------------------
# Donut shares and pipeline history
# ---------------------------------------------------------------------------------------------
def test_donut_shares_sum_to_100_on_a_tiny_in_memory_warehouse():
    with _kpi_db() as con:
        shares = q.donut_shares(q.compute_kpis(con, TAGS)["coverage"]).set_index("slice")
    # 10 Lebanese: 4 snacks (compared), L5 tagged 'other', L0-L4 untagged 'other' + L9 snack not in staging
    assert list(shares.index) == ["compared", "tagged_other", "no_tags"]
    assert shares["n"].to_dict() == {"compared": 4, "tagged_other": 1, "no_tags": 5}   # L9 is compared, not counted twice
    assert shares["pct"].sum() == pytest.approx(100)
    assert shares.loc["compared", "pct"] == pytest.approx(40)


def test_donut_shares_without_tags_has_two_slices_summing_to_100():
    shares = q.donut_shares({"total": 8, "in_study": 2, "no_tags": None})
    assert list(shares["slice"]) == ["compared", "outside"]
    assert shares["pct"].sum() == pytest.approx(100) and list(shares["n"]) == [2, 6]


def test_quality_counts_parses_row_counts_detail():
    df = q.quality_counts(pd.DataFrame({"run_at": ["2026-11-23 10:00", "2026-11-22 10:00", "2026-11-24"],
                                        "detail": ["10 in, 8 passed, 2 quarantined",
                                                   "20 in, 15 passed, 5 quarantined", "garbled"]}))
    assert list(df["quarantined"]) == [5, 2] and list(df["passed"]) == [15, 8]     # sorted by time


def _history_db(run_log: bool):
    con = _kpi_db(run_log=False)
    con.execute("DROP TABLE load_log")
    con.execute("CREATE TABLE load_log (load_id INT, load_date DATE, loaded_at TIMESTAMP, products_rows_in BIGINT, "
                "products_rows_loaded BIGINT)")
    con.execute("INSERT INTO load_log VALUES (1, '2026-11-21', '2026-11-21 03:00:00', 990, 900), "
                "(2, '2026-11-22', '2026-11-22 03:00:00', 520, 500)")
    con.execute("CREATE TABLE quality_log (run_at TIMESTAMP, dataset VARCHAR, check_name VARCHAR, detail VARCHAR)")
    con.execute("""INSERT INTO quality_log VALUES
        ('2026-11-22 04:59:00', 'products', 'row_counts_add_up', '520 in, 500 passed, 20 quarantined'),
        ('2026-11-22 04:59:00', 'usda', 'row_counts_add_up', '99 in, 90 passed, 9 quarantined'),
        ('2026-11-22 04:59:00', 'products', 'pass_rate', '96% passed')""")
    if run_log:
        con.execute("CREATE TABLE run_log (run_id INT, started_at TIMESTAMP, finished_at TIMESTAMP, status VARCHAR, "
                    "steps VARCHAR, rows_staged_products BIGINT, rows_loaded_products BIGINT, "
                    "rows_quarantined_products BIGINT)")
        con.execute("""INSERT INTO run_log VALUES
            (1, '2026-11-23 02:00', '2026-11-23 02:30', 'success', '{"_mode": "full"}', 630, 600, 30),
            (2, '2026-11-24 02:00', '2026-11-24 02:30', 'failed', '{"_mode": "full"}', NULL, NULL, NULL),
            (3, '2026-11-25 02:00', '2026-11-25 02:30', 'success', '{"_mode": "full"}', 635, 610, 25),
            (4, '2026-11-26 02:00', '2026-11-26 02:05', 'success', '{"_mode": "demo"}', 40, 38, 2)""")
    return con


def test_history_from_run_log_keeps_successful_runs():
    with _history_db(run_log=True) as con:
        h = q.fetch_history(con)
    assert h["source"] == "run_log"
    assert list(h["loads"]["products_loaded"]) == [600, 610, 38] and set(h["loads"]["status"]) == {"success"}
    assert list(h["loads"]["is_test"]) == [False, False, True]                # _mode == "demo"
    assert list(h["quarantine"]["quarantined"]) == [30, 25, 2]
    view = q.visible_history(h, hide_tests=True)
    assert list(view["loads"]["products_loaded"]) == [600, 610] and view["hidden_loads"] == 1
    assert list(view["quarantine"]["quarantined"]) == [30, 25]


def test_history_falls_back_to_load_log_and_matches_quarantine():
    with _history_db(run_log=False) as con:
        h = q.fetch_history(con)
    loads = h["loads"]
    assert h["source"] == "load_log" and list(loads["products_loaded"]) == [900, 500]
    assert np.isnan(loads["quarantined"].iloc[0])           # no quality run passed 900 rows
    assert loads["quarantined"].iloc[1] == 20               # the run that passed 500 rows (products only)
    assert list(h["quarantine"]["quarantined"]) == [20]


def test_history_lebanese_products_per_load_date():
    with _history_db(run_log=False) as con:
        leb = q.fetch_history(con)["lebanon"]
    assert list(leb["products"]) == [50, 10]                # the older load date, then the latest
    assert list(leb["at"].dt.strftime("%Y-%m-%d")) == ["2026-11-01", "2026-11-22"]


def test_history_on_an_empty_warehouse():
    with duckdb.connect(":memory:") as con:
        h = q.fetch_history(con)
    assert h["source"] is None and h["loads"].empty and h["quarantine"].empty


# ---------------------------------------------------------------------------------------------
# Colour theme: one source of truth
# ---------------------------------------------------------------------------------------------
import re
from pathlib import Path

from dashboard import theme

DASHBOARD = Path(q.__file__).resolve().parent
HEX = re.compile(r"#[0-9A-Fa-f]{6}\b|#[0-9A-Fa-f]{3}\b")


def test_no_hex_colour_outside_theme_and_css_root():
    for py in DASHBOARD.glob("*.py"):
        if py.name != "theme.py":
            assert not HEX.findall(py.read_text(encoding="utf-8")), f"hex colour hard-coded in {py.name}"
    for js in (DASHBOARD / "assets").glob("*.js"):
        assert not HEX.findall(js.read_text(encoding="utf-8")), f"hex colour hard-coded in {js.name}"
    css = (DASHBOARD / "assets" / "style.css").read_text(encoding="utf-8")
    root_end = css.index("}", css.index(":root"))
    assert not HEX.findall(css[root_end:]), "style.css uses a hex colour outside :root"


def test_css_variables_match_theme():
    css = (DASHBOARD / "assets" / "style.css").read_text(encoding="utf-8")
    root = css[css.index(":root"):css.index("}", css.index(":root"))]
    norm = lambda v: re.sub(r"\s+", "", v).upper()
    defined = {k: norm(v) for k, v in re.findall(r"(--[\w-]+):\s*((?:#|rgba\()[^;]+);", root)}
    expected = {k: norm(v) for k, v in theme.css_variables().items()}
    assert defined == expected


def test_countries_are_told_apart_without_relying_on_colour():
    """The pastel fills are almost equal in grayscale (theme.py notes), so every country bar must carry
    a value label, a 2 px outline in the country's line colour, a legend entry, and a fixed order."""
    from dashboard import app
    stats = q.apply_min_rule(q.summarise(_values({("snacks", "Lebanon"): [5] * 40,
                                                  ("snacks", "France"): [9] * 40}), "sugar"))
    usda = q.usda_reference(pd.DataFrame({"study_category": ["snacks"], "sugars_100g": [7.0], "salt_100g": [1.0]}),
                            "sugar")
    figs = [app.comparison_figure(stats, usda, "sugar", s, ["snacks"]) for s in ("median", "mean")]
    figs.append(app.counts_figure(stats, "sugar", ["snacks"]))
    for fig in figs:
        bars = [tr for tr in fig.data if tr.type == "bar"]
        assert [b.name for b in bars[:2]] == ["Lebanon", "France"]                 # Lebanon = left bar
        for bar, country in zip(bars[:2], ["Lebanon", "France"]):
            assert bar.showlegend is not False
            assert (bar.marker.line.color, bar.marker.line.width) == (theme.COUNTRY_LINE[country], 2)
        labelled = [tr for tr in bars if tr.text is not None]
        assert sum(len(tr.text) for tr in labelled) == 2                         # one value label per bar

    def lightness(h):                                   # CIE L*: the USA diamond must stand out on a France bar
        lin = [(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
               for c in (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))]
        return 116 * (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]) ** (1 / 3) - 16
    assert abs(lightness(theme.COLORS["usa"]) - lightness(theme.COLORS["france"])) >= 18


def test_figures_use_the_theme_colours():
    from dashboard import app
    stats = q.apply_min_rule(q.summarise(_values({("snacks", "Lebanon"): [5] * 40,
                                                  ("snacks", "France"): [9] * 40}), "sugar"))
    usda = q.usda_reference(pd.DataFrame({"study_category": ["snacks"], "sugars_100g": [7.0], "salt_100g": [1.0]}),
                            "sugar")
    for statistic in ("median", "mean"):
        fig = app.comparison_figure(stats, usda, "sugar", statistic, ["snacks"])
        bars = {tr.name: tr for tr in fig.data if tr.type == "bar" and tr.showlegend is not False}
        assert bars["Lebanon"].marker.color == theme.COLORS["lebanon"]
        assert bars["France"].marker.color == theme.COLORS["france"]
        assert all(tr.textfont.color == theme.COLORS["text"] for tr in fig.data if tr.type == "bar")
        diamond = next(tr for tr in fig.data if tr.name == "USA (USDA)")
        assert diamond.marker.color == theme.COLORS["usa"]
        assert (diamond.marker.line.color, diamond.marker.line.width) == (theme.UI["surface"], 2)
    counts = app.counts_figure(stats, "sugar", ["snacks"])
    assert {tr.name: tr.marker.color for tr in counts.data if tr.type == "bar"} == {
        "Lebanon": theme.COLORS["lebanon"], "France": theme.COLORS["france"]}
    assert counts.layout.shapes[0].line.color == theme.COLORS["threshold"]
    legend_line = next(tr for tr in counts.data if tr.type == "scatter")
    assert legend_line.line.color == theme.COLORS["threshold"]       # legend entry = the line's colour
    donut = app.donut_figure(q.donut_shares({"total": 10, "in_study": 2, "no_tags": 6, "no_tags_outside": 6}))
    assert list(donut.data[0].marker.colors) == [theme.COLORS["compared"], theme.COLORS["tagged"], theme.COLORS["missing"]]
    loads = pd.DataFrame({"at": pd.to_datetime(["2026-11-01", "2026-11-02"]), "status": ["success"] * 2,
                          "products_loaded": [10, 12], "quarantined": [1.0, None]})
    hist = app.history_figure(loads).data[0]
    assert hist.line.color == theme.COLORS["history"]
    assert hist.fillcolor == theme.rgba(theme.COLORS["history-fill"], 0.25) == theme.HISTORY_FILL
    assert (hist.line.width, hist.line.shape) == (3, "spline")
    assert hist.marker.line.color == theme.UI["surface"]
    quar = app.quarantine_figure(pd.DataFrame({"at": loads["at"], "quarantined": [3, 4]})).data[0]
    assert quar.line.color == theme.COLORS["quarantine"]


def test_kpi_tiles_and_sidebar_use_the_theme():
    from dashboard import app
    sparks = {"lebanon": (pd.to_datetime(["2026-11-01", "2026-11-02"]), [10, 11]),
              "quarantine": (pd.to_datetime(["2026-11-01"]), [3])}
    k = {"products": {"Lebanon": 10, "France": 20}, "pct_lebanon_no_score": 50.0, "lebanon_no_score": 5,
         "lebanon_total": 10, "quarantined_products": 3, "quarantined_usda": 1,
         "coverage": {"pct_no_tags": 60.0, "pct_in_study": 40.0, "in_study": 4}}
    history = {"lebanon": pd.DataFrame({"at": sparks["lebanon"][0], "products": sparks["lebanon"][1]}),
               "quarantine": pd.DataFrame({"at": sparks["quarantine"][0], "quarantined": sparks["quarantine"][1],
                                           "is_test": [False]}),
               "loads": pd.DataFrame({"at": [], "is_test": []})}
    tiles = app.kpi_row(k, history).children
    assert [tile.className for tile in tiles] == ["kpi tone-lavender", "kpi tone-pink", "kpi tone-peach", "kpi tone-sky"]
    graphs = {tile.className: tile.children[-1] for tile in tiles if hasattr(tile.children[-1], "figure")}
    assert graphs["kpi tone-lavender"].figure.data[0].line.color == theme.TILES["lavender"]["icon"]
    assert graphs["kpi tone-sky"].figure.data[0].line.color == theme.TILES["sky"]["icon"]
    links = app.sidebar().children[1].children
    assert [a.href for a in links] == ["#overview", "#glance", "#sugar-salt", "#nutri-score", "#coverage",
                                       "#pipeline", "#quarantine-rules"]


def test_bar_trace_order_is_fixed_for_the_css_glow():
    """style.css glows bars by position: barlayer trace 1 = Lebanon, trace 2 = France."""
    from dashboard import app
    stats = q.apply_min_rule(q.summarise(_values({("snacks", "Lebanon"): [5] * 40,
                                                  ("snacks", "France"): [9] * 40}), "sugar"))
    usda = q.usda_reference(pd.DataFrame({"study_category": ["snacks"], "sugars_100g": [7.0], "salt_100g": [1.0]}),
                            "sugar")
    for statistic in ("median", "mean"):
        bars = [tr for tr in app.comparison_figure(stats, usda, "sugar", statistic, ["snacks"]).data
                if tr.type == "bar"]
        assert [b.name for b in bars[:2]] == ["Lebanon", "France"]
        assert all(b.showlegend is False for b in bars[2:])            # label-only bars come after
    bars = [tr for tr in app.counts_figure(stats, "sugar", ["snacks"]).data if tr.type == "bar"]
    assert [b.name for b in bars] == ["Lebanon", "France"]


def test_bar_charts_animate_and_use_the_glow_palette():
    from dashboard import app
    stats = q.apply_min_rule(q.summarise(_values({("snacks", "Lebanon"): [5] * 40,
                                                  ("snacks", "France"): [9] * 40}), "sugar"))
    usda = q.usda_reference(pd.DataFrame({"study_category": ["snacks"], "sugars_100g": [7.0], "salt_100g": [1.0]}),
                            "sugar")
    figs = [app.comparison_figure(stats, usda, "sugar", "median", ["snacks"]),
            app.counts_figure(stats, "sugar", ["snacks"]),
            app.nutriscore_figure(NUTRI, "snacks", True)]
    for fig in figs[:2] + [app.nutriscore_figure(NUTRI, "snacks", False)]:
        assert fig.layout.transition.duration == 500 and fig.layout.transition.easing == "cubic-in-out"
    # no animation with the striped 'no score' part: Plotly crashes animating pattern fills
    assert figs[2].layout.transition.duration is None
    nutri = {tr.name: tr for tr in figs[2].data}
    assert nutri["A"].marker.color == theme.NUTRISCORE["a"] and nutri["E"].marker.color == theme.NUTRISCORE["e"]
    assert (nutri["C"].marker.line.color, nutri["C"].marker.line.width) == (theme.UI["surface"], 2)
    lebanon = figs[0].data[0]
    assert lebanon.hoverlabel.bordercolor == theme.COLORS["lebanon-line"]  # tooltip border = series outline
    assert (lebanon.textfont.size, lebanon.textfont.weight, lebanon.textfont.color) == (13, "bold", theme.COLORS["text"])


# ---------------------------------------------------------------------------------------------
# Test/demo runs, run-date axis, one pipeline status
# ---------------------------------------------------------------------------------------------
FULL_LOG = """2026-11-23 00:53:13 INFO [off_export] done: {'rows_kept': 369903, 'limited_run': False, \
'france_categories': ['en:snacks', 'en:dairies']}
2026-11-23 01:06:44 INFO [load_warehouse] load done: {'load_date': datetime.date(2026, 11, 22), \
'products_rows_in': 520, 'products_rows_loaded': 500, 'product_versions_inserted': 3}
2026-11-23 01:06:45 INFO ---------------- SUMMARY ----------------"""
DEMO_LOG = FULL_LOG.replace("SUMMARY ---", "SUMMARY (DEMO MODE) ---")


def test_parse_pipeline_log_full_and_demo():
    full = q.parse_pipeline_log(FULL_LOG)
    assert full == [{"load_date": pd.Timestamp(2026, 11, 22), "rows_in": 520, "rows_loaded": 500,
                     "mode": "full", "full_setup": True}]
    demo = q.parse_pipeline_log(DEMO_LOG)[0]
    assert demo["mode"] == "demo" and demo["full_setup"] is False
    assert q.parse_pipeline_log("no load in this log") == []


def test_history_from_load_log_hides_loads_before_the_first_full_setup_load(tmp_path):
    (tmp_path / "pipeline_20261122_010000.log").write_text(FULL_LOG, encoding="utf-8")
    with _history_db(run_log=False) as con:
        con.execute("INSERT INTO quality_log VALUES ('2026-11-21 02:00:00', 'products', 'row_counts_add_up', "
                    "'990 in, 900 passed, 90 quarantined')")
        h = q.fetch_history(con, log_dir=tmp_path)
    loads = h["loads"]
    assert list(loads["is_test"]) == [True, False]          # load 1 came before the logged full-setup load 2
    assert "before the first full load" in loads["test_reason"].iloc[0]
    assert loads["quarantined"].iloc[0] == 90 and loads["quarantined"].iloc[1] == 20
    quality = h["quarantine"].set_index("rows_in")
    assert bool(quality.loc[990, "is_test"]) and not bool(quality.loc[520, "is_test"])   # same input as load 1
    view = q.visible_history(h, hide_tests=True)
    assert list(view["loads"]["products_loaded"]) == [500] and list(view["quarantine"]["quarantined"]) == [20]
    assert (view["hidden_loads"], view["hidden_quality"]) == (1, 1)
    shown = q.visible_history(h, hide_tests=False)
    assert len(shown["loads"]) == 2 and len(shown["quarantine"]) == 2          # nothing is deleted


def test_history_without_logs_marks_nothing_as_test(tmp_path):
    with _history_db(run_log=False) as con:
        h = q.fetch_history(con, log_dir=tmp_path / "no_logs")
    assert not h["loads"]["is_test"].any() and not h["quarantine"]["is_test"].any()


def test_demo_log_marks_its_load_as_test(tmp_path):
    (tmp_path / "pipeline_20261122_010000.log").write_text(DEMO_LOG, encoding="utf-8")
    with _history_db(run_log=False) as con:
        loads = q.fetch_history(con, log_dir=tmp_path)["loads"]
    assert list(loads["is_test"]) == [False, True] and loads["test_reason"].iloc[1] == "demo run"


def test_run_labels_are_one_per_run_and_unique():
    at = pd.to_datetime(["2026-11-22 22:11:00", "2026-11-22 23:06:00", "2026-11-23 23:28:07",
                         "2026-11-23 23:28:58", "2026-11-29 02:51:00"])
    labels = q.run_labels(at)
    assert labels == ["Nov 22 22:11", "Nov 22 23:06", "Nov 23 23:28:07", "Nov 23 23:28:58", "Nov 29"]
    assert len(set(labels)) == len(labels)


def test_history_charts_use_a_category_axis_of_run_dates():
    from dashboard import app
    loads = pd.DataFrame({"at": pd.to_datetime(["2026-11-01", "2026-11-09"]), "status": ["success"] * 2,
                          "products_loaded": [10, 12], "quarantined": [1.0, None]})
    fig = app.history_figure(loads)
    assert fig.layout.xaxis.type == "category" and list(fig.data[0].x) == ["Nov 01", "Nov 09"]   # no empty days


def test_footer_and_section_read_the_same_status():
    from dashboard import app
    hist = {"source": "load_log",
            "loads": pd.DataFrame({"at": pd.to_datetime(["2026-11-20 00:00", "2026-11-29 02:51"])})}
    status = q.pipeline_status({"latest_run": None}, hist)
    assert status == {"source": "load_log", "at": pd.Timestamp("2026-11-29 02:51")}
    footer_text = app.status_text(status)[-1]
    assert footer_text == "Latest load: 2026-11-29 (no run_log entry)"
    view = {"loads": pd.DataFrame({"products_loaded": [7]}), "hidden_loads": 0}
    assert app.history_summary(view, status)[0] == footer_text
    run = {"status": "success", "at": pd.Timestamp("2026-11-30 03:00"), "failed_steps": ""}
    assert q.pipeline_status({"latest_run": run}, hist)["source"] == "run_log"


def test_every_chart_has_a_stable_class_and_an_explicit_height():
    from dashboard import app
    layout = app.serve_layout() if q.warehouse_exists() else None
    if layout is None:
        pytest.skip("no warehouse")
    graphs = []

    def walk(node):
        if getattr(node, "_type", "") == "Graph":
            graphs.append(node)
        for child in (node.children if isinstance(getattr(node, "children", None), list)
                      else [getattr(node, "children", None)]):
            if child is not None and hasattr(child, "_type"):
                walk(child)
    walk(layout)
    charts = {g.id: g for g in graphs if getattr(g, "id", None)}
    assert "chart-countries" in charts["comparison"].className and "chart-countries" in charts["counts"].className
    assert "chart-nutriscore" in charts["nutriscore"].className
    for g in graphs:
        assert g.style and g.style.get("height", "").endswith("px"), g.className


# ---------------------------------------------------------------------------------------------
# "At a glance": % difference Lebanon vs France
# ---------------------------------------------------------------------------------------------
def _glance_values(lebanon, france, category="snacks"):
    return _values({(category, "Lebanon"): lebanon, (category, "France"): france})


def test_pct_difference_value_and_sign():
    up = q.pct_difference(_glance_values([20.0] * 40, [10.0] * 40), "sugar", "median").iloc[0]
    assert up["comparable"] and up["pct"] == pytest.approx(100)          # Lebanon higher -> positive
    down = q.pct_difference(_glance_values([5.0] * 40, [10.0] * 40), "sugar", "mean").iloc[0]
    assert down["pct"] == pytest.approx(-50)                              # France higher -> negative
    assert (down["lb"], down["fr"], down["n_lb"], down["n_fr"]) == (5.0, 10.0, 40, 40)


def test_pct_difference_bootstrap_interval_is_reproducible_and_contains_the_estimate():
    rng = np.random.default_rng(1)
    vals = _glance_values(list(rng.gamma(2, 3, 60)), list(rng.gamma(2, 2, 500)))
    a = q.pct_difference(vals, "sugar", "median").iloc[0]
    b = q.pct_difference(vals, "sugar", "median").iloc[0]
    assert (a["ci_low"], a["ci_high"]) == (b["ci_low"], b["ci_high"])     # seeded
    assert a["ci_low"] < a["pct"] < a["ci_high"]


def test_pct_difference_marks_fewer_than_30_as_not_comparable():
    row = q.pct_difference(_glance_values([20.0] * 16, [10.0] * 40), "sugar", "median").iloc[0]
    assert not row["comparable"] and row["pct"] == 0 and np.isnan(row["ci_low"])
    assert row["reason"] == "LB n=16"
    zero = q.pct_difference(_glance_values([1.0] * 40, [0.0] * 40), "sugar", "median").iloc[0]
    assert not zero["comparable"] and zero["reason"] == "France value is 0"   # no % of zero


def test_large_group_bootstrap_is_centred_on_the_statistic():
    rng = np.random.default_rng(2)
    x = rng.normal(50, 10, q.BOOTSTRAP_MAX_N * 2)
    med = q.bootstrap_replicates(x, "median", np.random.default_rng(0))
    mean = q.bootstrap_replicates(x, "mean", np.random.default_rng(0))
    assert np.median(med) == pytest.approx(np.median(x), abs=0.2)
    assert mean.std() == pytest.approx(x.std() / np.sqrt(len(x)), rel=0.1)


def test_glance_takeaway_counts_only_comparable_categories():
    sugar = pd.DataFrame({"comparable": [True, True, True, False], "pct": [-10.0, -20.0, 5.0, 0.0]})
    salt = pd.DataFrame({"comparable": [True, True, False], "pct": [30.0, 10.0, 0.0]})
    assert q.glance_takeaway(sugar, salt, "median") == (
        "Lebanon is saltier in 2 of 2 comparable categories and less sweet in 2 of 3 (median).")


def test_glance_figure_keeps_trace_order_and_shows_not_comparable_at_zero():
    from dashboard import app
    vals = pd.concat([_glance_values([20.0] * 40, [10.0] * 40, "snacks"),
                      _glance_values([20.0] * 16, [10.0] * 40, "dairies")])
    g = {m: q.pct_difference(vals, m, "median") for m in q.METRICS}
    fig = app.glance_figure(g, "median", ["snacks", "dairies"])
    for panel in ("x", "x2"):
        names = [tr.name for tr in fig.data if tr.xaxis == panel]
        assert names == ["Lebanon higher", "France higher", "Not comparable"]
    nc = next(tr for tr in fig.data if tr.name == "Not comparable" and tr.xaxis == "x")
    assert list(nc.x) == [0] and nc.marker.symbol == "circle-open" and nc.text[0] == "not comparable (LB n=16)"
    lb = next(tr for tr in fig.data if tr.name == "Lebanon higher" and tr.xaxis == "x")
    assert lb.marker.color == theme.COLORS["lebanon"] and lb.marker.line.color == theme.COLORS["lebanon-line"]


# ---------------------------------------------------------------------------------------------
# "Why rows were quarantined"
# ---------------------------------------------------------------------------------------------
def test_count_quarantine_rules_splits_on_semicolons():
    df = q.count_quarantine_rules(["barcode_format; cleaning_flags", "cleaning_flags", " nutrient_range ;cleaning_flags",
                                   None, ""])
    assert df.to_dict("list") == {"rule": ["cleaning_flags", "barcode_format", "nutrient_range"], "n": [3, 1, 1]}


def test_quarantine_rules_on_a_tiny_in_memory_duckdb():
    with duckdb.connect(":memory:") as con:
        con.execute("CREATE TABLE quarantine_products (gtin14 VARCHAR, quarantine_reason VARCHAR, checked_at TIMESTAMP)")
        con.executemany("INSERT INTO quarantine_products VALUES (?, ?, ?)", [
            ("1", "a_rule; b_rule", "2026-11-29 05:00"), ("2", "a_rule", "2026-11-29 05:00"),
            ("3", "b_rule; c_rule", "2026-11-29 05:00"),
            ("9", "old_rule", "2026-11-01 05:00")])                       # older run: ignored
        con.execute("CREATE TABLE quality_log (run_at TIMESTAMP, dataset VARCHAR, check_name VARCHAR, severity VARCHAR, "
                    "description VARCHAR, n_failed BIGINT, passed BOOLEAN, detail VARCHAR)")
        con.execute("""INSERT INTO quality_log VALUES
            ('2026-11-29 05:00', 'products', 'a_rule', 'quarantine', 'rule A', 2, false, ''),
            ('2026-11-29 05:00', 'products', 'b_rule', 'quarantine', 'rule B', 2, false, ''),
            ('2026-11-29 05:00', 'products', 'c_rule', 'quarantine', 'rule C', 1, false, ''),
            ('2026-11-29 05:00', 'products', 'name_present', 'warn', 'name not empty', 40, false, ''),
            ('2026-11-29 05:00', 'products', 'min_per_category', 'warn', '>= 30', 1, false, 'not comparable: spreads')""")
        r = q.fetch_quarantine_rules(con)
        assert r["source"] == "quarantine_products" and r["rows"] == 3
        assert r["rules"][["rule", "n"]].to_dict("list") == {"rule": ["a_rule", "b_rule", "c_rule"], "n": [2, 2, 1]}
        assert r["rules"]["n"].sum() > r["rows"]                          # a row can fail several rules
        assert list(r["rules"]["description"]) == ["rule A", "rule B", "rule C"]
        assert list(r["warn"]["check_name"]) == ["name_present", "min_per_category"]
        con.execute("DROP TABLE quarantine_products")                     # fallback: quality_log n_failed
        r = q.fetch_quarantine_rules(con)
        assert r["source"] == "quality_log" and list(r["rules"]["n"]) == [2, 2, 1]


def test_sidebar_has_at_a_glance_second_and_the_quarantine_rules():
    from dashboard import app
    hrefs = [a.href for a in app.sidebar().children[1].children]
    assert hrefs[:2] == ["#overview", "#glance"] and "#quarantine-rules" in hrefs


# ---------------------------------------------------------------------------------------------
# One load date for every section (bug: "At a glance" showed 44 Lebanese beverages from the
# 29 Nov load while section 1 showed 80 from the 2 Dec load)
# ---------------------------------------------------------------------------------------------
def _load(path, n_lebanon_beverages, load_date):
    rows = (_rows("france", "beverages", 40, 1000)
            + [product(f"{2000 + i:014d}", country="lebanon", category="beverages",
                       sugars=1.0 if i < 44 else 20.0) for i in range(n_lebanon_beverages)])
    build_warehouse(path, pd.DataFrame(rows), usda(), load_date)


def _lebanese_beverages(df, n_col="n"):
    return int(df[(df["study_category"] == "beverages") & (df["country"] == "Lebanon")][n_col].iloc[0])


def test_glance_and_section_1_use_the_same_load_date_and_n(tmp_path):
    db, tags = tmp_path / "two_loads.duckdb", tmp_path / "no_tags.parquet"
    _load(db, 44, date(2026, 11, 29))
    _load(db, 80, date(2026, 12, 2))

    data = q.load_all(db, tags)
    section_1 = q.summarise(data["values"], "sugar")                      # what section 1 draws
    for statistic in q.STATISTICS:
        g = q.glance(statistic, db, tags)                                 # what "At a glance" draws
        assert g["date_key"] == data["date_key"] == 20261202
        glance_n = int(g["sugar"].set_index("study_category").loc["beverages", "n_lb"])
        assert glance_n == _lebanese_beverages(section_1) == 80
    # the other sections read the same load too
    assert _lebanese_beverages(data["comparison"], "n_with_sugars") == 80
    assert data["kpis"]["products"]["Lebanon"] == 80
    nutri = data["nutriscore"]
    assert nutri[(nutri["country"] == "Lebanon") & (nutri["study_category"] == "beverages")]["n_products"].sum() == 80


def test_a_new_load_is_never_hidden_by_the_cache(tmp_path):
    db, tags = tmp_path / "w.duckdb", tmp_path / "no_tags.parquet"
    _load(db, 44, date(2026, 11, 29))
    before = q.data_version(db, tags)
    assert q.load_all(db, tags)["date_key"] == q.glance("median", db, tags)["date_key"] == 20261129
    assert int(q.glance("median", db, tags)["sugar"].set_index("study_category").loc["beverages", "n_lb"]) == 44

    _load(db, 80, date(2026, 12, 2))                                      # a new load while the app runs
    assert q.data_version(db, tags) != before
    g = q.glance("median", db, tags)
    assert q.load_all(db, tags)["date_key"] == g["date_key"] == 20261202
    assert int(g["sugar"].set_index("study_category").loc["beverages", "n_lb"]) == 80


def test_load_with_version_matches_data_version(tmp_path):
    db, tags = tmp_path / "w.duckdb", tmp_path / "no_tags.parquet"
    _load(db, 44, date(2026, 11, 29))
    version, data = q.load_with_version(db, tags)
    assert version == q.data_version(db, tags) and version.startswith("20261129-")
    assert str(tmp_path) not in version                       # no file paths in the page
    g_version, g_data, g = q.glance_with_version("median", db, tags)
    assert g_version == version and g_data is data and g["date_key"] == data["date_key"]


def test_fetches_match_the_warehouse_views(db):
    with duckdb.connect(str(db), read_only=True) as con:
        keys = ["country", "study_category"]
        mine = q.fetch_comparison(con).sort_values(keys).reset_index(drop=True)
        view = con.execute("SELECT * FROM v_category_comparison").df().sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(mine, view, check_dtype=False)
        keys = ["country", "study_category", "grade"]
        mine = q.fetch_nutriscore(con).sort_values(keys).reset_index(drop=True)
        view = (con.execute("SELECT country, study_category, grade, n_products FROM v_nutriscore_distribution")
                .df().sort_values(keys).reset_index(drop=True))
        pd.testing.assert_frame_equal(mine, view, check_dtype=False)


def test_callbacks_never_mix_a_new_load_into_an_older_page(monkeypatch):
    from dash.exceptions import PreventUpdate

    from dashboard import app
    monkeypatch.setattr(q, "load_with_version", lambda: ("20261202|new", {"date_key": 20261202}))
    assert app._data_for("20261202|new")["date_key"] == 20261202
    with pytest.raises(PreventUpdate):
        app._data_for("20261129|old")                    # page built on the older load: no update
    monkeypatch.setattr(q, "warehouse_exists", lambda: True)
    monkeypatch.setattr(q, "data_version", lambda: "20261202|new")
    assert app.check_version(1, "20261129|old") == "20261202|new"   # -> the page reloads
    with pytest.raises(PreventUpdate):
        app.check_version(1, "20261202|new")             # same version: nothing to do
