"""Read the warehouse for the dashboard. No Dash code here.

Two kinds of functions:
  * fetch_* / compute_kpis: run SQL on an open DuckDB connection and return DataFrames / dicts.
  * everything else: pure calculations, DataFrame in -> DataFrame out (easy to test).

The database is opened read-only, so the dashboard can never change the warehouse.
Every section shows the same load date: latest_date_key() is read once per warehouse version
(load_all) and passed to every fetch. Sources: fact_product_nutrition and its dimensions on that
load date (same SQL as the views v_category_comparison and v_nutriscore_distribution),
ref_usda_food, and the log tables load_log, run_log, quality_log, quarantine_products.
"""
from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

WAREHOUSE_PATH = Path(__file__).resolve().parent.parent / "data" / "warehouse" / "nutrition.duckdb"
# categories_tags is not stored in the warehouse (dim_product keeps only name, brands, quantity).
# It is read from the quality step's output, the same file the loader loads, joined on gtin14.
STAGING_PRODUCTS_PATH = Path(__file__).resolve().parent.parent / "data" / "staging" / "products_passed.parquet"

STUDY_CATEGORIES = ["snacks", "dairies", "cereals-and-potatoes", "beverages", "condiments", "spreads"]
GRADES = ["a", "b", "c", "d", "e", "unknown"]
COUNTRIES = ["Lebanon", "France"]
MIN_COMPARABLE = 30
STATISTICS = ["median", "mean"]
METRICS = {   # metric -> columns in v_category_comparison / the fact table
    "sugar": {"avg": "avg_sugars_100g", "n": "n_with_sugars", "ok": "comparable_sugar", "col": "sugars_100g"},
    "salt": {"avg": "avg_salt_100g", "n": "n_with_salt", "ok": "comparable_salt", "col": "salt_100g"},
}


def label(category: str) -> str:
    """Display label used everywhere: 'cereals-and-potatoes' -> 'Cereals and potatoes'."""
    return category.replace("-", " ").capitalize()


# =====================================================================================
# Connection helpers
# =====================================================================================
def warehouse_exists(db_path=WAREHOUSE_PATH) -> bool:
    return Path(db_path).exists()


def connect(db_path=WAREHOUSE_PATH):
    return duckdb.connect(str(db_path), read_only=True)


def _query(sql: str, params=None, db_path=WAREHOUSE_PATH) -> pd.DataFrame:
    with connect(db_path) as con:
        return con.execute(sql, params or []).df()


def _table_exists(con, name: str) -> bool:
    return bool(con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?",
                            [name]).fetchone()[0])


def latest_date_key(con) -> int | None:
    """The load date every section of the page shows: the latest date_key in the fact table.

    This is the ONLY place the dashboard decides which load to show. Every fetch below takes the
    date_key as a parameter, and load_all() reads it once and passes the same value to all of them,
    so no two sections can show different loads."""
    return con.execute("SELECT max(date_key) FROM fact_product_nutrition").fetchone()[0]


def _file_stamp(path: Path):
    return (path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None


def _stamp(db_path, tags_path=STAGING_PRODUCTS_PATH) -> tuple:
    """Changes whenever the warehouse (or the staging file) is rewritten: used as a cache key.

    The DuckDB write-ahead log (<db>.wal) is part of the key: a load whose changes are still in the
    .wal (not yet checkpointed into the main file) must not leave an older cached result in place."""
    db = Path(db_path)
    return (str(db_path), *_file_stamp(db), _file_stamp(db.with_name(db.name + ".wal")),
            str(tags_path), _file_stamp(Path(tags_path)))


# =====================================================================================
# Fetch (SQL). Each takes the load date to show; None means latest_date_key(con).
# =====================================================================================
VALUES_SQL = """
SELECT c.country, k.study_category, f.sugars_100g, f.salt_100g
FROM fact_product_nutrition f
JOIN dim_country c  ON c.country_key = f.country_key
JOIN dim_category k ON k.category_key = f.category_key
WHERE f.date_key = ?
  AND k.study_category <> 'other'
"""

# Same result as the warehouse view v_category_comparison, but for a given date_key
# (the view always picks its own max(date_key)).
COMPARISON_SQL = f"""
WITH per_group AS (
    SELECT c.country, k.study_category,
           count(*)             AS n_products,
           count(f.sugars_100g) AS n_with_sugars,
           count(f.salt_100g)   AS n_with_salt,
           avg(f.sugars_100g)   AS avg_sugars_100g,
           avg(f.salt_100g)     AS avg_salt_100g
    FROM fact_product_nutrition f
    JOIN dim_country c  ON c.country_key = f.country_key
    JOIN dim_category k ON k.category_key = f.category_key
    WHERE f.date_key = ?
    GROUP BY c.country, k.study_category)
SELECT *,
       count(*) OVER w = 2 AND min(n_with_sugars) OVER w >= {MIN_COMPARABLE} AS comparable_sugar,
       count(*) OVER w = 2 AND min(n_with_salt)   OVER w >= {MIN_COMPARABLE} AS comparable_salt
FROM per_group
WINDOW w AS (PARTITION BY study_category)
"""

# Same result as the warehouse view v_nutriscore_distribution, for a given date_key.
NUTRISCORE_SQL = """
SELECT c.country, k.study_category, n.grade, count(*) AS n_products
FROM fact_product_nutrition f
JOIN dim_country c    ON c.country_key = f.country_key
JOIN dim_category k   ON k.category_key = f.category_key
JOIN dim_nutriscore n ON n.nutriscore_key = f.nutriscore_key
WHERE f.date_key = ?
GROUP BY c.country, k.study_category, n.grade, n.sort_order
ORDER BY c.country, k.study_category, n.sort_order
"""


def _date(con, date_key):
    return latest_date_key(con) if date_key is None else date_key


def fetch_values(con, date_key=None) -> pd.DataFrame:
    """One row per product on the load date (study categories only):
    country, study_category, sugars_100g, salt_100g."""
    return con.execute(VALUES_SQL, [_date(con, date_key)]).df()


def fetch_usda_values(con) -> pd.DataFrame:
    """ref_usda_food rows: study_category, sugars_100g, salt_100g (all categories, incl. 'other')."""
    return con.execute("SELECT study_category, sugars_100g, salt_100g FROM ref_usda_food").df()


def fetch_comparison(con, date_key=None) -> pd.DataFrame:
    return con.execute(COMPARISON_SQL, [_date(con, date_key)]).df()


def fetch_nutriscore(con, date_key=None) -> pd.DataFrame:
    return con.execute(NUTRISCORE_SQL, [_date(con, date_key)]).df()


def fetch_category_tags(con, path=STAGING_PRODUCTS_PATH) -> pd.DataFrame | None:
    """Lebanese gtin14 -> categories_tags from the staging file. None if the file or column is missing."""
    path = Path(path)
    if not path.exists():
        return None
    cols = {r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]).fetchall()}
    if not {"gtin14", "country", "categories_tags"} <= cols:
        return None
    return con.execute("""SELECT CAST(gtin14 AS VARCHAR) AS gtin14, categories_tags FROM read_parquet(?)
                          WHERE lower(trim(country)) = 'lebanon'""", [str(path)]).df()


_QUALITY_COUNTS = re.compile(r"\s*(\d+) in, (\d+) passed, (\d+) quarantined")


def quality_counts(quality: pd.DataFrame) -> pd.DataFrame:
    """Parse quality_log 'row_counts_add_up' rows (run_at, detail: 'N in, P passed, Q quarantined').

    Output: at, rows_in, passed, quarantined, sorted by time. Rows whose detail does not parse are dropped.
    """
    rows = []
    for at, detail in zip(quality["run_at"], quality["detail"]):
        m = _QUALITY_COUNTS.match(detail or "")
        if m:
            rows.append({"at": pd.Timestamp(at), "rows_in": int(m.group(1)), "passed": int(m.group(2)),
                         "quarantined": int(m.group(3))})
    return pd.DataFrame(rows, columns=["at", "rows_in", "passed", "quarantined"]).sort_values("at", ignore_index=True)


def match_quarantine(loads: pd.DataFrame, quality: pd.DataFrame) -> pd.Series:
    """Quarantined rows for each load_log row, from the quality run that produced what was loaded.

    load_log has no quarantine count, and quality_log.run_at is the machine's local time while
    load_log.loaded_at is UTC, so matching by time is unreliable. The loader loads exactly the rows
    the quality step passed, so a load is matched to the latest quality run whose 'passed' equals
    products_loaded. No match (e.g. loads from an older pipeline version) -> NaN.
    """
    if quality.empty:
        return pd.Series(np.nan, index=loads.index, dtype=float)
    by_passed = quality.drop_duplicates("passed", keep="last").set_index("passed")["quarantined"]
    return loads["products_loaded"].map(by_passed).astype(float)


LOG_DIR = Path(__file__).resolve().parent.parent / "logs"     # run_pipeline.py writes pipeline_*.log here
_LOAD_DONE = re.compile(r"load done: \{'load_date': datetime\.date\((\d+), (\d+), (\d+)\), "
                        r"'products_rows_in': (\d+), 'products_rows_loaded': (\d+)")


def parse_pipeline_log(text: str) -> list[dict]:
    """The loads a run_pipeline.py log reports: load_date, rows_in, rows_loaded, mode, full_setup.

    mode:       'demo' when the log has the "(DEMO MODE)" summary, else 'full'
    full_setup: a full (non-demo) run whose export step extracted France restricted to the study
                categories ('france_categories': [...] with 'limited_run': False)
    """
    mode = "demo" if "(DEMO MODE)" in text else "full"
    full_setup = (mode == "full" and "'limited_run': False" in text
                  and re.search(r"'france_categories': \[\s*'", text) is not None)
    return [{"load_date": pd.Timestamp(int(y), int(m), int(d)), "rows_in": int(rin), "rows_loaded": int(rl),
             "mode": mode, "full_setup": full_setup}
            for y, m, d, rin, rl in _LOAD_DONE.findall(text)]


def read_pipeline_logs(log_dir=LOG_DIR) -> pd.DataFrame:
    """parse_pipeline_log() over every logs/pipeline_*.log (empty when there are no logs, e.g. in CI)."""
    rows = []
    for path in sorted(Path(log_dir).glob("pipeline_*.log")):
        rows += parse_pipeline_log(path.read_text(encoding="utf-8", errors="replace"))
    return pd.DataFrame(rows, columns=["load_date", "rows_in", "rows_loaded", "mode", "full_setup"])


def mark_test_runs(loads: pd.DataFrame, logs: pd.DataFrame) -> pd.DataFrame:
    """Add is_test and test_reason to the loads (at, products_loaded, rows_in, load_date, mode).

    A load is a test run when
      * its run was a demo (run_log steps "_mode": "demo", or its pipeline log says DEMO MODE), or
      * it happened before the first load that a pipeline log shows as a full run with France
        restricted to the study categories (earlier loads used another setup, e.g. all of France).
    A load is matched to a log by (load_date, rows_in, rows_loaded). Without any such log the
    second rule does not apply.
    """
    out = loads.copy()
    out["is_test"], out["test_reason"] = False, ""
    if out.empty:
        return out
    def key(d):
        return list(zip(pd.to_datetime(d["load_date"]).dt.normalize(), d["rows_in"], d["rows_loaded"]))
    by_key = dict(zip(key(logs), logs.to_dict("records"))) if len(logs) else {}
    matched = [by_key.get(k) for k in key(out.rename(columns={"products_loaded": "rows_loaded"}))]

    demo = (out.get("mode", pd.Series("", index=out.index)).fillna("") == "demo") | \
           pd.Series([m is not None and m["mode"] == "demo" for m in matched], index=out.index)
    out.loc[demo, ["is_test", "test_reason"]] = [True, "demo run"]

    full_at = [at for at, m in zip(out["at"], matched) if m is not None and m["full_setup"]]
    if full_at:
        early = (out["at"] < min(full_at)) & ~out["is_test"]
        out.loc[early, ["is_test", "test_reason"]] = [True, "before the first full load with the 6 France categories"]
    return out


def fetch_history(con, log_dir=LOG_DIR) -> dict:
    """Pipeline history for section 4 and the KPI sparklines.

    loads:      at, status, products_loaded, rows_in, load_date, mode, quarantined, is_test, test_reason;
                one row per successful run (run_log when it has a successful run, else load_log: a
                load_log row is only written when the load commits, so every row is a successful load)
    quarantine: at, rows_in, quarantined, is_test; product rows quarantined per run (run_log), or per
                quality run (quality_log) when run_log is empty. A quality run is a test run when it
                processed the same input as a test load (same rows_in) and no kept load.
    lebanon:    at (load date), products; Lebanese products per load date in the fact table
    source:     'run_log', 'load_log' or None
    """
    load_cols = ["at", "status", "products_loaded", "rows_in", "load_date", "mode", "quarantined"]
    out = {"loads": mark_test_runs(pd.DataFrame(columns=load_cols), pd.DataFrame()),
           "quarantine": pd.DataFrame(columns=["at", "rows_in", "quarantined", "is_test"]),
           "lebanon": pd.DataFrame(columns=["at", "products"]), "source": None}
    logs = read_pipeline_logs(log_dir)

    if _table_exists(con, "run_log"):
        runs = con.execute("""SELECT coalesce(finished_at, started_at) AS "at", status,
                                     rows_loaded_products AS products_loaded,
                                     rows_staged_products AS rows_in,
                                     CAST(coalesce(finished_at, started_at) AS DATE) AS load_date,
                                     json_extract_string(steps, '$._mode') AS mode,
                                     rows_quarantined_products AS quarantined
                              FROM run_log WHERE status = 'success' ORDER BY "at" """).df()
        if not runs.empty:
            loads = mark_test_runs(runs, logs)
            out["loads"], out["source"] = loads, "run_log"
            q = loads.dropna(subset=["quarantined"])
            out["quarantine"] = q[["at", "rows_in", "quarantined", "is_test"]].reset_index(drop=True)

    if out["source"] is None:
        quality = pd.DataFrame(columns=["at", "rows_in", "passed", "quarantined"])
        if _table_exists(con, "quality_log"):
            quality = quality_counts(con.execute("""SELECT run_at, detail FROM quality_log
                WHERE dataset = 'products' AND check_name = 'row_counts_add_up'""").df())
        if _table_exists(con, "load_log"):
            loads = con.execute("""SELECT loaded_at AS "at", 'success' AS status,
                                          products_rows_loaded AS products_loaded,
                                          products_rows_in AS rows_in, load_date, NULL AS mode
                                   FROM load_log ORDER BY loaded_at, load_id""").df()
            if not loads.empty:
                loads["quarantined"] = match_quarantine(loads, quality)
                out["loads"], out["source"] = mark_test_runs(loads, logs), "load_log"
        kept_in = set(out["loads"].loc[~out["loads"]["is_test"], "rows_in"])
        test_in = set(out["loads"].loc[out["loads"]["is_test"], "rows_in"]) - kept_in
        out["quarantine"] = quality.assign(is_test=quality["rows_in"].isin(test_in))[
            ["at", "rows_in", "quarantined", "is_test"]]

    if _table_exists(con, "fact_product_nutrition"):
        leb = con.execute("""SELECT f.date_key, count(*) AS products FROM fact_product_nutrition f
                             JOIN dim_country c ON c.country_key = f.country_key
                             WHERE c.country = 'Lebanon' GROUP BY f.date_key ORDER BY f.date_key""").df()
        leb["at"] = pd.to_datetime(leb["date_key"].astype(str), format="%Y%m%d")
        out["lebanon"] = leb[["at", "products"]]
    return out


def visible_history(hist: dict, hide_tests: bool) -> dict:
    """The history with or without test runs: {'loads', 'quarantine', 'hidden_loads', 'hidden_quality'}."""
    loads, quality = hist["loads"], hist["quarantine"]
    if not hide_tests:
        return {"loads": loads, "quarantine": quality, "hidden_loads": 0, "hidden_quality": 0}
    keep_l, keep_q = ~loads["is_test"].astype(bool), ~quality["is_test"].astype(bool)
    return {"loads": loads[keep_l].reset_index(drop=True), "quarantine": quality[keep_q].reset_index(drop=True),
            "hidden_loads": int((~keep_l).sum()), "hidden_quality": int((~keep_q).sum())}


def run_labels(at) -> list[str]:
    """Category-axis labels for runs, always unique (equal labels would merge two runs into one point):
    'Nov 23'; 'Nov 23 10:23' when that day has more runs; 'Nov 23 23:28:07' when that minute has more."""
    ts = pd.to_datetime(pd.Series(list(at)))
    day = ts.dt.strftime("%b %d")
    minute = ts.dt.strftime("%b %d %H:%M")
    second = ts.dt.strftime("%b %d %H:%M:%S")
    labels = day.where(day.map(day.value_counts()) == 1, minute)
    labels = labels.where(labels.map(labels.value_counts()) == 1, second)
    return list(labels)


def pipeline_status(kpis: dict, hist: dict) -> dict:
    """One status for the footer and section 4, from the same source.

    run_log has runs        -> {'source': 'run_log', 'status': latest run status, 'at': its time, ...}
    else load_log has loads -> {'source': 'load_log', 'at': latest load time}  ("no run_log entry")
    else                    -> {'source': None}
    """
    run = kpis.get("latest_run")
    if run is not None:
        return {"source": "run_log", "status": run["status"], "at": run["at"], "failed_steps": run["failed_steps"]}
    if hist["source"] == "load_log" and len(hist["loads"]):
        return {"source": "load_log", "at": hist["loads"]["at"].max()}
    return {"source": None}


def donut_shares(coverage: dict) -> pd.DataFrame:
    """'Where are the Lebanese products?' slices from category_coverage(): slice, n, pct (sums to 100).

    compared:     in one of the 6 study categories
    tagged_other: has category tags, but none of the 6
    no_tags:      no category tags (missing data)
    Without tags (coverage['no_tags'] is None) the last two are merged into 'outside'.
    """
    total, compared = coverage["total"], coverage["in_study"]
    if coverage["no_tags"] is None:
        rows = [("compared", compared), ("outside", total - compared)]
    else:
        # a product counts once: 'compared' wins even if its tags are missing
        no_tags = coverage.get("no_tags_outside", coverage["no_tags"])
        rows = [("compared", compared), ("tagged_other", total - compared - no_tags), ("no_tags", no_tags)]
    df = pd.DataFrame(rows, columns=["slice", "n"])
    df["pct"] = [_pct(n, total) for n in df["n"]]
    return df


@lru_cache(maxsize=4)
def _cached(stamp: tuple) -> dict:
    """All the data the page needs, read once per version of the warehouse file (~0.5 s).

    The load date is read ONCE (latest_date_key) and passed to every fetch, so all sections of the
    page show the same load. The cache key is the file stamp: a new load changes it, so an older
    result is never served after a new load."""
    db_path, tags_path = stamp[0], stamp[4]
    with connect(db_path) as con:
        date_key = latest_date_key(con)
        return {"date_key": date_key,
                "values": fetch_values(con, date_key), "usda": fetch_usda_values(con),
                "comparison": fetch_comparison(con, date_key), "nutriscore": fetch_nutriscore(con, date_key),
                "kpis": compute_kpis(con, fetch_category_tags(con, tags_path), date_key),
                "history": fetch_history(con), "quarantine_rules": fetch_quarantine_rules(con)}


def load_all(db_path=WAREHOUSE_PATH, tags_path=STAGING_PRODUCTS_PATH) -> dict:
    return _cached(_stamp(db_path, tags_path))


@lru_cache(maxsize=8)
def _glance_cached(stamp: tuple, statistic: str) -> dict:
    data = _cached(stamp)          # the same cached data (and load date) as every other section
    return {**{m: pct_difference(data["values"], m, statistic) for m in METRICS}, "date_key": data["date_key"]}


def glance(statistic: str, db_path=WAREHOUSE_PATH, tags_path=STAGING_PRODUCTS_PATH) -> dict:
    """{'sugar': pct_difference(...), 'salt': ..., 'date_key': ...} for the 'At a glance' chart
    (cached per statistic, on the same data as load_all())."""
    return _glance_cached(_stamp(db_path, tags_path), statistic)


def _version(stamp: tuple, data: dict) -> str:
    """'<date_key>-<short hash of the file stamp>', e.g. '20261202-3f9c1a2b7d10' (no file paths)."""
    digest = hashlib.sha1(repr(stamp).encode()).hexdigest()[:12]
    return f"{data['date_key']}-{digest}"


def data_version(db_path=WAREHOUSE_PATH, tags_path=STAGING_PRODUCTS_PATH) -> str:
    """A short text that changes whenever the data behind the page changes: the load date shown
    plus the file stamp. The page keeps the version it was built with and reloads itself when this
    changes, so sections built before and after a new load are never shown together."""
    stamp = _stamp(db_path, tags_path)
    return _version(stamp, _cached(stamp))


def load_with_version(db_path=WAREHOUSE_PATH, tags_path=STAGING_PRODUCTS_PATH) -> tuple[str, dict]:
    """(data_version, load_all data) from ONE look at the files, so the two always match."""
    stamp = _stamp(db_path, tags_path)
    data = _cached(stamp)
    return _version(stamp, data), data


def glance_with_version(statistic: str, db_path=WAREHOUSE_PATH,
                        tags_path=STAGING_PRODUCTS_PATH) -> tuple[str, dict, dict]:
    """(data_version, load_all data, glance data) from ONE look at the files."""
    stamp = _stamp(db_path, tags_path)
    data = _cached(stamp)
    return _version(stamp, data), data, _glance_cached(stamp, statistic)


# =====================================================================================
# Pure calculations
# =====================================================================================
_Z975 = 1.959963984540054


def t_quantile_975(df: float) -> float:
    """97.5% quantile of Student's t with df degrees of freedom.

    Cornish-Fisher expansion around the normal quantile (Abramowitz & Stegun 26.7.5); error
    < 1e-3 for df >= 3 and < 1e-5 for df >= 30. Avoids adding scipy as a dependency.
    """
    if df < 1:
        return float("nan")
    z, v = _Z975, float(df)
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    g4 = (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160
    return z + g1 / v + g2 / v**2 + g3 / v**3 + g4 / v**4


BOOTSTRAP_MAX_N = 10_000      # groups up to this size use the bootstrap, larger ones the t-interval
BOOTSTRAP_RESAMPLES = 2_000
BOOTSTRAP_SEED = 20261129     # fixed seed: the page shows the same interval on every load


def mean_ci(x: np.ndarray) -> tuple[float, float, str]:
    """95% confidence interval for the MEAN of x. Returns (low, high, method).

    Small groups (n <= BOOTSTRAP_MAX_N: every Lebanese and USDA group): percentile bootstrap,
    2 000 resamples with a fixed seed. Nutrient values are very skewed (many zeros, a few
    large values) and a t-interval on ~40 values can go below 0 g; the bootstrap stays inside
    the range of the data.
    Large groups (the French ones, up to ~100 000 values): t-interval,
    mean +/- t(0.975, n-1) * sd / sqrt(n). With that many values the mean is close to normal,
    the two methods agree, and the t-interval is much cheaper.
    n < 2: no interval (NaN).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return np.nan, np.nan, "none"
    if n <= BOOTSTRAP_MAX_N:
        means = bootstrap_replicates(x, "mean", np.random.default_rng(BOOTSTRAP_SEED))
        low, high = np.percentile(means, [2.5, 97.5])
        return float(low), float(high), "bootstrap"
    half = t_quantile_975(n - 1) * x.std(ddof=1) / math.sqrt(n)
    return float(x.mean() - half), float(x.mean() + half), "t"


def bootstrap_replicates(x: np.ndarray, statistic: str, rng, resamples: int = BOOTSTRAP_RESAMPLES) -> np.ndarray:
    """`resamples` bootstrap replicates of the mean or median of x.

    n <= BOOTSTRAP_MAX_N: plain resampling with replacement (the same draws mean_ci uses).
    Larger groups (French categories, up to ~100 000 values): resampling them 2 000 times would take
    tens of seconds, so the large-sample form of the same bootstrap distribution is drawn instead:
      mean   -> Normal(mean, sd / sqrt(n))
      median -> the order statistic at index n/2 + (sqrt(n)/2) * Z  (the bootstrap median's rank
                is Binomial(n, 1/2), which is normal for large n)
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n <= BOOTSTRAP_MAX_N:
        samples = x[rng.integers(0, n, size=(resamples, n))]
        return samples.mean(axis=1) if statistic == "mean" else np.median(samples, axis=1)
    z = rng.standard_normal(resamples)
    if statistic == "mean":
        return x.mean() + x.std(ddof=1) / math.sqrt(n) * z
    ranks = np.clip(np.round((n - 1) / 2 + math.sqrt(n) / 2 * z), 0, n - 1).astype(int)
    return np.sort(x)[ranks]


def pct_difference(values: pd.DataFrame, metric: str, statistic: str,
                   minimum: int = MIN_COMPARABLE, seed: int = BOOTSTRAP_SEED) -> pd.DataFrame:
    """Lebanon vs France per study category: pct = (LB - FR) / FR * 100, using the median or mean.

    Output (one row per study category with any value): study_category, n_lb, n_fr, lb, fr, pct,
    ci_low, ci_high, comparable, reason. The 95% interval is a percentile bootstrap of the %
    difference: both countries are resampled independently (bootstrap_replicates), seeded so the
    page shows the same interval on every load. Not comparable (fewer than `minimum` values in a
    country, or a French value of 0 so no % exists): pct = 0 and no interval; reason says why,
    e.g. "LB n=16".
    """
    stats = apply_min_rule(summarise(values, metric), minimum)
    col = METRICS[metric]["col"]
    rows = []
    for i, cat in enumerate([c for c in STUDY_CATEGORIES if c in set(stats["study_category"])]):
        part = stats[stats["study_category"] == cat].set_index("country")
        n = {c: int(part.loc[c, "n"]) if c in part.index else 0 for c in COUNTRIES}
        row = {"study_category": cat, "n_lb": n["Lebanon"], "n_fr": n["France"], "lb": np.nan, "fr": np.nan,
               "pct": 0.0, "ci_low": np.nan, "ci_high": np.nan, "comparable": False, "reason": ""}
        if all(c in part.index for c in COUNTRIES):
            row["lb"], row["fr"] = float(part.loc["Lebanon", statistic]), float(part.loc["France", statistic])
        low = [f"{'LB' if c == 'Lebanon' else 'FR'} n={n[c]}" for c in COUNTRIES if n[c] < minimum]
        if low:
            row["reason"] = ", ".join(low)
        elif row["fr"] == 0:
            row["reason"] = "France value is 0"
        else:
            rng = np.random.default_rng([seed, i, list(METRICS).index(metric)])
            x = {c: values.loc[(values["study_category"] == cat) & (values["country"] == c), col].dropna()
                 for c in COUNTRIES}
            lb_b = bootstrap_replicates(x["Lebanon"].to_numpy(), statistic, rng)
            fr_b = bootstrap_replicates(x["France"].to_numpy(), statistic, rng)
            with np.errstate(divide="ignore", invalid="ignore"):
                reps = 100 * (lb_b - fr_b) / np.where(fr_b == 0, np.nan, fr_b)
            ci = np.nanpercentile(reps, [2.5, 97.5])
            row.update(pct=100 * (row["lb"] - row["fr"]) / row["fr"], ci_low=float(ci[0]), ci_high=float(ci[1]),
                       comparable=True)
        rows.append(row)
    cols = ["study_category", "n_lb", "n_fr", "lb", "fr", "pct", "ci_low", "ci_high", "comparable", "reason"]
    return pd.DataFrame(rows, columns=cols)


def glance_takeaway(sugar: pd.DataFrame, salt: pd.DataFrame, statistic: str) -> str:
    """e.g. 'Lebanon is saltier in 3 of 4 comparable categories and less sweet in 4 of 5 (median).'
    Only comparable categories are counted (pct_difference output for sugar and salt)."""
    def part(df, more, less):
        ok = df[df["comparable"]]
        if ok.empty:
            return None
        higher, k = int((ok["pct"] > 0).sum()), len(ok)
        return f"{more} in {higher} of {k}" if higher * 2 >= k else f"{less} in {k - higher} of {k}"
    parts = [p for p in (part(salt, "saltier", "less salty"), part(sugar, "sweeter", "less sweet")) if p]
    if not parts:
        return f"No category has at least {MIN_COMPARABLE} values per country, so nothing is compared."
    text = f"Lebanon is {parts[0]} comparable categories" + (f" and {parts[1]}" if len(parts) == 2 else "")
    return f"{text} ({statistic})."


def count_quarantine_rules(reasons) -> pd.DataFrame:
    """quarantine_reason values ('a; b; c') -> rule, n (rows failing that rule), sorted descending.
    A row can fail several rules, so n adds up to more than the number of rows."""
    rules = (pd.Series(list(reasons), dtype="string").dropna().str.split(";").explode().str.strip())
    rules = rules[rules != ""]
    out = rules.value_counts().rename_axis("rule").reset_index(name="n")
    out["n"] = out["n"].astype(int)
    return out.sort_values(["n", "rule"], ascending=[False, True], ignore_index=True)


def fetch_quarantine_rules(con) -> dict:
    """Why product rows were quarantined in the latest quality run.

    rules:   rule, n, description; from quarantine_products.quarantine_reason (latest checked_at),
             or from quality_log n_failed (severity 'quarantine', latest run) when that table is missing
    rows:    number of quarantined product rows (each row once)
    warn:    check_name, n_failed, passed, detail, description of the latest run's 'warn' checks
    source:  'quarantine_products', 'quality_log' or None
    """
    out = {"rules": pd.DataFrame(columns=["rule", "n", "description"]), "rows": 0,
           "warn": pd.DataFrame(columns=["check_name", "n_failed", "passed", "detail", "description"]),
           "source": None}
    descriptions = {}
    if _table_exists(con, "quality_log"):
        latest = """FROM quality_log WHERE dataset = 'products'
                    AND run_at = (SELECT max(run_at) FROM quality_log WHERE dataset = 'products')"""
        log = con.execute(f"SELECT check_name, severity, n_failed, passed, detail, description {latest}").df()
        descriptions = dict(zip(log["check_name"], log["description"]))
        out["warn"] = log[log["severity"] == "warn"][["check_name", "n_failed", "passed", "detail", "description"]] \
            .sort_values("n_failed", ascending=False, ignore_index=True)
        q = log[(log["severity"] == "quarantine") & (log["n_failed"] > 0)]
        out["rules"] = q.rename(columns={"check_name": "rule", "n_failed": "n"})[["rule", "n"]] \
            .sort_values("n", ascending=False, ignore_index=True)
        out["source"] = "quality_log" if len(q) else None
    if _table_exists(con, "quarantine_products"):
        cols = {r[0] for r in con.execute("DESCRIBE quarantine_products").fetchall()}
        if "quarantine_reason" in cols:
            where = ("WHERE checked_at = (SELECT max(checked_at) FROM quarantine_products)"
                     if "checked_at" in cols else "")
            reasons = con.execute(f"SELECT quarantine_reason FROM quarantine_products {where}").df()
            out["rules"], out["rows"], out["source"] = (count_quarantine_rules(reasons["quarantine_reason"]),
                                                        len(reasons), "quarantine_products")
    out["rules"]["description"] = out["rules"]["rule"].map(descriptions).fillna("")
    return out


def summarise(values: pd.DataFrame, metric: str, by=("study_category", "country")) -> pd.DataFrame:
    """Per group: n (products with a value), mean, median, sd, ci_low, ci_high, ci_method.

    The confidence interval is for the mean (see mean_ci). Missing values are skipped,
    as avg() does in the view.
    """
    col = METRICS[metric]["col"]
    by = list(by)
    v = values[by + [col]].dropna(subset=[col])
    rows = []
    for key, x in v.groupby(by, observed=True)[col]:
        key = key if isinstance(key, tuple) else (key,)
        arr = x.to_numpy(dtype=float)
        low, high, method = mean_ci(arr)
        rows.append({**dict(zip(by, key)), "n": len(arr), "mean": arr.mean(), "median": float(np.median(arr)),
                     "sd": arr.std(ddof=1) if len(arr) > 1 else np.nan,
                     "ci_low": low, "ci_high": high, "ci_method": method})
    cols = by + ["n", "mean", "median", "sd", "ci_low", "ci_high", "ci_method"]
    return pd.DataFrame(rows, columns=cols).astype({"n": int})


def apply_min_rule(stats: pd.DataFrame, minimum: int = MIN_COMPARABLE) -> pd.DataFrame:
    """Add 'comparable': True when BOTH countries are present in the category and each has
    at least `minimum` products with a value (same rule as the warehouse views)."""
    wide = stats.pivot_table(index="study_category", columns="country", values="n", aggfunc="sum")
    wide = wide.reindex(columns=COUNTRIES).fillna(0)
    ok = (wide >= minimum).all(axis=1)
    return stats.assign(comparable=stats["study_category"].map(ok).fillna(False).astype(bool))


def usda_reference(usda_values: pd.DataFrame, metric: str) -> pd.DataFrame:
    """USDA mean/median/n per study category. Rows mapped to 'other' (or NULL) are left out."""
    v = usda_values[usda_values["study_category"].isin(STUDY_CATEGORIES)]
    return summarise(v, metric, by=["study_category"])


def category_order(comparison: pd.DataFrame) -> list[str]:
    """The 6 study categories by number of French products (descending). Ties and categories
    France does not have keep the STUDY_CATEGORIES order. Used by every chart."""
    fr = comparison[(comparison["country"] == "France") & comparison["study_category"].isin(STUDY_CATEGORIES)]
    n = fr.set_index("study_category")["n_products"].reindex(STUDY_CATEGORIES).fillna(0)
    return sorted(STUDY_CATEGORIES, key=lambda c: (-n[c], STUDY_CATEGORIES.index(c)))


def nutriscore_shares(dist: pd.DataFrame, include_unknown: bool) -> pd.DataFrame:
    """Shares of Nutri-Score grades per country (input: country, grade, n_products).

    include_unknown=False: only graded products (A-E); shares add up to 100 per country.
    include_unknown=True:  'unknown' (no Nutri-Score) is a part too; all 6 add up to 100.
    Output: country, grade, n_products, n_total (the denominator), pct. Every country x grade
    is present (0 if none). pct is 0 when a country has no products in the denominator.
    """
    grades = GRADES if include_unknown else GRADES[:5]
    full = pd.MultiIndex.from_product([COUNTRIES, grades], names=["country", "grade"])
    df = (dist.groupby(["country", "grade"])["n_products"].sum()
              .reindex(full, fill_value=0).reset_index())
    df["n_products"] = df["n_products"].astype(int)
    df["n_total"] = df.groupby("country")["n_products"].transform("sum").astype(int)
    df["pct"] = (100 * df["n_products"] / df["n_total"].where(df["n_total"] > 0)).fillna(0.0)
    return df


def _pct(part: float, whole: float) -> float:
    return 100.0 * part / whole if whole else 0.0


def category_coverage(lebanese: pd.DataFrame, tags: pd.DataFrame | None) -> dict:
    """How much of the Lebanese market the category comparisons can see.

    lebanese: one row per Lebanese product on the latest load (gtin14, study_category).
    tags:     gtin14, categories_tags (from staging), or None when not available.
    Returns   total, in_study (study_category is one of the 6), no_tags (categories_tags NULL or
              blank; a product with no match in `tags` also counts as no tags), tags_unmatched,
              and the shares pct_in_study / pct_no_tags. no_tags is None when tags is None.
    """
    total = len(lebanese)
    in_study = int(lebanese["study_category"].isin(STUDY_CATEGORIES).sum())
    out = {"total": total, "in_study": in_study, "pct_in_study": _pct(in_study, total),
           "no_tags": None, "pct_no_tags": None, "tags_unmatched": None}
    if tags is not None:
        t = tags.drop_duplicates("gtin14").set_index("gtin14")["categories_tags"]
        matched = lebanese["gtin14"].isin(t.index)
        value = lebanese["gtin14"].map(t)
        missing = value.isna() | (value.astype("string").str.strip() == "")
        outside = ~lebanese["study_category"].isin(STUDY_CATEGORIES)
        out.update(no_tags=int(missing.sum()), pct_no_tags=_pct(int(missing.sum()), total),
                   tags_unmatched=int((~matched).sum()), no_tags_outside=int((missing & outside).sum()))
    return out


# ---------- one-sentence takeaways (generated from the data) ----------
def _rel(lb: float, fr: float) -> str:
    if fr == 0:
        return f"{lb - fr:+.2f} g per 100 g"
    d = 100 * (lb - fr) / fr
    if abs(d) < 5:
        return "about the same amount of"
    return f"{abs(d):.0f}% {'more' if d > 0 else 'less'}"


def comparison_takeaway(stats: pd.DataFrame, metric: str, statistic: str) -> str:
    """The largest Lebanon-vs-France gap (in g per 100 g) among comparable categories only
    (stats from apply_min_rule(summarise(...))). The absolute gap picks the category, so a
    tiny base (e.g. 0.008 g of salt) cannot produce a huge but meaningless percentage."""
    ok = stats[stats["comparable"]]
    if ok.empty:
        return (f"No category has at least {MIN_COMPARABLE} products with a {metric} value in both "
                "countries, so Lebanon and France are not compared.")
    wide = ok.pivot_table(index="study_category", columns="country", values=statistic)
    wide = wide.dropna(subset=COUNTRIES)
    top = (wide["Lebanon"] - wide["France"]).abs().idxmax()
    lb, fr = wide.loc[top, "Lebanon"], wide.loc[top, "France"]
    higher = int((wide["Lebanon"] > wide["France"]).sum())
    phrase = _rel(lb, fr)
    values = f"{lb:.2f} vs {fr:.2f} g per 100 g, {statistic}"
    if phrase.startswith("about"):
        lead = f"Lebanese and French {label(top).lower()} have about the same {metric} ({values})"
    else:
        noun = "" if phrase.endswith("g") else f" {metric}"
        lead = f"Biggest gap: Lebanese {label(top).lower()} have {phrase}{noun} than French ones ({values})"
    sentence = f"{lead}. Lebanon is higher in {higher} of {len(wide)} comparable categories."
    if statistic == "mean":
        r = ok.set_index(["study_category", "country"])
        a, b = r.loc[(top, "Lebanon")], r.loc[(top, "France")]
        overlap = a["ci_low"] <= b["ci_high"] and b["ci_low"] <= a["ci_high"]
        sentence += (" The 95% intervals overlap, so this gap may be chance." if overlap
                     else " The 95% intervals do not overlap.")
    return sentence


def nutriscore_takeaway(dist: pd.DataFrame, category: str) -> str:
    """Share of A+B among graded products, only stated when both countries have >= 30 graded."""
    s = nutriscore_shares(dist, include_unknown=False)
    n = s.groupby("country")["n_total"].first().reindex(COUNTRIES).fillna(0).astype(int)
    low = [c for c in COUNTRIES if n[c] < MIN_COMPARABLE]
    if low:
        return (f"Not comparable: {' and '.join(f'{c} has {n[c]:,}' for c in low)} {label(category).lower()} "
                f"with a Nutri-Score (need at least {MIN_COMPARABLE} per country).")
    ab = s[s["grade"].isin(["a", "b"])].groupby("country")["pct"].sum()
    return (f"Among graded {label(category).lower()}, {ab['Lebanon']:.0f}% of Lebanese and "
            f"{ab['France']:.0f}% of French products get A or B.")


def counts_takeaway(stats: pd.DataFrame, metric: str, order: list[str]) -> str:
    lb = stats[stats["country"] == "Lebanon"].set_index("study_category")["n"].reindex(order).fillna(0)
    short = [f"{label(c).lower()} ({int(lb[c])})" for c in order if lb[c] < MIN_COMPARABLE]
    ok = len(order) - len(short)
    tail = f"; too few: {', '.join(short)}" if short else ""
    return (f"{ok} of {len(order)} categories have at least {MIN_COMPARABLE} Lebanese products "
            f"with a {metric} value{tail}.")


# =====================================================================================
# KPIs (SQL on base tables, so they work on any connection, including in-memory tests)
# =====================================================================================
def compute_kpis(con, tags: pd.DataFrame | None = None, date_key=None) -> dict:
    """Numbers for the KPI row, all from the warehouse, for one load date (None = latest_date_key).

    products:          products per country on the latest load date (fact table)
    lebanon_total / lebanon_other / lebanon_no_score and their pct_*: Lebanese products on the
                       latest load date, with study_category 'other' / with no Nutri-Score
    coverage:          category_coverage() of the Lebanese products (tags: gtin14, categories_tags)
    latest_run:        the latest run_log row (status, finished_at, failed_steps), or None
    quarantined_products / quarantined_usda / quality_run_at: rows in quarantine_products /
                       quarantine_usda from the latest quality run (these tables are replaced on
                       every run; we still keep only the latest checked_at to be safe)
    last_updated / last_updated_source: latest successful run_log.finished_at, else the latest
                       load_log.loaded_at (both UTC)
    """
    date_key = _date(con, date_key)
    rows = con.execute("""
        SELECT c.country, k.study_category, n.grade, count(*) AS n
        FROM fact_product_nutrition f
        JOIN dim_country c    ON c.country_key = f.country_key
        JOIN dim_category k   ON k.category_key = f.category_key
        JOIN dim_nutriscore n ON n.nutriscore_key = f.nutriscore_key
        WHERE f.date_key = ?
        GROUP BY ALL""", [date_key]).df()
    products = rows.groupby("country")["n"].sum().reindex(COUNTRIES).fillna(0).astype(int).to_dict()
    lb = rows[rows["country"] == "Lebanon"]
    lb_total = int(lb["n"].sum())
    lb_other = int(lb.loc[lb["study_category"] == "other", "n"].sum())
    lb_no_score = int(lb.loc[lb["grade"] == "unknown", "n"].sum())

    out = {"products": products, "lebanon_total": lb_total,
           "lebanon_other": lb_other, "pct_lebanon_other": _pct(lb_other, lb_total),
           "lebanon_no_score": lb_no_score, "pct_lebanon_no_score": _pct(lb_no_score, lb_total),
           "quarantined_products": None, "quarantined_usda": None, "quality_run_at": None,
           "last_updated": None, "last_updated_source": None, "latest_run": None}

    lebanese = con.execute("""
        SELECT f.gtin14, k.study_category
        FROM fact_product_nutrition f
        JOIN dim_country c  ON c.country_key = f.country_key
        JOIN dim_category k ON k.category_key = f.category_key
        WHERE f.date_key = ? AND c.country = 'Lebanon'""", [date_key]).df()
    out["coverage"] = category_coverage(lebanese, tags)

    for name in ("products", "usda"):
        table = f"quarantine_{name}"
        if _table_exists(con, table):
            cols = {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}
            if "checked_at" in cols:
                n, at = con.execute(f"""SELECT count(*), max(checked_at) FROM {table}
                    WHERE checked_at = (SELECT max(checked_at) FROM {table})""").fetchone()
                out["quality_run_at"] = out["quality_run_at"] or at
            else:
                n = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            out[f"quarantined_{name}"] = int(n)
    if out["quality_run_at"] is None and _table_exists(con, "quality_log"):
        out["quality_run_at"] = con.execute("SELECT max(run_at) FROM quality_log").fetchone()[0]

    if _table_exists(con, "run_log"):
        last = con.execute("""SELECT status, coalesce(finished_at, started_at), failed_steps FROM run_log
                              ORDER BY started_at DESC LIMIT 1""").fetchone()
        if last is not None:
            out["latest_run"] = {"status": last[0], "at": last[1], "failed_steps": last[2] or ""}
        at = con.execute("SELECT max(coalesce(finished_at, started_at)) FROM run_log "
                         "WHERE status = 'success'").fetchone()[0]
        if at is not None:
            out["last_updated"], out["last_updated_source"] = at, "run_log"
    if out["last_updated"] is None and _table_exists(con, "load_log"):
        at = con.execute("SELECT max(loaded_at) FROM load_log").fetchone()[0]
        if at is not None:
            out["last_updated"], out["last_updated_source"] = at, "load_log"
    return out


# =====================================================================================
# Older helpers (kept: same results as before, used by the tests and the not-compared note)
# =====================================================================================
def _comparison(db_path) -> pd.DataFrame:
    with connect(db_path) as con:
        return fetch_comparison(con)


def category_comparison(metric: str, db_path=WAREHOUSE_PATH) -> pd.DataFrame:
    """Average sugar or salt (g/100 g) per category and country, only for comparable categories.

    Columns: study_category, country, avg_100g, n (products with a value). 'other' is left out.
    """
    cols = METRICS[metric]
    df = _comparison(db_path)
    df = df[df["study_category"].isin(STUDY_CATEGORIES) & df[cols["ok"]].astype(bool)]
    out = df.rename(columns={cols["avg"]: "avg_100g", cols["n"]: "n"})[
        ["study_category", "country", "avg_100g", "n"]]
    return _order(out)


def not_compared_from(comparison: pd.DataFrame, metric: str, order=STUDY_CATEGORIES) -> pd.DataFrame:
    """The study categories left out of chart 1, with each country's number of values and the reason."""
    cols = METRICS[metric]
    df = comparison[comparison["study_category"].isin(STUDY_CATEGORIES)]
    wide = (df.pivot_table(index="study_category", columns="country", values=cols["n"], aggfunc="sum")
              .reindex(index=list(order), columns=COUNTRIES).fillna(0).astype(int))
    ok = df.groupby("study_category")[cols["ok"]].all().reindex(list(order)).fillna(False).astype(bool)
    wide = wide[~ok]

    def reason(row):
        low = [c for c in COUNTRIES if row[c] < MIN_COMPARABLE]
        return f"fewer than {MIN_COMPARABLE} products with a value in {' and '.join(low)}"

    out = wide.reset_index().rename(columns={"Lebanon": "n_lebanon", "France": "n_france"})
    out["reason"] = [reason(r) for _, r in wide.iterrows()]
    return out[["study_category", "n_lebanon", "n_france", "reason"]]


def not_compared(metric: str, db_path=WAREHOUSE_PATH) -> pd.DataFrame:
    return not_compared_from(_comparison(db_path), metric)


def nutriscore_distribution(category: str, db_path=WAREHOUSE_PATH) -> pd.DataFrame:
    """Nutri-Score grades in one category: country, grade, n_products, pct (adds up to 100 per country,
    'unknown' included)."""
    with connect(db_path) as con:
        df = fetch_nutriscore(con)
    df = df[df["study_category"] == category][["country", "grade", "n_products"]]
    return nutriscore_shares(df, include_unknown=True).drop(columns="n_total")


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
