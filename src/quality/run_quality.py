"""Quality step: run the data tests and split the staging data into passed / quarantined.

    python -m src.quality.run_quality              # before the load: checks the staging files
    python -m src.quality.run_quality --warehouse  # after the load: checks the star schema

Reads   data/staging/products_clean.parquet, data/staging/usda_clean.parquet,
        mapping/category_to_usda.csv
Writes  data/staging/products_passed.parquet, data/staging/usda_passed.parquet,
        data/staging/quarantine_products.parquet, data/staging/quarantine_usda.parquet,
        and in data/warehouse/nutrition.duckdb: quarantine_products, quarantine_usda,
        quality_log (one row per check per run).

If a STOP check fails, nothing is written except quality_log, and the step raises
QualityStop (exit code 1), so run_pipeline.py stops too.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

from src.quality import checks as qc

STAGING_DIR = Path("data/staging")
WAREHOUSE_PATH = Path("data/warehouse/nutrition.duckdb")
MAPPING_PATH = Path("mapping/category_to_usda.csv")

# Columns kept in the DuckDB quarantine tables (the parquet files keep every column).
QUARANTINE_COLUMNS = [
    "gtin14", "code", "fdc_id", "country", "source", "product_name", "description",
    "brands", "brand_owner", "study_category", *qc.NUTRIENT_COLUMNS,
    "quality_issues", "quarantine_reason", "severity", "checked_at",
]


class QualityStop(RuntimeError):
    """A STOP data test failed: the pipeline must not continue."""


def load_mapping_categories(path=MAPPING_PATH):
    if not Path(path).exists():
        print(f"  note: {path} not found, using the 6 study categories")
        return set(qc.STUDY_CATEGORIES)
    mapping = pd.read_csv(path)
    if "study_category" not in mapping.columns:
        print(f"  note: no 'study_category' column in {path}, using the 6 study categories")
        return set(qc.STUDY_CATEGORIES)
    return set(mapping["study_category"].dropna().astype(str).str.strip())


def print_results(title, results):
    print(f"\n== {title} ==")
    for r in results:
        label = "PASS" if r.passed else r.severity.upper()
        line = f"  {label:<11} {r.name:<30} failed: {r.n_failed:<8}"
        print(line + (f" {r.detail}" if r.detail else ""))


def log_rows(run_at, dataset, results):
    return [
        {"run_at": run_at, "dataset": dataset, "check_name": r.name, "severity": r.severity,
         "description": r.description, "n_failed": r.n_failed, "passed": r.passed,
         "detail": r.detail}
        for r in results
    ]


def write_log(con, rows):
    con.execute(
        "CREATE TABLE IF NOT EXISTS quality_log (run_at TIMESTAMP, dataset VARCHAR, "
        "check_name VARCHAR, severity VARCHAR, description VARCHAR, n_failed BIGINT, "
        "passed BOOLEAN, detail VARCHAR)"
    )
    con.register("log_df", pd.DataFrame(rows))
    con.execute(
        "INSERT INTO quality_log SELECT run_at, dataset, check_name, severity, description, "
        "n_failed, passed, detail FROM log_df"
    )
    con.unregister("log_df")


def write_quarantine_table(con, table, quarantined):
    cols = [c for c in QUARANTINE_COLUMNS if c in quarantined.columns]
    sub = quarantined[cols].astype({c: "string" for c in ("gtin14", "code", "fdc_id") if c in cols})
    con.register("q_df", sub)
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM q_df")
    con.unregister("q_df")


def run_staging(staging_dir=STAGING_DIR, warehouse_path=WAREHOUSE_PATH, mapping_path=MAPPING_PATH):
    staging_dir, warehouse_path = Path(staging_dir), Path(warehouse_path)
    run_at = datetime.now().replace(microsecond=0)
    categories = load_mapping_categories(mapping_path)

    products = pd.read_parquet(staging_dir / "products_clean.parquet")
    usda = pd.read_parquet(staging_dir / "usda_clean.parquet")
    reports = [qc.check_products(products, categories), qc.check_usda(usda, categories)]

    for rep in reports:
        print_results(f"{rep.name}: {rep.n_in} rows", rep.results)

    stops = [f"{rep.name}.{r.name} ({r.detail or r.n_failed})" for rep in reports for r in rep.stops]

    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(warehouse_path)) as con:
        write_log(con, [row for rep in reports for row in log_rows(run_at, rep.name, rep.results)])
        if not stops:
            for rep in reports:
                rep.quarantined["checked_at"] = run_at
                write_quarantine_table(con, f"quarantine_{rep.name}", rep.quarantined)

    if stops:
        raise QualityStop("STOP tests failed: " + "; ".join(stops))

    for rep in reports:
        rep.passed.to_parquet(staging_dir / f"{rep.name}_passed.parquet", index=False)
        rep.quarantined.to_parquet(staging_dir / f"quarantine_{rep.name}.parquet", index=False)

    print("\nResult:")
    for rep in reports:
        print(f"  {rep.name}: {rep.n_in} in -> {len(rep.passed)} passed, "
              f"{len(rep.quarantined)} quarantined")
    return reports


def run_warehouse(warehouse_path=WAREHOUSE_PATH):
    run_at = datetime.now().replace(microsecond=0)
    with duckdb.connect(str(warehouse_path)) as con:
        results = qc.warehouse_relationships(con)
        print_results("warehouse", results)
        write_log(con, log_rows(run_at, "warehouse", results))
    failed = [r.name for r in results if not r.passed]
    if failed:
        raise QualityStop("STOP tests failed in the warehouse: " + ", ".join(failed))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the data tests (quality step).")
    parser.add_argument("--warehouse", action="store_true",
                        help="check the star schema after loading, instead of the staging files")
    args = parser.parse_args(argv)
    try:
        run_warehouse() if args.warehouse else run_staging()
    except QualityStop as e:
        print(f"\nPIPELINE STOPPED: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
