"""Tests for src/load/run_log.py with a temporary DuckDB file."""
import json
from datetime import date, datetime, timedelta, timezone

import duckdb
import pandas as pd

from src.load.build_warehouse import build_warehouse
from src.load.run_log import write_run_log
from tests.test_warehouse import BASIC, usda

START = datetime(2026, 11, 23, 7, 30, tzinfo=timezone.utc)
ALL_OK = {name: {"status": "OK", "seconds": 1.0} for name in
          ["off_export", "off_delta", "off_api", "usda", "clean_off", "clean_usda",
           "quality", "load_warehouse", "quality_warehouse"]}


def record(status="success", failed=(), steps=None, start=START):
    return {"started_at": start, "finished_at": start + timedelta(minutes=12), "status": status,
            "failed_steps": list(failed), "steps": steps if steps is not None else ALL_OK}


def rows(db, sql="SELECT * FROM run_log ORDER BY run_id"):
    with duckdb.connect(str(db), read_only=True) as con:
        return con.execute(sql).df()


def test_two_runs_give_two_rows(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    db = tmp_path / "w.duckdb"
    write_run_log(db, record())
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    write_run_log(db, record(start=START + timedelta(days=1)))
    df = rows(db)
    assert list(df["run_id"]) == [1, 2]
    assert list(df["trigger"]) == ["manual", "schedule"]
    assert list(df["status"]) == ["success", "success"]
    assert df.loc[0, "started_at"] == pd.Timestamp("2026-11-23 07:30")      # stored as UTC
    assert df.loc[0, "failed_steps"] == ""


def test_failed_run_is_stored_with_the_failed_step(tmp_path):
    db = tmp_path / "w.duckdb"
    steps = {**ALL_OK, "quality": {"status": "FAILED", "seconds": 3.0},
             "load_warehouse": {"status": "SKIPPED (quality failed)", "seconds": 0},
             "quality_warehouse": {"status": "SKIPPED (quality failed)", "seconds": 0}}
    row = write_run_log(db, record(status="failed", failed=["quality"], steps=steps))
    df = rows(db)
    assert (df.loc[0, "status"], df.loc[0, "failed_steps"]) == ("failed", "quality")
    assert json.loads(df.loc[0, "steps"])["load_warehouse"]["status"] == "SKIPPED (quality failed)"
    # quality and load did not succeed in this run: their numbers are unknown, not 0
    assert row["rows_loaded_products"] is None and row["rows_quarantined_products"] is None


def test_table_is_created_when_the_database_does_not_exist(tmp_path):
    db = tmp_path / "new" / "folder" / "w.duckdb"
    assert not db.exists()
    write_run_log(db, record())
    assert db.exists() and len(rows(db)) == 1


def test_run_log_survives_a_reload_and_reads_the_counts(tmp_path):
    db = tmp_path / "w.duckdb"
    build_warehouse(db, pd.DataFrame(BASIC), usda(n=3, n_issue=1), date(2026, 11, 23))
    with duckdb.connect(str(db)) as con:      # what the quality step writes
        con.execute("CREATE TABLE quarantine_products AS SELECT '1' AS gtin14 UNION ALL SELECT '2'")
        con.execute("CREATE TABLE quarantine_usda AS SELECT '9' AS gtin14")
        con.execute("CREATE TABLE quality_log (run_at TIMESTAMP, dataset VARCHAR, check_name VARCHAR, "
                    "detail VARCHAR)")
        con.execute("INSERT INTO quality_log VALUES (now()::TIMESTAMP, 'products', 'row_counts_add_up', "
                    "'6 in, 4 passed, 2 quarantined')")
    row = write_run_log(db, record())
    assert (row["rows_staged_products"], row["rows_loaded_products"], row["rows_quarantined_products"],
            row["rows_loaded_usda"], row["rows_quarantined_usda"]) == (6, 4, 2, 2, 1)

    build_warehouse(db, pd.DataFrame(BASIC), usda(), date(2026, 11, 23))
    assert len(rows(db)) == 1 and rows(db).loc[0, "run_id"] == row["run_id"]
