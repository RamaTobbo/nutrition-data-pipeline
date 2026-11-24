"""Run log: one row per pipeline run in data/warehouse/nutrition.duckdb (table run_log).

    write_run_log(db_path, record)

record needs: started_at, finished_at (UTC datetimes), status ('success' / 'failed'),
failed_steps (list of names), steps ({name: {"status": ..., "seconds": ...}}).
steps may also hold "_mode": "demo" or "full" (run_pipeline.py notes the mode there).
Optional: trigger (default: env GITHUB_EVENT_NAME, else 'manual') and any of the row counts.

Row counts that are not in record are read from the tables the other steps write, but only
when the step that writes them was OK in this run; otherwise they are NULL (an old number
from a previous run would be misleading):
    quality OK         -> rows_staged_products   (quality_log, check row_counts_add_up)
                          rows_quarantined_*      (count of quarantine_products / quarantine_usda)
    load_warehouse OK  -> rows_loaded_products, rows_loaded_usda   (latest load_log row)

This module only creates and appends to run_log; it never touches other tables.
"""
from __future__ import annotations

import json
import os
import re
from datetime import timezone
from pathlib import Path

import duckdb

COUNT_COLUMNS = ["rows_staged_products", "rows_loaded_products", "rows_quarantined_products",
                 "rows_loaded_usda", "rows_quarantined_usda"]
TRIGGERS = {"schedule", "workflow_dispatch"}

DDL = """
CREATE SEQUENCE IF NOT EXISTS seq_run_id START 1;
CREATE TABLE IF NOT EXISTS run_log (
    run_id BIGINT PRIMARY KEY DEFAULT nextval('seq_run_id'),
    started_at TIMESTAMP NOT NULL,      -- UTC
    finished_at TIMESTAMP,              -- UTC
    trigger VARCHAR NOT NULL,           -- schedule, workflow_dispatch or manual
    status VARCHAR NOT NULL,            -- success or failed
    failed_steps VARCHAR NOT NULL,      -- comma separated, empty if none
    steps VARCHAR,                      -- JSON: step -> {status, seconds}
    rows_staged_products BIGINT, rows_loaded_products BIGINT, rows_quarantined_products BIGINT,
    rows_loaded_usda BIGINT, rows_quarantined_usda BIGINT);
"""


def _run(con, sql, params=None) -> list:
    return con.execute(sql, params or []).fetchall()      # DuckDB 2: always finish the result


def _table_exists(con, name) -> bool:
    return bool(_run(con, "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name])[0][0])


def current_trigger() -> str:
    event = os.getenv("GITHUB_EVENT_NAME", "")
    return event if event in TRIGGERS else "manual"


def collect_counts(con, steps: dict) -> dict:
    """Row counts of this run, read from the warehouse. NULL (None) when not available."""
    ok = {name for name, s in steps.items() if isinstance(s, dict) and s.get("status") == "OK"}
    counts = dict.fromkeys(COUNT_COLUMNS)

    if "quality" in ok:
        if _table_exists(con, "quality_log"):
            row = _run(con, """SELECT detail FROM quality_log
                               WHERE dataset = 'products' AND check_name = 'row_counts_add_up'
                               ORDER BY run_at DESC LIMIT 1""")
            match = re.match(r"\s*(\d+) in\b", row[0][0] or "") if row else None
            counts["rows_staged_products"] = int(match.group(1)) if match else None
        for name in ("products", "usda"):
            if _table_exists(con, f"quarantine_{name}"):
                counts[f"rows_quarantined_{name}"] = _run(con, f"SELECT count(*) FROM quarantine_{name}")[0][0]

    if "load_warehouse" in ok and _table_exists(con, "load_log"):
        row = _run(con, """SELECT products_rows_loaded, usda_rows_loaded FROM load_log
                           ORDER BY loaded_at DESC, load_id DESC LIMIT 1""")
        if row:
            counts["rows_loaded_products"], counts["rows_loaded_usda"] = row[0]
    return counts


def _utc_naive(ts):
    """Store timestamps as naive UTC. A naive input is taken to be UTC already."""
    if ts is None or ts.tzinfo is None:
        return ts
    return ts.astimezone(timezone.utc).replace(tzinfo=None)


def write_run_log(db_path, record: dict) -> dict:
    """Append one row to run_log (creates the folder, the file and the table if needed). Returns the row."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    steps = record.get("steps") or {}
    failed = record.get("failed_steps") or []
    with duckdb.connect(str(db_path)) as con:
        _run(con, DDL)
        counts = collect_counts(con, steps)
        counts.update({k: record[k] for k in COUNT_COLUMNS if record.get(k) is not None})
        row = {
            "started_at": _utc_naive(record["started_at"]),
            "finished_at": _utc_naive(record.get("finished_at")),
            "trigger": record.get("trigger") or current_trigger(),
            "status": record["status"],
            "failed_steps": ",".join(failed) if isinstance(failed, (list, tuple)) else str(failed),
            "steps": json.dumps(steps),
            **counts,
        }
        run_id = _run(con, f"INSERT INTO run_log ({', '.join(row)}) VALUES ({', '.join('?' * len(row))}) "
                           "RETURNING run_id", list(row.values()))[0][0]
    return {"run_id": run_id, **row}
