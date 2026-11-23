"""Print the latest run_log row as a small markdown table (for the GitHub Actions run summary).

    python scripts/print_run_log.py [path/to/nutrition.duckdb]

Always exits with code 0: a missing database or table only prints a note.
"""
import sys
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "warehouse" / "nutrition.duckdb"


def main(db_path=DEFAULT_DB) -> int:
    print("### Pipeline run log\n")
    db_path = Path(db_path)
    if not db_path.exists():
        print(f"_No warehouse found ({db_path.name}): no run_log row to show._")
        return 0
    try:
        import duckdb
        with duckdb.connect(str(db_path), read_only=True) as con:
            cur = con.execute("SELECT * FROM run_log ORDER BY started_at DESC LIMIT 1")
            columns = [d[0] for d in cur.description]
            rows = cur.fetchall()
    except Exception as e:      # e.g. the table does not exist yet
        print(f"_Could not read run_log: {type(e).__name__}: {e}_")
        return 0
    if not rows:
        print("_run_log is empty._")
        return 0
    print("| column | value |\n|---|---|")
    for name, value in zip(columns, rows[0]):
        text = "" if value is None else str(value).replace("|", "\\|").replace("\n", " ")
        print(f"| {name} | {text} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
