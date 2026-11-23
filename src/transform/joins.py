"""Joins with row-count checks, used by the clean steps.

Every join logs the number of rows BEFORE and AFTER, and how many rows found a match.
A join must never multiply rows: if the right-hand table has a duplicated key, or if a
left join returns a different number of rows than it received, the pipeline stops.
The log entries are written into the clean reports (data/staging/*_report.json).
"""
from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger("joins")


def checked_join(left: pd.DataFrame, right: pd.DataFrame, on: str, name: str,
                 how: str = "left") -> tuple[pd.DataFrame, dict]:
    """Join `left` with a lookup table `right` on `on`; return (result, log entry).

    how="left":  every left row is kept (unmatched rows get missing values);
                 rows after must equal rows before.
    how="inner": unmatched left rows are dropped on purpose; rows after <= rows before.
    """
    dup = int(right[on].duplicated().sum())
    if dup:
        raise SystemExit(f"STOP: join '{name}': {dup} duplicated '{on}' value(s) in the lookup "
                         f"table, the join would multiply rows.")

    before = len(left)
    out = left.merge(right, on=on, how=how, indicator="_join")
    after = len(out)
    matched = int((out["_join"] == "both").sum())
    out = out.drop(columns="_join")

    entry = {"join": name, "how": how, "on": on, "rows_before": int(before),
             "rows_after": int(after), "matched": matched, "unmatched": int(before - matched)}
    log.info("join %s (%s on %s): %d rows before, %d after, %d matched, %d unmatched",
             name, how, on, before, after, matched, before - matched)

    if (how == "left" and after != before) or after > before:
        raise SystemExit(f"STOP: join '{name}' changed the row count from {before} to {after}.")
    return out, entry
