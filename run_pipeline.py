"""One command to run the whole pipeline:  python run_pipeline.py"""
import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

from src import config

ROOT = Path(__file__).resolve().parent
WAREHOUSE_DB = Path("data") / "warehouse" / "nutrition.duckdb"   # relative to ROOT
log = logging.getLogger("pipeline")

EXPORT_GZ = "en.openfoodfacts.org.products.csv.gz"
EXPORT_PARQUET = "products_lebanon_france.parquet"

# Each step runs as its own process, so one failing source cannot crash the others.
EXTRACT_STEPS = [
    ("off_export", "src.extract.off_export"),   # bulk export (1.5 GB), Lebanon + France
    ("off_delta", "src.extract.off_delta"),     # incremental daily files with watermark
    ("off_api", "src.extract.off_api"),         # search API with retries
    ("usda", "src.extract.usda"),               # USDA FoodData Central API
]
# Cleaning runs only if no extractor failed. Reads data/raw + data/extracted, writes data/staging/*.parquet.
CLEAN_STEPS = [
    ("clean_off", "src.transform.clean_off"),   # -> data/staging/products_clean.parquet
    ("clean_usda", "src.transform.clean_usda"), # -> data/staging/usda_clean.parquet
]
# Data tests on staging: writes data/staging/*_passed.parquet and the quarantine tables. Exit 1 = STOP.
QUALITY_STEPS = [
    ("quality", "src.quality.run_quality"),
]
# Reads data/staging/*_passed.parquet.
LOAD_STEPS = [
    ("load_warehouse", "src.load.build_warehouse"),  # -> data/warehouse/nutrition.duckdb
]
# Data tests on the star schema (relationships, one current product version).
QUALITY_WAREHOUSE_STEPS = [
    ("quality_warehouse", "src.quality.run_quality"),
]
# Phases run in this order. A phase runs only if no step of an EARLIER phase failed
# (steps inside one phase do not depend on each other).
PHASES = [
    ("extract", EXTRACT_STEPS),
    ("clean", CLEAN_STEPS),
    ("quality", QUALITY_STEPS),
    ("load", LOAD_STEPS),
    ("quality_warehouse", QUALITY_WAREHOUSE_STEPS),
]
STEP_ARGS = {"quality_warehouse": ["--warehouse"]}
# Extract steps whose failure does NOT stop the pipeline: cleaning reuses the data already on disk.
# off_api adds ~429 of 377k rows, and the Open Food Facts API is often down (HTTP 503).
SOFT_STEPS = {"off_api"}
SOFT_FAILED = "WARN (failed, previous data kept)"
# --demo: a short live run (about 2 minutes). The extractors write small EXTRA files; the full
# run's files are never overwritten (API outputs get their own run date, "<today>-demo").
DEMO_CATEGORY = "snacks"
STEPS = [step for _, steps in PHASES for step in steps]


def export_plan(root):
    """Decide what to do with the bulk export. No side effects.

    Looks at the newest data/raw/off/<date>/ folder that has the export (.csv.gz or Parquet).
    Returns (plan, run_date, reason) where plan is "skip", "refilter" or "download".
    """
    off_dir = Path(root) / "data" / "raw" / "off"
    folders = sorted(d for d in off_dir.glob("*")
                     if d.is_dir() and ((d / EXPORT_GZ).exists() or (d / EXPORT_PARQUET).exists()))
    if not folders:
        return "download", None, "no export on disk"
    newest = folders[-1]

    manifest_cats = None
    manifest = newest / "manifest.json"
    if manifest.exists():
        try:
            manifest_cats = json.loads(manifest.read_text()).get("france_categories")
        except (json.JSONDecodeError, OSError):
            manifest_cats = None
    filtered_ok = manifest_cats == config.FRANCE_CATEGORIES

    if (newest / EXPORT_PARQUET).exists() and filtered_ok:
        return "skip", newest.name, f"{newest.name} is already extracted with the current France categories"
    if (newest / EXPORT_GZ).exists():
        why = "manifest missing or unreadable" if manifest_cats is None else "France categories changed"
        return "refilter", newest.name, f"{newest.name} has the .csv.gz but {why}: re-filtering without download"
    return "download", None, f"{newest.name} has no .csv.gz and its Parquet is out of date"


def run_step(name, module, extra_args=()):
    log.info("=== START %s %s===", name, " ".join(extra_args) + " " if extra_args else "")
    started = time.time()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen([sys.executable, "-m", module, *extra_args], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        if line.strip():
            log.info("[%s] %s", name, line.rstrip())
    code = proc.wait()
    secs = time.time() - started
    log.log(logging.INFO if code == 0 else logging.ERROR,
            "=== %s %s in %.0fs (exit code %d) ===", name, "OK" if code == 0 else "FAILED", secs, code)
    return code, secs


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run the nutrition data pipeline "
                                             "(extract, clean, quality, load, quality on the warehouse).")
    ap.add_argument("--with-export", action="store_true",
                    help="download the 1.5 GB bulk export again (it runs automatically on a fresh clone)")
    ap.add_argument("--skip", nargs="*", default=[], choices=[s[0] for s in STEPS],
                    help="steps to skip")
    ap.add_argument("--demo", action="store_true",
                    help="live demo (~2 min): reuse the export on disk, 1 day of delta files, "
                         f"1 page of the '{DEMO_CATEGORY}' category from each API; later steps run as normal")
    args = ap.parse_args(argv)
    if args.demo and args.with_export:
        ap.error("--demo cannot be combined with --with-export")
    return args


def export_parquet_exists(root) -> bool:
    return any((Path(root) / "data" / "raw" / "off").glob(f"*/{EXPORT_PARQUET}"))


def plan_steps(args, root, today=None):
    """Decide the extra command-line arguments and the skipped steps. No side effects.

    Returns (step_args, skip, error). error is a message when the run cannot start.
    """
    skip = set(args.skip)
    step_args = {name: list(a) for name, a in STEP_ARGS.items()}
    if args.demo:
        run_date = f"{today or date.today().isoformat()}-demo"
        api = ["--run-date", run_date, "--pages", "1", "--categories", DEMO_CATEGORY]
        step_args.update({"off_delta": ["--days", "1"], "off_api": api, "usda": list(api)})
        skip.add("off_export")
        if not export_parquet_exists(root):
            return step_args, skip, ("demo: no export parquet in data/raw/off/*/ "
                                     f"({EXPORT_PARQUET}). Run the full pipeline once first: python run_pipeline.py")
        return step_args, skip, None

    if "off_export" not in skip:
        if args.with_export:
            log.info("export plan: download (forced by --with-export)")
        else:
            plan, run_date, reason = export_plan(root)
            log.info("export plan: %s (%s)", plan, reason)
            if plan == "skip":
                skip.add("off_export")
            elif plan == "refilter":
                step_args["off_export"] = ["--run-date", run_date, "--no-download"]
    return step_args, skip, None


def main():
    started_at = datetime.now(timezone.utc)
    args = parse_args()

    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"pipeline_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")])
    if args.demo:
        log.info("==================== DEMO MODE ====================")
    log.info("pipeline started, log file: %s", log_file)

    results = []
    crashed = False
    try:
        run_steps(args, results)
    except Exception:            # an error in the runner itself: still write the run log below
        crashed = True
        log.exception("the pipeline runner crashed")

    log.info("---------------- SUMMARY%s ----------------", " (DEMO MODE)" if args.demo else "")
    for name, status, secs in results:
        log.info("%-18s %-34s %5.0fs", name, status, secs)
    failed = [n for n, s, _ in results if s == "FAILED"] + (["run_pipeline"] if crashed else [])

    record_run(started_at, results, failed, mode="demo" if args.demo else "full")   # never changes the exit code
    if failed:
        log.error("pipeline finished with failures: %s", ", ".join(failed))
        sys.exit(1)
    log.info("pipeline finished successfully")


def run_steps(args, results):
    """Run the phases in order. Appends (name, status, seconds) to results as it goes."""
    step_args, skip, error = plan_steps(args, ROOT)
    failed_phase = None          # first phase with a FAILED step
    if error:
        log.error(error)
        results.append(("off_export", "FAILED", 0))
        failed_phase = "extract"
    elif args.demo:
        log.info("demo: using existing export parquet")

    for phase, steps in PHASES:
        for name, module in steps:
            if any(n == name for n, _, _ in results):
                continue
            if failed_phase:
                results.append((name, f"SKIPPED ({failed_phase} failed)", 0))
            elif name in skip:
                results.append((name, "SKIPPED (demo)" if args.demo and name == "off_export" else "SKIPPED", 0))
            else:
              code, secs = run_step(name, module, step_args.get(name, ()))
              if code == 0:
                    status = "OK"
              elif name in SOFT_STEPS:
                    status = SOFT_FAILED
                    log.warning("%s failed, but it is a soft step: the pipeline continues "
                                "with the data already on disk", name)
              else:
                status = "FAILED"
              results.append((name, status, secs))
        if not failed_phase and any(n in dict(steps) and s == "FAILED" for n, s, _ in results):
            failed_phase = phase
            log.error("a %s step failed: the later steps will not run", phase)


def record_run(started_at, results, failed, mode="full"):
    """Write one row to run_log. A problem here is only a warning: it must not change the exit code."""
    try:
        from src.load.run_log import write_run_log
        row = write_run_log(ROOT / WAREHOUSE_DB, {
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc),
            "status": "failed" if failed else "success",
            "failed_steps": failed,
            # run_log has no mode column: the mode is noted in the steps JSON
            "steps": {"_mode": mode,
                      **{name: {"status": status, "seconds": round(secs, 1)} for name, status, secs in results}},
        })
        log.info("run_log: %s", {k: v for k, v in row.items() if k != "steps"})
    except Exception as e:
        log.warning("could not write the run_log row: %s: %s", type(e).__name__, e)


if __name__ == "__main__":
    main()
