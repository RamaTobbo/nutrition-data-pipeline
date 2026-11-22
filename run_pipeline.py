"""One command to run the whole pipeline:  python run_pipeline.py"""
import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from src import config

ROOT = Path(__file__).resolve().parent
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
# Loading runs only if no earlier step (extract or clean) failed.
LOAD_STEPS = [
    ("load_warehouse", "src.load.build_warehouse"),  # -> data/warehouse/nutrition.duckdb
]
STEPS = EXTRACT_STEPS + CLEAN_STEPS + LOAD_STEPS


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


def main():
    ap = argparse.ArgumentParser(description="Run the nutrition data pipeline (extract, clean, then load).")
    ap.add_argument("--with-export", action="store_true",
                    help="download the 1.5 GB bulk export again (it runs automatically on a fresh clone)")
    ap.add_argument("--skip", nargs="*", default=[], choices=[s[0] for s in STEPS],
                    help="steps to skip")
    args = ap.parse_args()

    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"pipeline_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")])
    log.info("pipeline started, log file: %s", log_file)

    skip = set(args.skip)
    step_args = {}
    if "off_export" not in skip:
        if args.with_export:
            log.info("export plan: download (forced by --with-export)")
        else:
            plan, run_date, reason = export_plan(ROOT)
            log.info("export plan: %s (%s)", plan, reason)
            if plan == "skip":
                skip.add("off_export")
            elif plan == "refilter":
                step_args["off_export"] = ["--run-date", run_date, "--no-download"]

    results = []
    for name, module in EXTRACT_STEPS:
        if name in skip:
            results.append((name, "SKIPPED", 0))
            continue
        code, secs = run_step(name, module, step_args.get(name, ()))
        results.append((name, "OK" if code == 0 else "FAILED", secs))

    extract_failed = any(s == "FAILED" for _, s, _ in results)
    if extract_failed:
        log.error("an extractor failed: the cleaning steps will not run")
    for name, module in CLEAN_STEPS:
        if extract_failed:
            results.append((name, "SKIPPED (extract failed)", 0))
            continue
        if name in skip:
            results.append((name, "SKIPPED", 0))
            continue
        code, secs = run_step(name, module, step_args.get(name, ()))
        results.append((name, "OK" if code == 0 else "FAILED", secs))

    earlier_failed = any(s == "FAILED" for _, s, _ in results)
    if earlier_failed and not extract_failed:
        log.error("a clean step failed: the warehouse will not be loaded")
    for name, module in LOAD_STEPS:
        if earlier_failed:
            reason = "extract" if extract_failed else "clean"
            results.append((name, f"SKIPPED ({reason} failed)", 0))
            continue
        if name in skip:
            results.append((name, "SKIPPED", 0))
            continue
        code, secs = run_step(name, module, step_args.get(name, ()))
        results.append((name, "OK" if code == 0 else "FAILED", secs))

    log.info("---------------- SUMMARY ----------------")
    for name, status, secs in results:
        log.info("%-15s %-25s %5.0fs", name, status, secs)
    failed = [n for n, s, _ in results if s == "FAILED"]
    if failed:
        log.error("pipeline finished with failures: %s", ", ".join(failed))
        sys.exit(1)
    log.info("pipeline finished successfully")


if __name__ == "__main__":
    main()
