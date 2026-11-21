"""One command to run the whole pipeline:  python run_pipeline.py"""
import argparse
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("pipeline")

# Each step runs as its own process, so one failing source cannot crash the others.
STEPS = [
    ("off_export", "src.extract.off_export"),   # bulk export (1.5 GB), Lebanon + France
    ("off_delta", "src.extract.off_delta"),     # incremental daily files with watermark
    ("off_api", "src.extract.off_api"),         # search API with retries
    ("usda", "src.extract.usda"),               # USDA FoodData Central API
]


def export_exists():
    return any((ROOT / "data" / "raw" / "off").glob("*/products_lebanon_france.parquet"))


def run_step(name, module):
    log.info("=== START %s ===", name)
    started = time.time()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen([sys.executable, "-m", module], cwd=ROOT, env=env,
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
    ap = argparse.ArgumentParser(description="Run the nutrition data pipeline.")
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
    if not args.with_export and export_exists():
        skip.add("off_export")
        log.info("bulk export already on disk, skipping it (use --with-export to refresh)")

    results = []
    for name, module in STEPS:
        if name in skip:
            results.append((name, "SKIPPED", 0))
            continue
        code, secs = run_step(name, module)
        results.append((name, "OK" if code == 0 else "FAILED", secs))

    log.info("---------------- SUMMARY ----------------")
    for name, status, secs in results:
        log.info("%-12s %-8s %5.0fs", name, status, secs)
    failed = [n for n, s, _ in results if s == "FAILED"]
    if failed:
        log.error("pipeline finished with failures: %s", ", ".join(failed))
        sys.exit(1)
    log.info("pipeline finished successfully")


if __name__ == "__main__":
    main()
    