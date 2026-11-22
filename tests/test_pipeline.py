import json

from run_pipeline import EXPORT_GZ, EXPORT_PARQUET, export_plan
from src import config


def _export_folder(root, date):
    folder = root / "data" / "raw" / "off" / date
    folder.mkdir(parents=True)
    return folder


def test_export_plan_skip_when_parquet_and_categories_match(tmp_path):
    folder = _export_folder(tmp_path, "2026-11-20")
    (folder / EXPORT_GZ).write_bytes(b"x")
    (folder / EXPORT_PARQUET).write_bytes(b"x")
    (folder / "manifest.json").write_text(json.dumps({"france_categories": config.FRANCE_CATEGORIES}))
    plan, run_date, _ = export_plan(tmp_path)
    assert (plan, run_date) == ("skip", "2026-11-20")


def test_export_plan_refilter_when_manifest_has_no_categories(tmp_path):
    _export_folder(tmp_path, "2026-11-01")             # older folder is ignored
    folder = _export_folder(tmp_path, "2026-11-20")
    (folder / EXPORT_GZ).write_bytes(b"x")
    (folder / EXPORT_PARQUET).write_bytes(b"x")
    (folder / "manifest.json").write_text(json.dumps({"rows_kept": 10}))
    plan, run_date, _ = export_plan(tmp_path)
    assert (plan, run_date) == ("refilter", "2026-11-20")


def test_export_plan_download_when_nothing_on_disk(tmp_path):
    plan, run_date, _ = export_plan(tmp_path)
    assert (plan, run_date) == ("download", None)
