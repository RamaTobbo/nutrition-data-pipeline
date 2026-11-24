import json

import pytest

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


# ---------- --demo ----------
from run_pipeline import parse_args, plan_steps  # noqa: E402


def test_demo_flag_is_parsed_and_cannot_be_combined_with_with_export():
    assert parse_args(["--demo"]).demo is True
    assert parse_args([]).demo is False
    with pytest.raises(SystemExit):
        parse_args(["--demo", "--with-export"])


def test_demo_step_command_lines(tmp_path):
    folder = _export_folder(tmp_path, "2026-11-20")
    (folder / EXPORT_PARQUET).write_bytes(b"x")
    step_args, skip, error = plan_steps(parse_args(["--demo"]), tmp_path, today="2026-11-24")
    assert error is None
    assert "off_export" in skip
    assert step_args["off_delta"] == ["--days", "1"]
    demo_api = ["--run-date", "2026-11-24-demo", "--pages", "1", "--categories", "snacks"]
    assert step_args["off_api"] == demo_api and step_args["usda"] == demo_api
    assert step_args["quality_warehouse"] == ["--warehouse"]
    for normal in ("clean_off", "clean_usda", "quality", "load_warehouse"):   # run exactly as normal
        assert normal not in step_args and normal not in skip


def test_demo_without_export_parquet_fails_with_a_clear_message(tmp_path):
    _, _, error = plan_steps(parse_args(["--demo"]), tmp_path, today="2026-11-24")
    assert error and "no export parquet" in error and "python run_pipeline.py" in error


def test_normal_run_has_no_demo_arguments(tmp_path):
    step_args, skip, _ = plan_steps(parse_args([]), tmp_path)
    assert "off_api" not in step_args and "usda" not in step_args and "off_delta" not in step_args
    assert "off_export" not in skip                       # nothing on disk -> download
