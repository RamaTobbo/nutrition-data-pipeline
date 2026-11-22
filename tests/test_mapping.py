import pandas as pd
import pytest

from src import config
from src.transform.clean_off import STUDY_CATEGORIES

MAPPING_FILE = config.ROOT / "mapping" / "category_to_usda.csv"
STAGING = config.ROOT / "data" / "staging"
MIN_PER_SIDE = 1


@pytest.fixture(scope="module")
def mapping():
    return pd.read_csv(MAPPING_FILE, dtype=str).fillna("")


def test_mapping_has_the_expected_columns(mapping):
    assert list(mapping.columns) == ["study_category", "off_category_tag", "usda_category", "note"]


def test_every_study_category_is_mapped(mapping):
    assert set(mapping["study_category"]) == set(STUDY_CATEGORIES)


def test_off_tag_matches_the_study_category(mapping):
    assert (mapping["off_category_tag"] == "en:" + mapping["study_category"]).all()


def test_each_usda_category_maps_to_only_one_study_category(mapping):
    assert not mapping["usda_category"].duplicated().any()
    assert (mapping["usda_category"].str.strip() != "").all()


@pytest.mark.skipif(not (STAGING / "products_clean.parquet").exists()
                    or not (STAGING / "usda_clean.parquet").exists(),
                    reason="no cleaned data on this computer")
def test_every_mapped_category_exists_on_both_sides(mapping):
    off = pd.read_parquet(STAGING / "products_clean.parquet", columns=["study_category", "country"])
    usda = pd.read_parquet(STAGING / "usda_clean.parquet", columns=["study_category", "usda_category"])

    problems = []
    for cat in STUDY_CATEGORIES:
        for country in ["lebanon", "france"]:
            n = ((off["study_category"] == cat) & (off["country"] == country)).sum()
            if n < MIN_PER_SIDE:
                problems.append(f"{cat}: no Open Food Facts products for {country}")
        if (usda["study_category"] == cat).sum() < MIN_PER_SIDE:
            problems.append(f"{cat}: no USDA foods")

    # Every USDA category written in the table must really exist in the USDA data (catches typos).
    missing = set(mapping["usda_category"]) - set(usda["usda_category"].dropna())
    problems += [f"USDA category not found in the data: {m!r}" for m in sorted(missing)]

    assert not problems, "\n".join(problems)
