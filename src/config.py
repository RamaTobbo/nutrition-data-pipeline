from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

EXPORT_URL = "https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz"

# Only the columns we need (the export has 211). Missing ones are ignored.
WANTED_COLUMNS = [
    "code", "created_t", "last_modified_t", "product_name", "quantity", "brands",
    "categories_en", "categories_tags", "countries_en", "countries_tags",
    "nutriscore_grade", "nova_group",
    "energy-kcal_100g", "fat_100g", "saturated-fat_100g", "carbohydrates_100g",
    "sugars_100g", "fiber_100g", "proteins_100g", "salt_100g", "sodium_100g",
]

# Matches "en:lebanon" or "en:france" inside the comma-separated tag list.
COUNTRY_PATTERN = r"(?:^|,)en:(?:lebanon|france)(?:,|$)"
LEBANON_PATTERN = r"(?:^|,)en:lebanon(?:,|$)"

# French products are kept only in these 6 compared categories (Lebanese products are all kept).
FRANCE_CATEGORIES = [
    "en:snacks", "en:dairies", "en:cereals-and-potatoes",
    "en:beverages", "en:condiments", "en:spreads",
]
