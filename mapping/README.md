# Category mapping: Open Food Facts ↔ USDA

`category_to_usda.csv` links our 6 study categories to USDA FoodData Central.
USDA is used only as a **reference** (a check that our averages are plausible), not as a third country.

| Column | Meaning |
|---|---|
| `study_category` | one of our 6 categories (same list and order as `src/transform/clean_off.py`) |
| `off_category_tag` | the Open Food Facts tag for that category (`en:` + category) |
| `usda_category` | a USDA branded food category that belongs to it; one row per USDA category |
| `note` | why it is included, when not obvious |

## Why USDA categories and not the search words

`src/extract/usda.py` finds foods with keyword searches (for example "cheese", "milk").
Those searches return many foods from other groups: "cheese" finds cheese-flavoured popcorn
and crackers, "milk" finds milk chocolate. So a food's study category comes from **USDA's own
food category** (`usda_category`), using this table. The search word is kept as `search_category`
for transparency only.

USDA categories that are not in the table (for example *Canned Fruit*, *Pizza*, *Frozen Dinners & Entrees*,
*Prepared Pasta & Pizza Sauces*, *Baking Additives & Extracts*) get `study_category = "other"` and are not compared.

On our data (3,399 USDA foods), the share of each keyword search that really belongs to its category was:
condiments 92%, snacks 82%, cereals-and-potatoes 68%, beverages 64%, spreads 59%, dairies 19%
("cheese" and "milk" mostly found snacks, chocolate, candy and pizza).

## Choices

- **Snacks** includes sweet and salty snacks, crackers, cookies, cakes, chocolate and candy, because
  Open Food Facts files all of them under `en:snacks` (sweet ones under `en:sweet-snacks`).
  Lebanese snacks in our data include chocolate products, so USDA snacks must include them too.
- **Ice cream** is left out: in Open Food Facts it is a frozen dessert, not one of our 6 categories.
- **Cheese sauce** stays in condiments (USDA groups it with ketchup and mustard).
- **Butter & Spread** is left out of spreads: in Open Food Facts, butter belongs to fats/dairies.
- **Pickles, olives and peppers** are left out of condiments: they were not part of the searches.

## Tests

`tests/test_mapping.py` checks that all 6 categories are mapped, that each USDA category maps to
only one study category, and (when the cleaned data is present) that every category has products
in Lebanon, in France and in USDA, and that every USDA category in the table exists in the data.
