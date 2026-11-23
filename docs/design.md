# Transformation and data quality

This section documents the Transform and Quality steps: the staging tables, the joins,
the business rules and the data tests. Code: `src/transform/` and `src/quality/`.

## 1. Staging: one table per source

Each source is cleaned on its own first, then the Open Food Facts sources are merged.

| Source | Staging table | Then |
|---|---|---|
| Open Food Facts bulk export | `data/staging/stg_off_export.parquet` | merged into `products_clean.parquet` |
| Open Food Facts daily delta files | `data/staging/stg_off_delta.parquet` | merged into `products_clean.parquet` |
| Open Food Facts search API | `data/staging/stg_off_api.parquet` | merged into `products_clean.parquet` |
| USDA FoodData Central | `data/staging/stg_usda.parquet` | `usda_clean.parquet` |

Every staging table applies the same standardization:

- **Placeholders to missing:** `""`, `"."`, `"n"`, `"-"`, `"unknown"`, `"not-applicable"`,
  `"none"`, `"null"`, `"nan"`, `"n/a"` become real missing values.
- **Barcodes stay text.** `gtin14` is the barcode left-padded to 14 digits (GS1 form), so
  `54074200` and `0054074200` are recognized as the same product.
- **Types:** nutrients become numbers, timestamps become dates, Nutri-Score is `a`–`e`,
  NOVA is 1–4; anything else becomes missing.
- **Duplicates inside a source** (the same product in several daily delta files): the latest
  version is kept.
- **Missing values stay missing.** Nothing is filled in, and averages use only products that
  have a value.

The three Open Food Facts staging tables have the same columns, so they are stacked and
deduplicated across sources (BR2) before the category join.

## 2. Joins, with row counts

Every join goes through `src/transform/joins.py::checked_join`, which logs the rows before and
after and how many matched, and **stops the pipeline** if the lookup table has a duplicated
key or if the join changes the row count. The counts are written to
`data/staging/clean_report.json` and `data/staging/usda_clean_report.json` (key `joins`).

| # | Join | Type | Key | Rule |
|---|---|---|---|---|
| J1 | product category tags × study-category table | inner | `off_category_tag` | tags that are not study categories drop out, on purpose |
| J2 | products × chosen study category | left | product | rows before = rows after; unmatched products get `other` |
| J3 | USDA foods × mapping table `mapping/category_to_usda.csv` | left | `usda_category` | rows before = rows after; unmatched foods get `other` |

## 3. Business rules

| | Rule | Where |
|---|---|---|
| **BR1** | **Country.** A product tagged Lebanon counts as Lebanon; otherwise France. A product tagged with both counts as Lebanon only (`SPLIT_BOTH_COUNTRIES = False`). | `clean_off.split_countries` |
| **BR2** | **Latest version.** One row per barcode and country: the highest `last_modified_t`; on a tie, delta beats API beats export. | `clean_off.keep_latest` |
| **BR3** | **One study category per product**, chosen in this priority order: snacks, dairies, cereals-and-potatoes, beverages, condiments, spreads. No study category means `other`, which is kept but never compared. | `clean_off.assign_category` (J1, J2) |
| **BR4** | **USDA category** comes from USDA's own food category through the documented mapping table, not from the search word (the search "cheese" also finds cheese popcorn). | `clean_usda` (J3) |
| **BR5** | **Salt from sodium (USDA):** salt (g/100 g) = sodium (mg/100 g) ÷ 1000 × 2.5. | `clean_usda.stage` |
| **BR6** | **Comparable category:** a category is compared only if each country has at least 30 products with a value; the counts are shown in the dashboard. | `src/quality` (warn), `v_category_comparison` |
| **BR7** | **Impossible values** (nutrient < 0 or > 100 g, sugars > carbohydrates, saturated fat > fat, energy > 900 kcal, invalid barcode) are flagged in cleaning and quarantined by the quality step, never silently deleted. | `flag_issues`, `src/quality` |
| **BR8** | **USDA barcodes are not required.** USDA is a nutrition reference and is never joined by barcode, so a USDA food whose only issue is an invalid barcode is kept. | `src/quality/checks.py` |

## 4. Data tests (quality step)

`python -m src.quality.run_quality` runs between cleaning and loading;
`python -m src.quality.run_quality --warehouse` runs after loading. Results are stored in the
`quality_log` table, and quarantined rows in `quarantine_products` and `quarantine_usda`, each
with its reason.

| Test | Table | Severity |
|---|---|---|
| Barcode unique per country / `fdc_id` unique | products / USDA | stop |
| Barcode has 8 to 14 digits | products | quarantine |
| Rows flagged by cleaning (`has_issue`) | products, USDA | quarantine |
| Nutrients between 0 and 100 g | products, USDA | quarantine |
| Sugars ≤ carbohydrates | products, USDA | quarantine |
| Saturated fat ≤ fat | products, USDA | quarantine |
| Product name present | products, USDA | warn |
| Nutri-Score only `a`–`e` | products | warn |
| **Relationships:** category exists in the mapping table | products, USDA | stop |
| **Relationships:** country is Lebanon or France | products | stop |
| At least 30 products per country and category (BR6) | products | warn |
| Rows in = passed + quarantined | products, USDA | stop |
| At least 90% of rows pass | products, USDA | stop |
| **Relationships:** every fact key exists in its dimension | warehouse | stop |
| **History:** one current version per product | warehouse | stop |

## 5. Row counts (run of 2026-11-24)

From `clean_report.json`, `usda_clean_report.json` and the quality step output.

**Open Food Facts**

| Step | export | delta | API | total |
|---|---|---|---|---|
| Rows extracted | 369,903 | 13,871 | 930 | 384,704 |
| Rows in staging (`stg_off_*`): no barcode removed, repeats inside the source removed | 369,899 | 12,703 | 429 | 383,031 |
| After the country rule (BR1) | | | | 383,031 |
| After the latest version per barcode and country (BR2): the same product in several sources | | | | 377,267 |
| After the category joins J1 and J2 (BR3): 366,410 in a study category, 10,857 `other` | | | | 377,267 |
| Passed the quality step (loaded into the warehouse) | | | | 374,264 |
| Quarantined, with the reason | | | | 3,003 |

Of the 377,267 products, 373,043 are French and 4,224 Lebanese; 105 are tagged with both
countries and count as Lebanese (BR1). Lebanese data has large gaps: 85.8% have no category
tags, 92.2% no Nutri-Score, 65.2% no sugar value and 70.1% no salt value.

**USDA**

| Step | Rows |
|---|---|
| Rows extracted (a food found by several searches appears several times) | 10,200 |
| Rows in staging (`stg_usda`) | 10,200 |
| After one row per `fdc_id` | 6,777 |
| After the mapping join J3 (BR4): 5,561 matched, 1,216 `other` | 6,777 |
| Passed the quality step | 6,732 |
| Quarantined, with the reason | 45 |

The joins never changed the number of products: rows before = rows after for J2 and J3.
