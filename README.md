# nutrition-data-pipeline

DSC620 project, topic T7.

**Question:** how do packaged foods sold in Lebanon compare with France in Nutri-Score, sugar and salt per 100 g, by food category?

**Authors:** Gaelle and Rama.

## Extraction layer

### Sources

| Source | Type | What we take | Script |
|---|---|---|---|
| Open Food Facts bulk export | File (CSV.gz, 1.5 GB) | Lebanon + France products | `src/extract/off_export.py` |
| Open Food Facts daily delta files | Files | Lebanon + France products, loaded incrementally with a watermark | `src/extract/off_delta.py` |
| Open Food Facts search API | API | Lebanese products for 6 categories (snacks, dairies, cereals-and-potatoes, beverages, condiments, spreads), with retries and back-off | `src/extract/off_api.py` |
| USDA FoodData Central | API | US branded foods for the same 6 categories | `src/extract/usda.py` |

### Setup (fresh clone)

You need Python 3.12 or newer.

```bash
git clone https://github.com/RamaTobbo/nutrition-data-pipeline.git
cd nutrition-data-pipeline
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill it in:

```
OFF_USER_AGENT=AppName/Version (your.email@example.com)
USDA_API_KEY=your_key_here
```

- `OFF_USER_AGENT` must contain a real email.
- `USDA_API_KEY` is a free key from https://fdc.nal.usda.gov/api-key-signup
- Never commit `.env`. It is in `.gitignore`.

### Run

```bash
python run_pipeline.py
```

- `python run_pipeline.py` is the **full run**: the daily scheduled run.
- `python run_pipeline.py --demo` is for the **live demo** (about 2 minutes): it reuses the export on disk, reads 1 day of delta files and 1 page of snacks from each API, then cleans, checks and loads as normal.
- The demo only adds small extra files (`*-demo`); it never overwrites what the full run produced.

The pipeline runs in this order:

1. **extract**: off_export, off_delta, off_api, usda
2. **clean**: clean_off, clean_usda (write `data/staging/*_clean.parquet`)
3. **quality**: data tests on staging (writes `data/staging/*_passed.parquet` and the quarantine tables)
4. **load**: load_warehouse (writes `data/warehouse/nutrition.duckdb` from the passed rows)
5. **quality on the warehouse**: quality_warehouse (checks the star schema)

What happens with the 1.5 GB bulk export:

- **Nothing on disk** (fresh clone): it downloads the export first (this can take 30 minutes or more).
- **Export already downloaded, but filtered with old settings** (or no manifest): it re-filters the `.csv.gz` already on disk, without downloading again.
- **Export already downloaded and filtered with the current France categories**: it skips the export step.
- Use `--with-export` to force a new download.

Other options:

- Use `--skip` to skip steps. Step names: `off_export`, `off_delta`, `off_api`, `usda`, `clean_off`, `clean_usda`, `quality`, `load_warehouse`, `quality_warehouse`. Example: `python run_pipeline.py --skip off_api usda`.
- Each step runs as its own process. If one extractor fails, the other extractors still run, but all later steps are skipped. If a step fails in clean, quality or load, all later steps are skipped too. The pipeline then exits with an error at the end.
- A log file is written to `logs/`.

You can also run each step alone:

```bash
python -m src.extract.off_export
python -m src.extract.off_delta
python -m src.extract.off_api
python -m src.extract.usda
python -m src.transform.clean_off
python -m src.transform.clean_usda
python -m src.quality.run_quality
python -m src.load.build_warehouse
python -m src.quality.run_quality --warehouse
```

### What gets written

`data/` is not in git.

- `data/raw/...`: untouched downloads and API responses. Each run has a manifest (size, SHA-256, row counts).
- `data/extracted/...`: Parquet files. All columns are text, so barcodes keep their leading zeros. (The bulk export Parquet file is saved next to its download, in `data/raw/off/`.)
- `data/state/off_delta_watermark.json`: the watermark.

### How incremental loading works

- The delta file names contain a start and an end timestamp.
- The end timestamp of the last processed file is the **watermark**.
- Each run also re-reads the last 24 hours of files (overlap window), in case a file was published late.
- The watermark is saved only after all files succeeded.
- Re-running gives identical output (idempotent).
- Duplicates across sources and days are handled later, in staging: we keep the latest `last_modified_t` per barcode and country.

### Respecting Open Food Facts rules

- We send a User-Agent with an email.
- We use the bulk export for large data.
- The search API is limited to 10 requests per minute, so we pause 7 s between calls.
- We retry with back-off on 429 and 5xx errors.

### Running the tests

```bash
python -m pytest -v
```

The unit tests are in `tests/test_extract.py`. GitHub Actions also runs them on every push (`.github/workflows/ci.yml`).

### Scheduling

- `.github/workflows/daily_pipeline.yml` runs the **whole pipeline** (`python run_pipeline.py`) every day at 07:30 UTC. You can also start it by hand from the Actions tab. If the pipeline fails, the workflow fails.
- Each run writes one row to the `run_log` table in `data/warehouse/nutrition.duckdb`: start, end, trigger, status, failed steps, and row counts. The latest row is shown in the run summary.
- The first run downloads the 1.5 GB export (about 10 minutes). Later runs reuse the extracted data from the cache, so the export step is skipped.
- It needs two repository secrets: `OFF_USER_AGENT` and `USDA_API_KEY`.
- The logs and manifest files are uploaded as an artifact (kept 14 days).

## Staging

Each source is cleaned on its own first (one staging table per source), then the Open Food Facts sources are merged:

```
python -m src.transform.clean_off    # export + delta + API -> stg_off_*.parquet -> products_clean.parquet
python -m src.transform.clean_usda   # USDA -> stg_usda.parquet -> usda_clean.parquet
```

- **Staging tables** (`data/staging/stg_off_export`, `stg_off_delta`, `stg_off_api`, `stg_usda`): placeholders become missing, barcodes stay text with a 14-digit key (`gtin14`), types are cast, and duplicates inside a source are removed.
- **Merge:** the 3 Open Food Facts tables are stacked, the latest version of each product is kept, and each product gets one of the 6 study categories through a join.
- **Joins with row counts:** every join logs the rows before and after, and stops the pipeline if a join would multiply rows (`src/transform/joins.py`). The counts are in `data/staging/clean_report.json` and `usda_clean_report.json`.
- **Impossible values** are flagged (`quality_issues`), not deleted; the quality step quarantines them.
- **Quality step**, between cleaning and loading:
  ```
  python -m src.quality.run_quality              # staging -> *_passed.parquet + quarantine
  python -m src.quality.run_quality --warehouse  # after the load: star-schema relationships
  ```
  Bad rows go to `quarantine_products` / `quarantine_usda` with their reason, and every check result goes to `quality_log`.

All cleaning rules, the joins, the 8 business rules and the row counts are documented in [`docs/design.md`](docs/design.md).

## Tests

There are two kinds of tests.

**Unit tests** (162, run on every push by `.github/workflows/ci.yml`) check the code on small hand-made tables, without network or real data:

```
python -m pytest tests -v
```

| File | What it tests | Tests |
|---|---|---|
| `test_extract.py` | extractors: formats, watermark, country/category filter, USDA nutrients | 18 |
| `test_transform.py` | Open Food Facts cleaning, staging per source, category joins | 19 |
| `test_transform_usda.py` | USDA cleaning, salt from sodium, mapping join | 11 |
| `test_mapping.py` | the OFF-USDA category mapping table | 5 |
| `test_quality.py` | the data tests, quarantine, stop rules | 25 |
| `test_warehouse.py` | star schema, History (SCD Type 2), views | 11 |
| `test_run_log.py` | the run-log table | 4 |
| `test_pipeline.py` | the export plan, demo mode and the `off_api` soft step in `run_pipeline.py` | 9 |
| `test_dashboard_queries.py` | dashboard numbers: median/mean, confidence intervals, KPIs, coverage, history, one load date for every section | 60 |

**Data tests** (the quality step, `src/quality/checks.py`) check the real data on every run. Each has a severity: **stop** (the pipeline halts), **quarantine** (the row is set aside with its reason) or **warn** (logged only). They include barcode uniqueness and format, nutrient ranges, sugars ≤ carbohydrates, saturated fat ≤ fat, relationships (category, country, and every fact key in its dimension), one current version per product (History), at least 30 products per country and category, and row counts in = passed + quarantined. The full list is in [`docs/design.md`](docs/design.md).

On Windows, if `pytest` is blocked, use `python -m pytest`.

## Warehouse

The clean data is loaded into a **DuckDB** database: `data/warehouse/nutrition.duckdb` (not in git, like the rest of `data/`).

It is a **star schema**: one big table of measurements (the fact table) in the middle, and small tables around it that describe each measurement (the dimensions).

- `fact_product_nutrition`: the nutrients per 100 g, the NOVA group and the source of each product.
  **Grain:** one row per product x country x load date.
- `dim_product`: product name, brands and quantity. It keeps **history** (slowly changing dimension type 2): when one of these changes, the old version is closed (`valid_to`, `is_current = false`) and a new version is added.
- `dim_country` (France, Lebanon), `dim_category` (the 6 study categories + `other`), `dim_nutriscore` (a to e, and `unknown`), `dim_date`.
- `ref_usda_food`: the clean USDA foods, used as a US reference. It is replaced on every run.
- `load_log`: one row per run, with the row counts.
- Views on the latest load date: `v_category_comparison` (average sugar and salt per country and category, and whether both countries have at least 30 values) and `v_nutriscore_distribution` (number of products per Nutri-Score grade).

The **quality step is the only gate**: the warehouse is loaded from `products_passed.parquet` and `usda_passed.parquet`, so quarantined rows never reach the warehouse. Rows that are flagged but passed on purpose are kept, for example USDA foods whose only issue is an invalid barcode (rule BR8). `ref_usda_food` keeps the `has_issue` column so you can see them.

Loading the same date twice gives the same result: the rows of that date are deleted and inserted again, in one transaction.

Run it alone (after the quality step, which writes the `*_passed.parquet` files it reads):

```bash
python -m src.load.build_warehouse                         # load date = today
python -m src.load.build_warehouse --load-date 2026-11-22
```

`python run_pipeline.py` runs it automatically (`load_warehouse`), after the quality step and before the quality checks on the warehouse. It is skipped if an extract, clean or quality step failed. Tests: `tests/test_warehouse.py`.

## Dashboard

A one-page Dash dashboard that answers the question: how do packaged foods sold in Lebanon compare with France?

1. **Sugar and salt per category:** average sugar or salt (g per 100 g), Lebanon vs France. Use the dropdown to switch between sugar and salt. Only categories with at least 30 products with a value in each country are shown; a note lists the others.
2. **Nutri-Score grades:** the share of each grade (A to E, and "no Nutri-Score") in one category. Use the dropdown to pick the category.
3. **Is there enough data?** The number of products with a sugar value per category and country, with a line at 30 (the minimum to compare).

It only reads the warehouse (`data/warehouse/nutrition.duckdb`, read-only). Build the warehouse first with `python run_pipeline.py`.

```bash
python -m dashboard.app
```

Then open http://127.0.0.1:8050
