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

The pipeline runs in two parts: first **extract** (off_export, off_delta, off_api, usda), then **clean** (clean_off, clean_usda). The clean steps write `data/staging/*.parquet`.

What happens with the 1.5 GB bulk export:

- **Nothing on disk** (fresh clone): it downloads the export first (this can take 30 minutes or more).
- **Export already downloaded, but filtered with old settings** (or no manifest): it re-filters the `.csv.gz` already on disk, without downloading again.
- **Export already downloaded and filtered with the current France categories**: it skips the export step.
- Use `--with-export` to force a new download.

Other options:

- Use `--skip` to skip steps. Step names: `off_export`, `off_delta`, `off_api`, `usda`, `clean_off`, `clean_usda`. Example: `python run_pipeline.py --skip off_api usda`.
- Each step runs as its own process. If one extractor fails, the other extractors still run, but the clean steps do not run. The pipeline then exits with an error at the end.
- A log file is written to `logs/`.

You can also run each step alone:

```bash
python -m src.extract.off_export
python -m src.extract.off_delta
python -m src.extract.off_api
python -m src.extract.usda
python -m src.transform.clean_off
python -m src.transform.clean_usda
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

- `.github/workflows/daily_delta.yml` runs the delta extractor every day at 07:30 UTC. You can also start it by hand from the Actions tab.
- It needs a repository secret named `OFF_USER_AGENT`.
- The watermark and previous files are kept between runs with a cache.
- The results are uploaded as an artifact.

## Staging

TODO

## Tests

TODO

## Warehouse

TODO

## Dashboard

TODO
