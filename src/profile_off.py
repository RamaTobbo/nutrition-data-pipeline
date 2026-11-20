"""Profile the extracted Open Food Facts data: what is messy, and which categories can be compared."""
import glob

import pandas as pd

from src import config

path = sorted(glob.glob(str(config.RAW / "off" / "*" / "products_lebanon_france.parquet")))[-1]
df = pd.read_parquet(path)
is_lb = df["countries_tags"].fillna("").str.contains(config.LEBANON_PATTERN, regex=True)
lb, fr = df[is_lb], df[~is_lb]
print("file:", path)
print("Lebanon:", len(lb), "| France:", len(fr))

blank = lambda s: s.isna() | (s.str.strip() == "")
print("\n--- Lebanon: missing values per column ---")
print(pd.DataFrame({"missing": lb.apply(lambda s: int(blank(s).sum()))}).assign(pct=lambda d: (d.missing / len(lb) * 100).round(1)))

print("\n--- Lebanon: barcodes ---")
print("length counts:", lb["code"].str.len().value_counts().sort_index().to_dict())
print("starting with 0:", int(lb["code"].str.startswith("0").sum()), "| duplicated codes:", int(lb["code"].duplicated().sum()))

print("\n--- Lebanon: names ---")
names = lb["product_name"].fillna("")
print("empty:", int((names.str.strip() == "").sum()),
      "| with Arabic letters:", int(names.str.contains(r"[\u0600-\u06FF]").sum()),
      "| with accents/other Latin:", int(names.str.contains(r"[\u00C0-\u024F]").sum()))
print("most common names:", names.value_counts().head(8).to_dict())

print("\n--- Lebanon: nutri-score values ---")
print(lb["nutriscore_grade"].value_counts(dropna=False).to_dict())

print("\n--- Lebanon: impossible values (per 100 g) ---")
for col in ["sugars_100g", "fat_100g", "saturated-fat_100g", "carbohydrates_100g", "proteins_100g", "salt_100g", "fiber_100g"]:
    x = pd.to_numeric(lb[col], errors="coerce")
    print(f"{col}: with value {int(x.notna().sum())}, above 100: {int((x > 100).sum())}, negative: {int((x < 0).sum())}")
kcal = pd.to_numeric(lb["energy-kcal_100g"], errors="coerce")
print("energy-kcal_100g above 900:", int((kcal > 900).sum()))

print("\n--- Categories with at least 30 products WITH a sugar value in BOTH countries ---")
def category_counts(frame, label):
    f = frame[pd.to_numeric(frame["sugars_100g"], errors="coerce").notna()]
    tags = f["categories_tags"].dropna().str.split(",").explode().str.strip()
    return tags[tags != ""].value_counts().rename(label)

both = pd.concat([category_counts(lb, "lebanon"), category_counts(fr, "france")], axis=1).dropna()
both = both[(both["lebanon"] >= 30) & (both["france"] >= 30)].sort_values("lebanon", ascending=False)
print(both.head(40).to_string())
print("categories that qualify:", len(both))