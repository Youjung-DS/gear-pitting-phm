"""Step 2: build the photo catalog (one row per image) and print coverage per checkpoint.

Usage:  python scripts/02_build_photo_catalog.py
"""
import pandas as pd
from gearphm.config import PATHS
from gearphm.photos import build_photo_catalog

cat = build_photo_catalog()
cat.to_parquet(PATHS["processed"] / "photo_catalog.parquet", index=False)
cat.to_csv(PATHS["processed"] / "photo_catalog.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
cov = cat.pivot_table(index=["exp", "order", "checkpoint"], columns="variant",
                      values="path", aggfunc="count", fill_value=0)
teeth = (cat[cat.tooth_valid & cat.variant.isin(["all_teeth", "burst"])]
         .groupby(["exp", "order", "checkpoint"])["tooth"].nunique().rename("teeth_covered"))
print(cov.join(teeth).to_string())
bad = cat[~cat.tooth_valid & cat.tooth.notna()]
print("\ninvalid tooth ids:\n", bad[["exp", "checkpoint", "variant", "path"]].to_string())
