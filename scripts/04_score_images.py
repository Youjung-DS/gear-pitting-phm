"""Step 4: run the image damage metric on every catalogued photograph.

Output: processed/image_damage.parquet  (catalog columns + METRICS), one row per image.
Re-run after changing gearphm.damage_image (takes a few minutes for ~2100 images).
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from tqdm import tqdm
from gearphm.config import PATHS
from gearphm.photos import load_photo_catalog
from gearphm.damage_image import analyze_image, result_dict


def _score(path):
    try:
        return result_dict(analyze_image(path))
    except Exception as e:          # keep going; mark failure
        return {"error": str(e)}


if __name__ == "__main__":
    cat = load_photo_catalog()
    with ProcessPoolExecutor() as ex:
        res = list(tqdm(ex.map(_score, cat["path"], chunksize=8), total=len(cat), file=sys.stdout, mininterval=5))
    out = pd.concat([cat.reset_index(drop=True), pd.DataFrame(res)], axis=1)
    out.to_parquet(PATHS["processed"] / "image_damage.parquet", index=False)
    out.to_csv(PATHS["processed"] / "image_damage.csv", index=False)
    print("scored", len(out), "images; failures:", out["error"].notna().sum() if "error" in out else 0)
