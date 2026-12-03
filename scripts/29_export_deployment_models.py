from pathlib import Path
import joblib
import pandas as pd

from gearphm.config import PATHS
from gearphm import engineering as E
from gearphm import labels as L
from gearphm import models as M

# 1. Load training data
df = pd.read_parquet(
    PATHS["processed"] / "analysis_runs.parquet"
).sort_values(["exp", "run"]).reset_index(drop=True)

# 2. Reproduce the original training target
df["label_rel"] = (
    df[L.LABEL]
    - df.groupby("exp")[L.LABEL].transform("first")
)

# 3. Get the original 216 features
features = E.feature_names()

# 4. Train using the existing model configuration
model = M.make_model("gpr", None, features)
model.fit(df[features].values, df["label_rel"].values)

# 5. Export the fitted model
out = Path(__file__).resolve().parents[1] / "deployment/models/v1.0.0"
out.mkdir(parents=True, exist_ok=True)

path = out / "gpr_bundle.joblib"

joblib.dump({
    "model": model,
    "features": features
}, path)

print("Model:", model)
print("Number of features:", len(features))
print("Saved to:", path)
print("Size (MiB):", path.stat().st_size / 1024**2)