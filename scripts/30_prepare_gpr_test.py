from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from gearphm.config import PATHS

root = Path(__file__).resolve().parents[1]

# Load the saved model
bundle = joblib.load(
    root / "deployment/models/v1.0.0/gpr_bundle.joblib"
)

model = bundle["model"]
features = bundle["features"]

# Load test data
df = pd.read_parquet(
    PATHS["processed"] / "analysis_runs_test.parquet"
)

X = df[features].values
predictions = model.predict(X)

# Save reference inputs and predictions
out = root / "deployment/test_data"
out.mkdir(parents=True, exist_ok=True)

np.savez(
    out / "gpr_reference.npz",
    X=X,
    predictions=predictions
)

print("Input shape:", X.shape)
print("Predictions:", predictions)
print("Saved:", out / "gpr_reference.npz")