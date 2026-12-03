from pathlib import Path
import runpy
import json
import joblib
import numpy as np

# Execute the existing Method 4 script
s = runpy.run_path(
    str(Path(__file__).with_name(
        "28_method4_second_spall_rule.py"
    ))
)

root = Path(__file__).resolve().parents[1]
out = root / "deployment/models/v1.0.0"

# Verify consistency with the previously exported GPR
bundle = joblib.load(out / "gpr_bundle.joblib")

X = s["new"][bundle["features"]].values

np.testing.assert_allclose(
    bundle["model"].predict(X),
    s["reg"],
    rtol=1e-6,
    atol=1e-8
)

# Method 4 calibration parameters
params = s["VARIANTS"][
    "Method 4: second rule, all five numbers set again"
]

# Historical-rise thresholds
thresholds = {"ALR__p95": s["alr_thr"]}
thresholds.update({
    f: thr for f, (_, thr) in s["slope"].items()
})

config = {
    "version": "1.0.0",
    "method": 4,
    "primary_detector": s["det"].table.to_dict("records"),
    "secondary_thresholds": thresholds,
    "rise_floors": {
        f: s["E"].rise_floor(s["df"], f)
        for f in thresholds
    },
    "calibration": dict(zip(
        ["a", "b", "L0", "c", "LA"], params
    ))
}

with open(out / "method4_config.json", "w") as f:
    json.dump(config, f, indent=4)

# Save reference data for deployment verification
np.savez(
    root / "deployment/test_data/method4_reference.npz",
    X=X,
    exp=s["new"]["exp"].to_numpy(dtype=str),
    run=s["new"]["run"].to_numpy(),
    regular=s["reg"],
    votes=s["votes"],
    jump=s["jump"],
    second=s["second"],
    predictions=s["build"](*params)
)

print("GPR consistency: PASSED")
print(json.dumps(config, indent=4))
print("Method 4 export completed.")