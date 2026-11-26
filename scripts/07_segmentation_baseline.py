"""Step 5b-7 baseline: small U-Net trained on the classical pit masks (weak labels),
leave-one-experiment-out over A, B, C. Caches the dataset, the weights and the metrics.

Usage: python scripts/07_segmentation_baseline.py [--epochs 15] [--rebuild]
Outputs (data_root/processed/vision/): weak_dataset.npz/.csv, unet_test{A,B,C}.pt,
         seg_metrics_per_image.csv, seg_metrics_summary.csv
"""
import argparse
import numpy as np, pandas as pd, torch
from gearphm.config import PATHS
from gearphm.vision import load, segment

ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--rebuild", action="store_true")
ap.add_argument("--enhancer", default="clahe", help="input enhancement: clahe | flatten+clahe | flatten | original")
args = ap.parse_args()
OUT = PATHS["processed"] / "vision"; OUT.mkdir(parents=True, exist_ok=True)
print("device:", "cuda" if torch.cuda.is_available() else "cpu", " input:", args.enhancer)

t = load.image_table(exps=("A", "B", "C"))
data = segment.build_weak_dataset(t, OUT / f"weak_dataset_{args.enhancer}.npz", rebuild=args.rebuild, enhancer=args.enhancer)
print("dataset:", data["X"].shape)

parts = []
for e in ("A", "B", "C"):
    model, hist = segment.train_fold(data, e, OUT, epochs=args.epochs, enhancer=args.enhancer)
    te = (data["meta"].exp == e).values
    P = segment.predict(model, data["X"][te])
    np.save(OUT / f"pred_test{e}.npy", (P * 255).astype(np.uint8))
    m = segment.evaluate(P, data["Y"][te], data["F"][te], data["meta"][te].reset_index(drop=True))
    m["test_exp"] = e; parts.append(m)
res = pd.concat(parts, ignore_index=True)
res.to_csv(OUT / f"seg_metrics_per_image_{args.enhancer}.csv", index=False)
summ = res.groupby("test_exp").agg(iou=("iou", "mean"), dice=("dice", "mean"), precision=("precision", "mean"),
                                  recall=("recall", "mean"), area_rel_err_median=("rel_err", lambda s: s.abs().median()),
                                  area_abs_err_mean=("abs_err", lambda s: s.abs().mean()), n=("iou", "size"))
summ.to_csv(OUT / f"seg_metrics_summary_{args.enhancer}.csv")
pd.set_option("display.width", 200); print(summ.round(3))
