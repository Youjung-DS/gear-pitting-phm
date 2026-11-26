"""Image -> label chain: pit-area ratio of every photo, per tooth, per run, and the labelled CI data.

    score_images(table)            pit-area ratio of every image (classical rule, training-free),
                                   with one tooth-face box per inspection (session_boxes)
    tooth_ratios(per_image)        one value per (exp, checkpoint, tooth): median over repeated shots
    shot_repeatability(per_image)  spread between repeated shots of the same tooth (measurement noise)
    run_labels(per_tooth)          per run: max over teeth (+ worst tooth, mean), running max, stage
    label_minutes(minutes, runs)   attach the run label to every minute of CI data
                                   (end-of-run step label and a label interpolated in operating hours)

The label is the pit-area ratio of the worst tooth measured after run N, made non-decreasing
(pitting does not heal), so it applies to the sensor data of run N.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .vision import load, roi, classical

STAGE_CUTS = (0.17, 0.33)                     # fraction: healthy < 0.17 <= pit < 0.33 <= spall
LABEL = "label"                               # run label: worst-tooth pit-area ratio, running max, on the 0-1 scale
STAGES = ["healthy", "pit", "spall"]


SESSION = ["exp", "order", "variant"]        # photos of one inspection with one camera set-up


def face_boxes(table: pd.DataFrame, work_w: int = 640) -> pd.DataFrame:
    """Tooth-face box found on every photo separately (vision.roi), as fractions of the frame:
    x0, x1 (left, right), y0, y1 (top, bottom)."""
    recs = []
    for r in table.itertuples():
        im = load.read_image(r.path, work_w=work_w)
        b = roi.face_geometry(im)["box"]
        h, w = im.shape
        recs.append(dict(path=str(r.path), x0=b[0] / w, x1=b[1] / w, y0=b[2] / h, y1=b[3] / h) if b
                    else dict(path=str(r.path)))
    return table[SESSION].reset_index(drop=True).join(pd.DataFrame(recs))


def session_boxes(boxes: pd.DataFrame) -> pd.DataFrame:
    """One face box per inspection and camera set-up. The tooth sits in the same position for every
    photo of an inspection, so the box should not move from tooth to tooth. Left, right and bottom
    are the medians. The top is the lower quartile of the per-photo tops: the per-photo rule looks
    for the glare / chamfer edge and, on a damaged tooth, sometimes takes the edge of the pitting
    band or of a spall instead, which puts the top too low and cuts damage out of the face. Those
    cases are the upper tail of the distribution; the lower quartile ignores them."""
    g = boxes.groupby(SESSION)
    out = g[["x0", "x1", "y1"]].median()
    out["y0"] = g.y0.quantile(0.25)
    out["y0_per_photo_max"] = g.y0.max()
    return out.reset_index()


def score_images(table: pd.DataFrame, work_w: int = 640, consistent_roi: bool = True, **rule) -> pd.DataFrame:
    """Pit-area ratio of each image in `table` (columns exp, checkpoint, order, tooth, variant, shot, path).

    The face mask (vision.roi) and the pit mask (vision.classical) run on the raw grey image.
    consistent_roi=True uses one face box per inspection (session_boxes); the ratio with the box
    found on the photo itself is kept as area_ratio_photo_roi for comparison."""
    table = table.reset_index(drop=True)
    sb = session_boxes(face_boxes(table, work_w)).set_index(SESSION) if consistent_roi else None
    recs = []
    for r in table.itertuples():
        im = load.read_image(r.path, work_w=work_w)
        own = roi.tooth_face_mask(im)
        _, info_own = classical.pit_candidate_mask(im, own, **rule)
        face = own
        if consistent_roi:
            b = sb.loc[(r.exp, r.order, r.variant)]
            h, w = im.shape
            face = np.zeros(im.shape, bool)
            face[int(round(b.y0 * h)):int(round(b.y1 * h)), int(round(b.x0 * w)):int(round(b.x1 * w))] = True
        _, info = classical.pit_candidate_mask(im, face, **rule)
        ys, xs = np.where(face)
        recs.append(dict(exp=r.exp, checkpoint=r.checkpoint, order=r.order, tooth=int(r.tooth),
                         variant=r.variant, shot=r.shot, face_frac=float(face.mean()), **info,
                         area_ratio_photo_roi=info_own["area_ratio"],
                         box_x0=xs.min(), box_x1=xs.max() + 1, box_y0=ys.min(), box_y1=ys.max() + 1,
                         path=str(r.path)))
    return pd.DataFrame(recs)


def face_mask_of(row, shape) -> np.ndarray:
    """Face mask stored with a scored image (row of score_images output)."""
    m = np.zeros(shape, bool)
    m[int(row.box_y0):int(row.box_y1), int(row.box_x0):int(row.box_x1)] = True
    return m


# Frames taken with a different camera view than the rest of the gear's history. In Exp-C from
# run 5 the folder "All Teeth" is the new close-up, greenish view and "All Teeth 2" repeats the
# original view of runs 1-4; the new view reads about a third lower, so it is left out of the label.
INCONSISTENT_VIEWS = [("C", 5, "all_teeth")]           # (exp, from checkpoint order, variant)


def consistent_view(per_image: pd.DataFrame, rules=INCONSISTENT_VIEWS) -> pd.Series:
    """True for images taken with the gear's original camera view."""
    keep = pd.Series(True, index=per_image.index)
    for e, o, v in rules:
        keep &= ~((per_image.exp == e) & (per_image.order >= o) & (per_image.variant == v))
    return keep


def tooth_ratios(per_image: pd.DataFrame, rules=INCONSISTENT_VIEWS) -> pd.DataFrame:
    """One pit-area ratio per tooth and checkpoint: median over all shots of that tooth taken with
    the gear's original camera view (webcam bursts count as repeated shots), plus the shot count."""
    per_image = per_image[consistent_view(per_image, rules)]
    g = per_image.groupby(["exp", "order", "checkpoint", "tooth"])
    out = g.agg(area_ratio=("area_ratio", "median"), largest_ratio=("largest_ratio", "median"),
                n_shots=("area_ratio", "size")).reset_index()
    return out.sort_values(["exp", "order", "tooth"]).reset_index(drop=True)


def shot_repeatability(per_image: pd.DataFrame, rules=INCONSISTENT_VIEWS) -> pd.DataFrame:
    """For teeth photographed more than once at the same checkpoint with the same camera view:
    within-tooth standard deviation of the ratio (shot-to-shot noise) next to the between-tooth
    spread at the same checkpoint."""
    per_image = per_image[consistent_view(per_image, rules)]
    g = per_image.groupby(["exp", "order", "tooth"])["area_ratio"]
    multi = g.agg(["size", "std", "mean"]).reset_index()
    multi = multi[multi["size"] > 1]
    between = per_image.groupby(["exp", "order", "tooth"])["area_ratio"].median() \
                       .groupby(["exp", "order"]).std().rename("between_tooth_sd").reset_index()
    out = multi.groupby("exp").agg(teeth_with_repeats=("tooth", "size"), shots_per_tooth=("size", "median"),
                                   within_tooth_sd=("std", "median")).reset_index()
    out = out.merge(between.groupby("exp").between_tooth_sd.median().reset_index(), on="exp", how="left")
    out["noise_to_signal"] = out.within_tooth_sd / out.between_tooth_sd
    return out


def stage_of(x, cuts=STAGE_CUTS) -> pd.Series:
    return pd.Series(pd.Categorical.from_codes(np.digitize(np.asarray(x, float), cuts), STAGES))


def run_labels(per_tooth: pd.DataFrame, cuts=STAGE_CUTS, last_run_is_spall: bool = True) -> pd.DataFrame:
    """Per checkpoint after run N (order >= 1): max over the teeth, the tooth that has it, the
    second-largest tooth and the mean over teeth; label = running max of the max within the gear.
    The break-in checkpoint (order -1) is kept as `start` for the interpolated minute label.

    Stage: healthy / pit / spall from the thresholds in `cuts`. With last_run_is_spall the last run
    of every experiment is spall whatever its ratio, because each experiment is a run-to-failure
    test that was stopped when a tooth spalled (`stage_basis` says which rule applied)."""
    rows = []
    for (e, o), g in per_tooth.groupby(["exp", "order"]):
        s = g.set_index("tooth").area_ratio.sort_values(ascending=False)
        rows.append(dict(exp=e, order=o, area_max=s.iloc[0], worst_tooth=int(s.index[0]),
                         area_2nd=s.iloc[1], area_mean=s.mean(), area_median=s.median()))
    lab = pd.DataFrame(rows).sort_values(["exp", "order"])
    start = lab[lab.order == -1].set_index("exp").area_max.rename("area_breakin")
    lab = lab[lab.order >= 1].rename(columns={"order": "run"}).copy()
    lab["label"] = lab.groupby("exp").area_max.cummax()
    lab["label_mean"] = lab.groupby("exp").area_mean.cummax()
    lab["stage"] = stage_of(lab.label, cuts).values.astype(object)
    lab["stage_basis"] = "threshold"
    if last_run_is_spall:
        last = lab.groupby("exp").run.transform("max") == lab.run
        lab.loc[last & (lab.stage != "spall"), "stage_basis"] = "last run of a run-to-failure test"
        lab.loc[last, "stage"] = "spall"
    lab = lab.merge(start, left_on="exp", right_index=True, how="left")
    return lab.reset_index(drop=True)


def label_minutes(minutes: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Every minute of run N gets
        label_end     the label measured after run N (what the challenge scores, one value per run)
        label_interp  linear in operating hours from the label before the run (previous checkpoint,
                      break-in for run 1) to the label after it; runs without their own checkpoint
                      are skipped.
    Minutes of runs without a photo checkpoint (e.g. Exp-A run 2 has photos but no sensor data,
    the reverse never happens) are dropped."""
    out = []
    for e, g in minutes.groupby("exp"):
        L = labels[labels.exp == e].sort_values("run")
        if L.empty:
            continue
        before = dict(zip(L.run, L.label.shift(1)))
        b0 = min(L.area_breakin.iloc[0], L.label.iloc[0]) if np.isfinite(L.area_breakin.iloc[0]) else L.label.iloc[0]
        before[L.run.iloc[0]] = b0
        after = dict(zip(L.run, L.label))
        for r, m in g.groupby("run"):
            if r not in after:
                continue
            h0, h1 = m.op_hours_nominal.min(), m.op_hours_nominal.max()
            w = (m.op_hours_nominal - h0) / max(h1 - h0, 1e-9)
            out.append(m.assign(label_end=after[r], label_interp=before[r] + w * (after[r] - before[r])))
    return pd.concat(out, ignore_index=True)
