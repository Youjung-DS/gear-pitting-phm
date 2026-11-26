"""Sensor -> damage regression at run level (one prediction per run, as in the challenge).

Inputs are run-level medians of the condition indicators over the steady minutes of each run,
divided by the same gear's first run; the target is the image label (max pitting-area ratio over
the 28 teeth, running max), expressed in percent.

Public API
    run_features(minutes)                 run medians (steady minutes, fallback for short runs)
    clean_star(runs)                      repair baseline-normalisation artefacts in the *star CIs
    normalise_to_first_run(runs, cols)    ratio to the gear's first run
    build_dataset(minutes, labels)        features + label table, one row per run
    feature_signs(df, features)           direction of each feature (mean within-gear Spearman)
    make_model(name, signs)               constant | hours | ridge | lasso | pls | svr | knn | rf | gbm | gpr
    cv_predict(df, model, features, scheme)  generic CV: in-fold feature selection, random K-fold,
                                          minute-level training
    paired_comparison(a, b)               MAE difference with bootstrap interval and Wilcoxon test
    cross_validate(df, features, models, scheme)   held-out predictions per gear
    running_max(pred)                     causal monotone post-processing
    score(pred)                           MSE, MAE, Spearman, stage accuracy per model and gear
    held_out_importance(df, features, model, scheme)  permutation importance on held-out gears
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CI_CHANNELS, CONTEXT_CHANNELS

# Starting set from the Meet-1 screening (same direction in >= 3 of 4 gears) + operating context
VIB_FEATURES = ["FM4star", "Accel1 RMS", "ptp", "kurtosis-e_op", "FLEET_WTMADE"]
CONTEXT_FEATURES = ["PAU Torque", "Temperature"]
FEATURES = [f + "__ref" for f in VIB_FEATURES] + CONTEXT_FEATURES
LABEL = "label_pct"
STAGE_CUTS = (17.0, 33.0)            # percent: healthy < 17 <= pit < 33 <= spall
STAR_RATIO = 20.0                    # *star run value > 20 x the gear median = baseline artefact (Exp-A run 1)
MIN_STEADY = 10                      # minutes; shorter runs fall back to their second half

SCHEMES = {
    "loeo": [["A"], ["B"], ["C"], ["F"]],          # leave one experiment out
    "gear_pair": [["A"], ["B", "C"], ["F"]],       # B and C are the same gear pair (C = flipped)
}


# ----------------------------------------------------------------------------- features
OIL_FEATURES = ["icm2_total"]          # ICM2 particle count per minute (DM4500 is cumulative: a time proxy)


def add_oil(minutes: pd.DataFrame) -> pd.DataFrame:
    """Sum of the ICM2 particle-count bins per minute (not cumulative, unlike DM4500)."""
    bins = [c for c in minutes.columns if c.startswith("icm2_bin")]
    if bins and "icm2_total" not in minutes.columns:
        minutes = minutes.assign(icm2_total=minutes[bins].sum(axis=1, min_count=1))
    return minutes


def run_features(minutes: pd.DataFrame, min_steady: int = MIN_STEADY, last_minutes: int | None = None) -> pd.DataFrame:
    """One row per run: median of every channel over the steady minutes (run_hours >= 1).
    Runs with fewer than `min_steady` steady minutes use the second half of the run instead
    (flagged in `window`), so short end-of-life runs still get a value.
    last_minutes: if given, only the last `last_minutes` minutes of that window are used (the
    photo label is taken after the run, so the end of the run is closest to the labelled state)."""
    minutes = add_oil(minutes)
    chans = [c for c in CONTEXT_CHANNELS + CI_CHANNELS + OIL_FEATURES if c in minutes.columns]
    rows = []
    for (e, r), g in minutes.groupby(["exp", "run"], sort=True):
        use, window = g[g.steady], "steady"
        if len(use) < min_steady:
            use, window = g[g.run_hours >= g.run_hours.max() / 2], "second half"
        if last_minutes:
            use = use.sort_values("run_hours").tail(last_minutes)
        row = use[chans].median()
        row["exp"], row["run"], row["window"], row["n_min"] = e, r, window, len(use)
        row["hours"] = g.op_hours_nominal.max()
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def clean_star(runs: pd.DataFrame, star_ratio: float = STAR_RATIO) -> pd.DataFrame:
    """Set *star values more than `star_ratio` times the gear's median to NaN and fill them from
    the nearest run of the same gear. (A fixed upper limit does not work: M6Astar / M8Astar are
    legitimately in the hundreds, and the Exp-B run-7 spall reading would be removed.)"""
    out = runs.sort_values(["exp", "run"]).copy()
    stars = [c for c in out.columns if c.endswith("star")]
    for c in stars:
        med = out.groupby("exp")[c].transform("median")
        out.loc[out[c] > star_ratio * med, c] = np.nan
        out[c] = out.groupby("exp")[c].transform(lambda s: s.bfill().ffill())
    return out


def normalise_to_first_run(runs: pd.DataFrame, cols) -> pd.DataFrame:
    out = runs.sort_values(["exp", "run"]).copy()
    for c in cols:
        out[c + "__ref"] = out.groupby("exp")[c].transform(lambda s: s / s.iloc[0])
    return out


def build_dataset(minutes: pd.DataFrame, labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """Run features (cleaned, normalised) joined with the label in percent when labels are given.
    labels: training table with exp, run, label_area_max."""
    r = normalise_to_first_run(clean_star(run_features(minutes)), VIB_FEATURES)
    if labels is not None:
        lab = labels[["exp", "run", "label_area_max"]].copy()
        lab[LABEL] = 100 * lab.pop("label_area_max")
        r = r.merge(lab, on=["exp", "run"], how="inner")
    return r.reset_index(drop=True)


def stage(y, cuts=STAGE_CUTS):
    return np.digitize(np.asarray(y, float), cuts)          # 0 healthy, 1 pit, 2 spall


def feature_signs(df: pd.DataFrame, features, label=LABEL) -> dict:
    """+1 / -1 from the mean within-gear Spearman with the label (0 for context channels)."""
    signs = {}
    for f in features:
        if f in CONTEXT_FEATURES:
            signs[f] = 0; continue
        rho = [spearmanr(g[f], g[label]).statistic for _, g in df.groupby("exp") if g[f].nunique() > 1]
        m = np.nanmean(rho) if len(rho) else 0.0
        signs[f] = int(np.sign(m)) if np.isfinite(m) else 0
    return signs


# ----------------------------------------------------------------------------- models
class HoursModel:
    """Baseline: isotonic regression of the label on operating hours (ignores the sensors)."""
    def fit(self, X, y, hours=None):
        self.iso = IsotonicRegression(out_of_bounds="clip").fit(hours, y); return self

    def predict(self, X, hours=None):
        return self.iso.predict(hours)


def make_model(name: str, signs: dict | None = None, features=None):
    if name == "constant":
        return DummyRegressor(strategy="mean")
    if name == "hours":
        return HoursModel()
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             RidgeCV(alphas=np.logspace(-2, 3, 30)))
    if name == "lasso":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LassoCV(alphas=np.logspace(-2, 1.5, 30), cv=3, max_iter=50_000))
    if name == "pls":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             PLSRegression(n_components=min(2, len(features or [0, 0]))))
    if name == "svr":
        return TransformedTargetRegressor(
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVR(C=3.0, epsilon=0.1, gamma="scale")),
            transformer=StandardScaler())
    if name == "knn":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             KNeighborsRegressor(n_neighbors=5, weights="distance"))
    if name == "rf":
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5,
                                     random_state=0, n_jobs=-1)
    if name == "gbm":
        cst = [signs.get(f, 0) for f in features] if signs else None
        return HistGradientBoostingRegressor(max_depth=2, min_samples_leaf=3, learning_rate=0.05,
                                             max_iter=150, l2_regularization=1.0,
                                             monotonic_cst=cst, random_state=0)
    if name == "gpr":
        p = len(features)
        ls = np.ones(p) if p <= 12 else 1.0          # one length scale per feature only when few features
        kernel = ConstantKernel(1.0) * RBF(length_scale=ls, length_scale_bounds=(1e-1, 1e3)) \
                 + WhiteKernel(0.1, (1e-4, 10))
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=3,
                                                      random_state=0))
    raise ValueError(name)


def _fit_predict(name, train, test, features, label=LABEL):
    signs = feature_signs(train, features, label) if name == "gbm" else None
    m = make_model(name, signs, features)
    if name == "hours":
        m.fit(None, train[label].values, hours=train.hours.values)
        return m, m.predict(None, hours=test.hours.values)
    m.fit(train[features].values, train[label].values)
    return m, np.ravel(m.predict(test[features].values))


def running_max(pred: pd.DataFrame, col="pred_raw") -> pd.Series:
    """Causal monotone post-processing: a prediction never drops below an earlier one of the same gear."""
    return pred.sort_values(["exp", "run"]).groupby(["model", "exp"])[col].cummax()


def cross_validate(df: pd.DataFrame, features, models, scheme="loeo", exclude_train=(), label=LABEL):
    """Held-out predictions: for every fold, train on the other gears and predict the held-out ones."""
    rows = []
    for fold in SCHEMES[scheme]:
        test = df[df.exp.isin(fold)]
        train = df[~df.exp.isin(fold) & ~df.exp.isin(exclude_train)]
        if test.empty:
            continue
        for name in models:
            _, p = _fit_predict(name, train, test, features, label)
            rows.append(test[["exp", "run", "hours", label]].assign(model=name, fold="+".join(fold), pred_raw=p))
    pred = pd.concat(rows, ignore_index=True).sort_values(["model", "exp", "run"])
    pred["pred"] = running_max(pred).reindex(pred.index)
    pred["scheme"] = scheme
    return pred.reset_index(drop=True)


def _metrics(g, col, label=LABEL):
    e = g[col] - g[label]
    rho = spearmanr(g[col], g[label]).statistic if g[col].nunique() > 1 else np.nan
    return pd.Series({"MSE": np.mean(e ** 2), "MAE": np.mean(np.abs(e)), "Spearman": rho,
                      "stage_acc": np.mean(stage(g[col]) == stage(g[label])), "n": len(g)})


def score(pred: pd.DataFrame, col="pred", label=LABEL):
    """Per model and held-out gear, plus the pooled score over all held-out runs (exp = 'all')."""
    per = pred.groupby(["model", "exp"]).apply(_metrics, col=col, label=label, include_groups=False)
    allr = pred.groupby("model").apply(_metrics, col=col, label=label, include_groups=False)
    allr.index = pd.MultiIndex.from_tuples([(m, "all") for m in allr.index], names=["model", "exp"])
    return pd.concat([per, allr]).sort_index()


def held_out_importance(df, features, model="gbm", scheme="gear_pair", n_repeats=200, label=LABEL, seed=0):
    """Permutation importance on the held-out gears: increase of held-out MAE when one feature is
    shuffled within the test fold, averaged over repeats and weighted by fold size."""
    rng = np.random.default_rng(seed)
    out = {f: [] for f in features}; w = []
    for fold in SCHEMES[scheme]:
        test = df[df.exp.isin(fold)]; train = df[~df.exp.isin(fold)]
        m, p = _fit_predict(model, train, test, features, label)
        base = np.mean(np.abs(p - test[label].values)); w.append(len(test))
        X = test[features].values
        for j, f in enumerate(features):
            inc = []
            for _ in range(n_repeats):
                Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
                inc.append(np.mean(np.abs(np.ravel(m.predict(Xp)) - test[label].values)) - base)
            out[f].append(np.mean(inc))
    w = np.array(w) / np.sum(w)
    return pd.Series({f: float(np.dot(v, w)) for f, v in out.items()}).sort_values(ascending=False)


# ----------------------------------------------------------------------------- generic CV (modelling track)
MODEL_NAMES = ["ridge", "lasso", "pls", "svr", "knn", "rf", "gbm", "gpr"]
MODEL_LABELS = {"constant": "Constant (mean)", "hours": "Hours only", "ridge": "Ridge",
                "lasso": "Lasso", "pls": "PLS", "svr": "SVR (RBF)", "knn": "kNN",
                "rf": "Random forest", "gbm": "Monotone GBM", "gpr": "Gaussian process"}


def fold_masks(df: pd.DataFrame, scheme: str, seed: int = 0):
    """Yield (fold name, test mask). Schemes: 'loeo', 'gear_pair' (held-out gears) or 'randomK'
    (K-fold over runs, shuffled with `seed`; ignores the gear, used to show leakage)."""
    if scheme in SCHEMES:
        for fold in SCHEMES[scheme]:
            yield "+".join(fold), df.exp.isin(fold).values
    elif scheme.startswith("random"):
        from sklearn.model_selection import KFold
        k = int(scheme[6:] or 5)
        for i, (_, te) in enumerate(KFold(k, shuffle=True, random_state=seed).split(df)):
            m = np.zeros(len(df), bool); m[te] = True
            yield f"r{seed}k{i}", m
    else:
        raise ValueError(scheme)


def cv_predict(df: pd.DataFrame, model: str, features, scheme="gear_pair", label=LABEL, exclude_train=(),
               seed=0, minutes: pd.DataFrame | None = None, minute_label="label_interp",
               fit_predict=None) -> pd.DataFrame:
    """Held-out predictions for one model.

    fit_predict  optional replacement for the fit on each fold: callable(model, train, test, feats, label)
              -> (info, prediction), e.g. spall.variant(detector_k=3); an info dict with "p_spall" /
              "regular" is added to the output as columns

    features  list of columns, or a callable select(train_df) -> list run on the training part of
              every fold (feature selection never sees the held-out runs)
    minutes   optional minute table (same feature columns, normalised): the model is then trained on
              the training runs' minutes with `minute_label`, and the run prediction is the median of
              its minute predictions
    Returns one row per held-out run with pred_raw, pred (running max) and the features used."""
    df = df.sort_values(["exp", "run"]).reset_index(drop=True)
    rows = []
    for fold, te in fold_masks(df, scheme, seed):
        test = df[te]
        train = df[~te & ~df.exp.isin(exclude_train)]
        if test.empty or train.empty:
            continue
        feats = list(features(train)) if callable(features) else list(features)
        extra = {}
        if fit_predict is not None:
            info, p = fit_predict(model, train, test, feats, label)
            if isinstance(info, dict):
                extra = {k: info[k] for k in ("regular", "p_spall") if k in info}
                if "detector" in info:
                    extra["detector_features"] = ",".join(info["detector"].table.feature)
                    extra["spall_level"] = info["detector"].level
        elif minutes is None:
            _, p = _fit_predict(model, train, test, feats, label)
        else:
            mtr = minutes.merge(train[["exp", "run"]], on=["exp", "run"])
            mte = minutes.merge(test[["exp", "run"]], on=["exp", "run"])
            mdl = make_model(model, feature_signs(mtr, feats, minute_label) if model == "gbm" else None, feats)
            mdl.fit(mtr[feats].values, mtr[minute_label].values)
            mte = mte.assign(p=np.ravel(mdl.predict(mte[feats].values)))
            p = test[["exp", "run"]].merge(mte.groupby(["exp", "run"]).p.median().reset_index(),
                                           on=["exp", "run"], how="left").p.values
        rows.append(test[["exp", "run", "hours", label]].assign(model=model, fold=fold, pred_raw=p,
                                                               features=",".join(feats), **extra))
    pred = pd.concat(rows, ignore_index=True).sort_values(["exp", "run"])
    pred["pred"] = pred.groupby(["model", "exp"]).pred_raw.cummax()
    pred["scheme"] = scheme
    return pred.reset_index(drop=True)


def minute_window(minutes: pd.DataFrame, min_steady: int = MIN_STEADY) -> pd.DataFrame:
    """The minutes run_features summarises: steady minutes, or the second half for short runs."""
    out = []
    for _, g in minutes.groupby(["exp", "run"]):
        use = g[g.steady]
        if len(use) < min_steady:
            use = g[g.run_hours >= g.run_hours.max() / 2]
        out.append(use)
    return pd.concat(out, ignore_index=True)


def normalise_minutes(minutes: pd.DataFrame, runs: pd.DataFrame, cols) -> pd.DataFrame:
    """Divide every minute by the gear's first-run median (the same reference as the run table)."""
    ref = runs.sort_values(["exp", "run"]).groupby("exp")[cols].first()
    out = minutes.copy()
    for c in cols:
        out[c + "__ref"] = out[c] / out.exp.map(ref[c])
    return out


def metrics(pred: pd.DataFrame, col="pred", label=LABEL) -> pd.Series:
    return _metrics(pred, col, label)


def paired_comparison(a: pd.DataFrame, b: pd.DataFrame, col="pred", label=LABEL, label_b=None,
                      scale_a=1.0, scale_b=1.0, n_boot=5000, seed=0) -> dict:
    """Compare two prediction sets on the same held-out runs (matched on exp, run).

    Returns the MAE of each, delta = MAE_b - MAE_a and the change in percent of MAE_a, each with a
    95 % bootstrap interval over runs, and the Wilcoxon signed-rank p-value of the paired absolute
    errors. Negative delta = b is better. label_b / scale_a / scale_b allow comparing different
    targets on a common scale (errors divided by the scale, e.g. the constant model's MAE)."""
    from scipy.stats import wilcoxon
    k = ["exp", "run"]
    label_b = label_b or label
    A = a[k + [label, col]].rename(columns={label: "ya", col: "pa"})
    B = b[k + [label_b, col]].rename(columns={label_b: "yb", col: "pb"})
    m = A.merge(B, on=k)
    ea = np.abs(m.pa - m.ya).values / scale_a
    eb = np.abs(m.pb - m.yb).values / scale_b
    idx = np.random.default_rng(seed).integers(0, len(m), (n_boot, len(m)))
    ma, mb = ea[idx].mean(axis=1), eb[idx].mean(axis=1)
    diff = eb - ea
    p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    return dict(n=len(m), MAE_a=ea.mean(), MAE_b=eb.mean(), delta=eb.mean() - ea.mean(),
                ci_low=np.percentile(mb - ma, 2.5), ci_high=np.percentile(mb - ma, 97.5),
                pct=100 * (eb.mean() / ea.mean() - 1), pct_low=np.percentile(100 * (mb / ma - 1), 2.5),
                pct_high=np.percentile(100 * (mb / ma - 1), 97.5), p_wilcoxon=p)


def bootstrap_mae(pred: pd.DataFrame, col="pred", label=LABEL, n_boot=5000, seed=0):
    """MAE with a 95 % bootstrap interval over runs."""
    e = np.abs(pred[col] - pred[label]).values
    idx = np.random.default_rng(seed).integers(0, len(e), (n_boot, len(e)))
    b = e[idx].mean(axis=1)
    return e.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


# ----------------------------------------------------------------------------- challenge metric
def challenge_metrics(pred: pd.DataFrame, col="pred", label=LABEL) -> pd.Series:
    """MSE (the PHM 2026 Data Challenge leaderboard metric, here against our own image label, in the
    squared unit of `label`), RMSE, MAE, Spearman, and the MSE split into the last run of each
    gear (the spall run) and all earlier runs."""
    e = (pred[col] - pred[label]).values
    last = (pred.groupby("exp").run.transform("max") == pred.run).values
    rho = spearmanr(pred[col], pred[label]).statistic if pred[col].nunique() > 1 else np.nan
    return pd.Series({"MSE": np.mean(e ** 2), "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)),
                      "Spearman": rho, "MSE_last_run": np.mean(e[last] ** 2) if last.any() else np.nan,
                      "MSE_earlier_runs": np.mean(e[~last] ** 2) if (~last).any() else np.nan, "n": len(e)})


def bootstrap_mse(pred: pd.DataFrame, col="pred", label=LABEL, n_boot=5000, seed=0):
    """MSE with a 95 % bootstrap interval over runs."""
    e = ((pred[col] - pred[label]).values) ** 2
    idx = np.random.default_rng(seed).integers(0, len(e), (n_boot, len(e)))
    b = e[idx].mean(axis=1)
    return e.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
