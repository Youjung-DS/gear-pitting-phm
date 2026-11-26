"""Condition-indicator selection for the run-level damage regression.

Every selector takes the *training* runs only, so it can be called inside each CV fold.

    CANDIDATES                    26 organiser CIs + 2 accelerometer RMS + ICM2 particle count
    prepare(runs)                 add the ratio-to-first-run columns (<name>__ref)
    quality(runs, cands)          missing share and within-gear variability per candidate
    relevance(df, feats, label)   within-gear Spearman with the label, mean, sign agreement
    redundancy(df, feats)         pooled |Spearman| between candidates
    filter_select(df, ...)        relevance -> sign agreement -> redundancy pruning -> top k
    forward_select(df, ...)       greedy wrapper, inner leave-one-experiment-out MAE
    selector(name, **kw)          callable for models.cv_predict

Statistical relevance and further selection methods (used with the engineered features)
    relevance_test(df, feats)     within-gear Spearman + permutation p-value + FDR, also with
                                  operating hours partialled out
    select_statistical / select_rfe / select_lasso / select_mrmr / select_mi / select_median_rule
    METHODS, method(name)         registry of selection methods, each cached per training set
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import CI_CHANNELS
from . import models as M

CANDIDATES = CI_CHANNELS + ["Accel1 RMS", "Accel2 RMS", "icm2_total"]
CONTEXT = ["PAU Torque", "Temperature"]
LABEL = M.LABEL


def ref(cols):
    return [c + "__ref" for c in cols]


def prepare(runs: pd.DataFrame, cands=CANDIDATES) -> pd.DataFrame:
    """Ratio of each candidate to the gear's first run (removes gear-to-gear offsets)."""
    return M.normalise_to_first_run(runs, [c for c in cands if c in runs.columns])


def quality(runs: pd.DataFrame, cands=CANDIDATES) -> pd.DataFrame:
    """Share of runs without a value and the median within-gear coefficient of variation."""
    rows = {}
    for c in cands:
        cv = runs.groupby("exp")[c].agg(lambda s: s.std() / abs(s.mean()) if s.mean() else np.nan)
        rows[c] = {"missing_runs_pct": 100 * runs[c].isna().mean(), "within_gear_cv": cv.median()}
    return pd.DataFrame(rows).T


def relevance(df: pd.DataFrame, feats, label=LABEL) -> pd.DataFrame:
    """Within-gear Spearman of every feature with the label (one column per experiment), the mean,
    the number of gears that share the sign of the mean, and the smallest |rho|."""
    exps = sorted(df.exp.unique())
    R = pd.DataFrame({e: {f: (spearmanr(g[f], g[label]).statistic if g[f].nunique() > 1 else np.nan)
                          for f in feats} for e, g in df.groupby("exp")})[exps]
    out = R.copy()
    out["mean"] = R.mean(axis=1)
    out["agree"] = (np.sign(R).eq(np.sign(out["mean"]), axis=0)).sum(axis=1)
    out["n_gears"] = R.notna().sum(axis=1)
    out["min_abs"] = R.abs().min(axis=1)
    return out


def redundancy(df: pd.DataFrame, feats) -> pd.DataFrame:
    return df[list(feats)].corr(method="spearman").abs()


def filter_select(df: pd.DataFrame, cands=None, label=LABEL, k: int = 5, min_rho: float = 0.3,
                  max_corr: float = 0.85) -> list:
    """Filter selection on the training gears:
    1. same sign of the within-gear Spearman in every training gear,
    2. |mean rho| >= min_rho,
    3. walk down by |mean rho|; drop a feature whose pooled |rho| with an already kept one > max_corr,
    4. keep at most k. Falls back to the single most relevant feature if nothing passes."""
    cands = cands or ref(CANDIDATES)
    cands = [c for c in cands if c in df.columns and df[c].notna().mean() > 0.8]
    rel = relevance(df, cands, label)
    ok = rel[(rel.agree == rel.n_gears) & (rel["mean"].abs() >= min_rho)]
    order = ok["mean"].abs().sort_values(ascending=False).index.tolist()
    if not order:
        return [rel["mean"].abs().idxmax()]
    C = redundancy(df, order)
    keep = []
    for f in order:
        if all(C.loc[f, g] <= max_corr for g in keep):
            keep.append(f)
        if len(keep) == k:
            break
    return keep


def _inner_mae(df, feats, model, label):
    errs = []
    for e in df.exp.unique():
        tr, te = df[df.exp != e], df[df.exp == e]
        _, p = M._fit_predict(model, tr, te, feats, label)
        errs.append(np.abs(p - te[label].values))
    return np.mean(np.concatenate(errs))


def forward_select(df: pd.DataFrame, cands=None, label=LABEL, model: str = "ridge", k_max: int = 5,
                   tol: float = 0.02) -> list:
    """Greedy forward selection: add the candidate that lowers the inner leave-one-experiment-out
    MAE most; stop when the gain is below `tol` (percentage points) or k_max is reached."""
    cands = cands or ref(CANDIDATES)
    cands = [c for c in cands if c in df.columns and df[c].notna().mean() > 0.8]
    chosen, best = [], np.inf
    while len(chosen) < k_max:
        scores = {c: _inner_mae(df, chosen + [c], model, label) for c in cands if c not in chosen}
        c, s = min(scores.items(), key=lambda kv: kv[1])
        if s > best - tol:
            break
        chosen.append(c); best = s
    return chosen or [min(cands, key=lambda c: _inner_mae(df, [c], model, label))]


def selector(name: str, context: bool = False, cands=None, **kw):
    """Feature-set rule for models.cv_predict: 'all', 'filter', 'forward' (+ optional context)."""
    extra = CONTEXT if context else []

    def f(train):
        if name == "all":
            base = [c for c in (cands or ref(CANDIDATES)) if c in train.columns]
        elif name == "filter":
            base = filter_select(train, cands, **kw)
        elif name == "forward":
            base = forward_select(train, cands, **kw)
        else:
            raise ValueError(name)
        return base + extra
    f.__name__ = name + ("+context" if context else "")
    return f


# ----------------------------------------------------------------------------- statistical relevance
def _zrank(X: np.ndarray) -> np.ndarray:
    """Column-wise ranks, centred and scaled; constant columns become 0."""
    R = pd.DataFrame(X).rank().values
    R = R - R.mean(axis=0)
    sd = R.std(axis=0)
    sd[sd < 1e-12] = np.inf
    return R / sd


def _resid(Z: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Remove the linear effect of h (already centred / scaled) from each column and re-scale."""
    R = Z - np.outer(h, h @ Z / len(h))
    sd = R.std(axis=0)
    sd[sd < 1e-9] = np.inf
    return R / sd


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1.0)
    return out


def relevance_test(df: pd.DataFrame, feats, label=LABEL, n_perm: int = 2000, control: str = "hours",
                   seed: int = 0) -> pd.DataFrame:
    """Is a feature related to the label inside each gear?

    Statistic: Spearman rank correlation computed inside every gear, averaged over the gears.
    p: permutation test, the label values are shuffled inside each gear (n_perm times) and the
       statistic recomputed; p = share of shuffles at least as extreme. q: Benjamini-Hochberg FDR.
    rho_partial / p_partial: the same after the linear rank effect of `control` (operating hours)
       is removed from both feature and label inside each gear. The label is a running maximum, so
       it rises with time in every gear and any feature that drifts with time correlates with it;
       the partial correlation asks whether the feature explains more than the passage of time.
    Columns: one rho per gear, rho (mean), agree (gears sharing the sign of the mean), n_gears,
    p, q, rho_partial, p_partial, q_partial."""
    feats = list(feats)
    rng = np.random.default_rng(seed)
    X = df[feats].astype(float)
    X = X.fillna(X.median())
    per, parts = {}, []
    for e, g in df.groupby("exp"):
        Zx = _zrank(X.loc[g.index].values)
        zy = _zrank(g[[label]].values)[:, 0]
        zh = _zrank(g[[control]].values)[:, 0]
        per[e] = Zx.T @ zy / len(g)
        parts.append((Zx, zy, _resid(Zx, zh), _resid(zy[:, None], zh)[:, 0]))
    R = pd.DataFrame(per, index=feats)
    obs = R.mean(axis=1).values
    obs_p = np.mean([Zr.T @ yr / len(yr) for _, _, Zr, yr in parts], axis=0)
    null = np.zeros((n_perm, len(feats))); null_p = np.zeros((n_perm, len(feats)))
    for Zx, zy, Zr, yr in parts:
        idx = np.array([rng.permutation(len(zy)) for _ in range(n_perm)])
        null += zy[idx] @ Zx / len(zy)
        null_p += yr[idx] @ Zr / len(zy)
    null /= len(parts); null_p /= len(parts)
    out = R.copy()
    out["rho"] = obs
    out["agree"] = (np.sign(R).eq(np.sign(out["rho"]), axis=0) & (R.abs() > 1e-12)).sum(axis=1)
    out["n_gears"] = len(parts)
    out["p"] = (1 + (np.abs(null) >= np.abs(obs) - 1e-12).sum(axis=0)) / (n_perm + 1)
    out["q"] = bh_fdr(out["p"].values)
    out["rho_partial"] = obs_p
    out["p_partial"] = (1 + (np.abs(null_p) >= np.abs(obs_p) - 1e-12).sum(axis=0)) / (n_perm + 1)
    out["q_partial"] = bh_fdr(out["p_partial"].values)
    return out


def _usable(df, cands):
    return [c for c in cands if c in df.columns and df[c].notna().mean() > 0.8 and df[c].nunique() > 2]


def prune_redundant(df: pd.DataFrame, ordered, max_corr: float = 0.9, k: int | None = None) -> list:
    """Walk down `ordered` (most relevant first); keep a feature unless its pooled |Spearman| with
    one already kept is above max_corr."""
    if not len(ordered):
        return []
    C = redundancy(df, ordered)
    keep = []
    for f in ordered:
        if all(C.loc[f, g] <= max_corr for g in keep):
            keep.append(f)
        if k and len(keep) == k:
            break
    return keep


def select_statistical(df, cands, label=LABEL, alpha=0.05, max_corr=0.9, k=8, n_perm=1000, **_) -> list:
    """Statistical filter: permutation p <= alpha and the same sign in every training gear, then
    redundancy pruning, at most k. Falls back to the three most correlated features."""
    cands = _usable(df, cands)
    rt = relevance_test(df, cands, label, n_perm=n_perm)
    ok = rt[(rt.p <= alpha) & (rt.agree == rt.n_gears)]
    order = ok.rho.abs().sort_values(ascending=False).index.tolist()
    sel = prune_redundant(df, order, max_corr, k)
    if len(sel) < 2:
        sel = prune_redundant(df, rt.rho.abs().sort_values(ascending=False).index.tolist()[:30], max_corr, 3)
    return sel


def _inner_mse(df, feats, model, label):
    errs = []
    for e in df.exp.unique():
        tr, te = df[df.exp != e], df[df.exp == e]
        _, pr = M._fit_predict(model, tr, te, feats, label)
        errs.append((pr - te[label].values) ** 2)
    return float(np.mean(np.concatenate(errs)))


def rfe_curve(df, pool, label=LABEL, n_estimators=300, seed=0) -> pd.DataFrame:
    """Recursive feature elimination with a random forest: drop the least important feature, one
    at a time; after every step score the remaining set by the inner leave-one-experiment-out MSE."""
    from sklearn.ensemble import RandomForestRegressor
    feats, rows = list(pool), []
    while feats:
        rf = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=3, max_features=0.5,
                                   random_state=seed, n_jobs=-1).fit(df[feats].values, df[label].values)
        rows.append(dict(n=len(feats), mse=_inner_mse(df, feats, "rf", label), features=list(feats)))
        feats.pop(int(np.argmin(rf.feature_importances_)))
    return pd.DataFrame(rows)


def select_rfe(df, cands, label=LABEL, pool_k=12, tol=0.05, **kw) -> list:
    """Three stages, as in Sendlbeck et al. (2021): statistical relevance filter -> redundancy
    removal -> recursive feature elimination with cross-validated error. The smallest set whose
    inner MSE is within `tol` (5 %) of the best is kept."""
    pool = select_statistical(df, cands, label, k=pool_k, **kw)
    if len(pool) <= 2:
        return pool
    cur = rfe_curve(df, pool, label)
    best = cur.mse.min()
    return cur[cur.mse <= best * (1 + tol)].sort_values("n").iloc[0].features


def select_lasso(df, cands, label=LABEL, k=8, **_) -> list:
    """Embedded selection: features with a non-zero Lasso coefficient (penalty chosen by
    leave-one-experiment-out inside the training gears), at most k by |coefficient|."""
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.preprocessing import StandardScaler
    cands = _usable(df, cands)
    X = StandardScaler().fit_transform(df[cands].fillna(df[cands].median()).values)
    y = df[label].values
    if np.nanmax(np.abs(y)) <= 1.5:
        y = 100 * y                 # the penalty grid below is in percentage points; a 0-1 label is rescaled for the fit only
    cv = list(LeaveOneGroupOut().split(X, y, df.exp.values))
    m = LassoCV(alphas=np.logspace(-1.5, 1.2, 40), cv=cv, max_iter=100_000).fit(X, y)
    coef = pd.Series(np.abs(m.coef_), index=cands)
    sel = coef[coef > 1e-8].sort_values(ascending=False).index.tolist()[:k]
    return sel or [relevance(df, cands, label)["mean"].abs().idxmax()]


def select_mrmr(df, cands, label=LABEL, k=5, **_) -> list:
    """Minimum redundancy, maximum relevance: greedily add the feature with the largest
    (|within-gear Spearman with the label| - mean |Spearman| with the features already chosen)."""
    cands = _usable(df, cands)
    rel = relevance(df, cands, label)["mean"].abs().fillna(0)
    top = rel.sort_values(ascending=False).index.tolist()[:60]
    C = redundancy(df, top).fillna(0)
    sel = [top[0]]
    while len(sel) < k:
        score = {f: rel[f] - C.loc[f, sel].mean() for f in top if f not in sel}
        sel.append(max(score, key=score.get))
    return sel


def select_mi(df, cands, label=LABEL, k=5, max_corr=0.9, **_) -> list:
    """Mutual information (non-linear dependence, pooled over the training runs), then redundancy
    pruning, top k."""
    from sklearn.feature_selection import mutual_info_regression
    cands = _usable(df, cands)
    X = df[cands].fillna(df[cands].median()).values
    mi = pd.Series(mutual_info_regression(X, df[label].values, n_neighbors=3, random_state=0), index=cands)
    return prune_redundant(df, mi.sort_values(ascending=False).index.tolist()[:40], max_corr, k)


def select_median_rule(df, cands, label=LABEL, **_) -> list:
    """The earlier rule on run medians only (same sign in every gear, |mean rho| >= 0.3, <= 5)."""
    return filter_select(df, [c for c in cands if c.endswith("__med")], label, k=5, min_rho=0.3, max_corr=0.85)


def select_all(df, cands, label=LABEL, **_) -> list:
    return _usable(df, cands)


def select_physics(df, cands, label=LABEL, **_) -> list:
    """Fixed set from the challenge winner (Kato et al. 2026): ALR for advanced damage and the
    accumulated rms-e_op for early damage. Not chosen from this data."""
    return ["ALR__med", "rms-e_op__cumex"]


METHODS = {
    "all": ("All features (no selection)", select_all),
    "median_rule": ("Run medians, sign rule (earlier analysis)", select_median_rule),
    "statistical": ("Statistical filter + redundancy", select_statistical),
    "rfe": ("Statistical filter + redundancy + RFE", select_rfe),
    "lasso": ("Lasso (embedded)", select_lasso),
    "mrmr": ("mRMR", select_mrmr),
    "mi": ("Mutual information", select_mi),
    "physics": ("Literature set: ALR + accumulated rms-e_op", select_physics),
}


def method(name: str, cands, label=LABEL):
    """Selection method as a callable for models.cv_predict. Results are cached per training set,
    so the same fold is not re-selected for every algorithm."""
    fn = METHODS[name][1]
    cache = {}

    def f(train):
        key = (tuple(sorted(train.exp.unique())), len(train))
        if key not in cache:
            cache[key] = list(fn(train, cands, label))
        return cache[key]
    f.__name__ = name
    f.cache = cache
    return f
