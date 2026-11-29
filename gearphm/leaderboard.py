"""What the leaderboard scores say about the organisers' damage values.

The leaderboard returns one number per uploaded file: the mean squared error against the organisers'
values, which stay hidden. Every scored file is one equation on those values. Together with two plain
assumptions (values are not negative, and they do not go down inside a gear) the equations leave a set
of possible curves. This module searches that set.

    Upload(values, score, tol)             one scored file
    consistent_curves(uploads, groups)     sample of curves that fit all scores: the lowest and the
                                           highest possible value of every run
    score_range(z, uploads, groups)        lowest and highest score a new file z can get
    part_range(z, rows, uploads, groups)   the same for the part of the score that comes from some rows

The search is numerical (SLSQP from many starting points on a non-convex set), so a range can be a
little narrower than the true one; it is never wider.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize


class Upload(NamedTuple):
    values: np.ndarray      # the uploaded predictions, in file order
    score: float            # leaderboard score of that file
    tol: float              # half of the last printed digit (3.573 -> 0.0005)


def _constraints(uploads, groups, monotone):
    n = len(uploads[0].values); cons = []
    for u in uploads:
        x = np.asarray(u.values, float)
        cons.append({"type": "ineq", "fun": lambda y, x=x, u=u: n * (u.score + u.tol) - ((x - y) ** 2).sum()})
        cons.append({"type": "ineq", "fun": lambda y, x=x, u=u: ((x - y) ** 2).sum() - n * (u.score - u.tol)})
    if monotone:
        for g in groups:
            for i, j in zip(g[:-1], g[1:]):
                cons.append({"type": "ineq", "fun": lambda y, i=i, j=j: y[j] - y[i]})
    return n, cons


def _solve(f, n, cons, groups, seeds, starts, rng, monotone=True):
    """Lowest value of f over the curves that fit; (value, curve) or (inf, None) when no start converged."""
    best, arg = np.inf, None
    for t in range(starts):
        if seeds is not None and len(seeds) and t % 2:
            y0 = np.abs(seeds[rng.integers(len(seeds))] + rng.normal(0, 0.5, n))
        else:
            y0 = np.abs(rng.normal(1.5, 3, n))
            if monotone:
                for g in groups: y0[g] = np.sort(y0[g])
        r = minimize(f, y0, bounds=[(0, None)] * n, constraints=cons, method="SLSQP", options={"maxiter": 500, "ftol": 1e-10})
        if max([0.0] + [-c["fun"](r.x) for c in cons]) < 1e-4 and r.fun < best:
            best, arg = r.fun, r.x
    return best, arg


def consistent_curves(uploads, groups, monotone: bool = True, starts: int = 12, seed: int = 0) -> np.ndarray:
    """Curves (rows) that fit every scored upload: for each run the curve with the lowest and the curve
    with the highest value of that run. `groups` = list of row-index lists, one per gear, in time order."""
    rng = np.random.default_rng(seed)
    n, cons = _constraints(uploads, groups, monotone)
    out = []
    for i in range(n):
        for sign in (1.0, -1.0):
            _, y = _solve(lambda y: sign * y[i], n, cons, groups, np.array(out) if out else None, starts, rng, monotone)
            if y is not None: out.append(y)
    return np.array(out)


def part_range(z, rows, uploads, groups, curves=None, monotone: bool = True, starts: int = 40, seed: int = 0) -> tuple:
    """Lowest and highest value of sum((z - y)^2 over `rows`) / n over the curves y that fit the scores."""
    rng = np.random.default_rng(seed)
    n, cons = _constraints(uploads, groups, monotone)
    z = np.asarray(z, float); rows = list(rows)
    f = lambda y: ((z[rows] - y[rows]) ** 2).sum() / n
    lo, _ = _solve(f, n, cons, groups, curves, starts, rng, monotone)
    hi, _ = _solve(lambda y: -f(y), n, cons, groups, curves, starts, rng, monotone)
    return lo, -hi


def score_range(z, uploads, groups, curves=None, monotone: bool = True, starts: int = 40, seed: int = 0) -> tuple:
    """Lowest and highest leaderboard score the file z can get, given the scores of the earlier uploads."""
    return part_range(z, range(len(z)), uploads, groups, curves, monotone, starts, seed)
