"""Fully invested portfolios with per-position bounds and analytical gradients."""

import numpy as np
from scipy.optimize import minimize


def bounds_for(n, short, cap):
    if not 0 < cap <= 1 or n * cap < 1 - 1e-10:
        raise ValueError(
            "This position limit needs more investments. Add candidates or raise the limit."
        )
    return [(-cap if short else 0.0, cap)] * n


def solve(mu, cov, bounds, start, target=None, rf=None):
    one = np.ones(len(mu))
    cons = [dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: one)]
    if target is not None:
        cons.append(dict(type="ineq", fun=lambda w: w @ mu - target, jac=lambda w: mu))

    def obj(w):
        c = cov @ w
        var = w @ c
        if rf is None:
            return var, 2 * c
        sd = np.sqrt(max(var, 1e-16))
        return -(w @ mu - rf) / sd, -mu / sd + (w @ mu - rf) * c / sd**3

    res = minimize(
        obj,
        start,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-10, "maxiter": 200},
    )
    w = res.x
    if (
        not res.success
        or not np.isfinite(w).all()
        or abs(w.sum() - 1) > 1e-7
        or (target is not None and w @ mu < target - 1e-7)
        or any(x < lo - 1e-8 or x > hi + 1e-8 for x, (lo, hi) in zip(w, bounds))
    ):
        return None
    return w, float(w @ mu), np.sqrt(max(float(w @ cov @ w), 0.0))


def efficient_frontier(mu, cov, n_points=50, allow_short=False, cap=1.0):
    mu = np.asarray(mu)
    cov = np.asarray(cov)
    n = len(mu)
    bounds = bounds_for(n, allow_short, cap)
    w = np.full(n, 1 / n)
    first = solve(mu, cov, bounds, w)
    if first is None:
        return []
    w, low, vol = first
    points = [{"target": low, "return": low, "weights": w, "vol": vol}]
    # Greedily fill the largest means to obtain the true feasible upper bound.
    best = np.full(n, bounds[0][0], dtype=float)
    remaining = 1 - best.sum()
    for i in np.argsort(-mu):
        delta = min(remaining, cap - best[i])
        best[i] += delta
        remaining -= delta
        if remaining <= 1e-12:
            break
    high = float(best @ mu)
    if high - low < 1e-9:
        return points
    for target in np.linspace(low, high, n_points)[1:]:
        mix = np.clip((target - w @ mu) / max(high - w @ mu, 1e-12), 0, 1)
        result = solve(mu, cov, bounds, (1 - mix) * w + mix * best, target=target)
        if result is not None:
            w, ret, vol = result
            points.append(
                {"target": float(target), "return": ret, "vol": vol, "weights": w}
            )
    return points


def max_sharpe(mu, cov, rf, allow_short=False, cap=1.0, frontier=None):
    mu = np.asarray(mu)
    cov = np.asarray(cov)
    bounds = bounds_for(len(mu), allow_short, cap)
    if frontier is None:
        frontier = efficient_frontier(mu, cov, 25, allow_short, cap)
    positive = [p for p in frontier if p["vol"] > 1e-10 and p["return"] > rf]
    if not positive:
        return None
    p = max(positive, key=lambda p: (p["return"] - rf) / p["vol"])
    solved = solve(mu, cov, bounds, p["weights"], rf=rf)
    best = (p["weights"], p["return"], p["vol"], (p["return"] - rf) / p["vol"])
    if solved:
        w, r, v = solved
        if v > 1e-10 and (r - rf) / v > best[3]:
            return w, r, v, (r - rf) / v
    return best
