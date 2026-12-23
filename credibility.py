"""EWMA and variance-based credibility in daily simple-return units."""

import numpy as np
import pandas as pd


def weights(n, half):
    if n < 2 or not np.isfinite(half) or half <= 0:
        raise ValueError("Insufficient history or invalid half-life.")
    w = np.exp2(-np.arange(n - 1, -1, -1) / half)
    return w / w.sum()


MODES = {
    "Traditional": (False, False),
    "EWMA only": (True, False),
    "Bühlmann only": (False, True),
    "EWMA + Bühlmann": (True, True),
}


def estimate(
    adj,
    half=252,
    prior=0.07,
    spread=0.10,
    overrides=None,
    mode="EWMA + Bühlmann",
    shared_only=False,
    selection=None,
):
    decay, shrink = MODES[mode]
    if shrink and not (
        -1 < prior and spread > 0 and np.isfinite([prior, spread]).all()
    ):
        raise ValueError("Check the prior and spread.")
    if (adj <= 0).any().any() or np.isinf(adj.values).any():
        raise ValueError("Invalid adjusted prices.")
    # Drop returns crossing missing observations, avoiding multi-day jumps.
    returns = adj.pct_change(fill_method=None)
    shared = (
        returns.dropna().values
        if selection is None
        else selection[1].loc[:, adj.columns].values
    )
    if len(shared) < 60:
        raise ValueError("Need 60 shared daily returns for portfolio risk.")
    if shared_only and selection is None:
        returns = returns.dropna()
    w = weights(len(shared), half) if decay else np.full(len(shared), 1 / len(shared))
    centered = shared - w @ shared
    cov = 252 * (centered.T * w) @ centered / (1 - w @ w)
    mu, rows = [], []
    for symbol in adj:
        x = returns[symbol].dropna().values
        if selection is not None:
            x = x[-selection[0][symbol] :]
        h = (overrides or {}).get(symbol, half)
        a = weights(len(x), h) if decay else np.full(len(x), 1 / len(x))
        n = 1 / (a @ a)
        mean = a @ x
        var = a @ ((x - mean) ** 2) / (1 - a @ a)
        # Annual drift variance maps to daily mean variance by dividing by 252².
        k = var / (spread / 252) ** 2 if shrink else 0
        z = n / (n + k)
        annual = z * 252 * mean + (1 - z) * prior if shrink else 252 * mean
        mu.append(annual)
        rows.append([symbol, len(x), h if decay else None, n, z, 252 * mean, annual])
    return (
        np.array(mu),
        cov,
        pd.DataFrame(
            rows,
            columns=[
                "Ticker",
                "Days",
                "Half-life",
                "Effective days",
                "Credibility",
                "Raw return",
                "Adjusted return",
            ],
        ),
    )
