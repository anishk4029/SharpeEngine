"""Calculation helpers shared across the SharpeEngine dashboard."""

import re
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from metrics import compute_metrics, portfolio_stats
from optimizer import efficient_frontier


def validate(records, allow_candidates=False, minimum=2):
    if not isinstance(records, list) or not minimum <= len(records) <= 100:
        raise ValueError(f"Include {minimum}–100 distinct stocks or ETFs.")
    positions = {}
    for r in records:
        if not isinstance(r, dict):
            raise ValueError("Invalid holding.")
        ticker = str(r.get("symbol") or "").strip().upper().replace(".", "-")
        if not re.fullmatch(r"[A-Z]{1,6}(-[A-Z])?", ticker) or ticker in positions:
            raise ValueError("Check for missing, invalid or repeated symbols.")
        q, v = r.get("shares"), r.get("equity")
        price = r.get("price")
        if price is not None and (
            type(price) not in (float, int) or not 0 < price < 1e15
        ):
            raise ValueError(f"Check the price per share for {ticker}.")
        for x in (q, v):
            if allow_candidates and q is None and x == 0 and type(x) in (float, int):
                continue
            if x is not None and (type(x) not in (float, int) or not 0 < x < 1e15):
                raise ValueError(f"Check positive shares or equity for {ticker}.")
        if q is None and v is None:
            raise ValueError(f"Enter shares or equity for {ticker}.")
        positions[ticker] = (q, v)
    if not any(q or v for q, v in positions.values()):
        raise ValueError("Enter a positive holding before adding candidates.")
    return positions


@st.cache_data(ttl=300, max_entries=16, show_spinner=False)
def prices(symbols, years):
    df = yf.download(
        list(symbols),
        period=f"{years}y",
        auto_adjust=False,
        progress=False,
        group_by="column",
        timeout=12,
    )
    if df.empty or "Close" not in df or "Adj Close" not in df:
        raise ValueError("No complete market data. Check the symbols and retry.")
    return align_prices(df, symbols)


def align_prices(df, symbols):
    """Use a single valuation date. Never fill gaps or discard a holding."""
    df = df.sort_index()
    close = df["Close"].reindex(columns=list(symbols))
    adj = df["Adj Close"].reindex(columns=list(symbols))
    # Yahoo may append an empty row for an unfinished session. Strip only
    # the trailing placeholders. A gap inside the history must break returns.
    observed = close.notna().any(axis=1) | adj.notna().any(axis=1)
    if not observed.any():
        raise ValueError(
            "No closing prices were returned. Retry the market data request."
        )
    latest = observed[observed].index[-1]
    complete = close.gt(0) & adj.gt(0) & np.isfinite(close) & np.isfinite(adj)
    date = latest
    missing = complete.columns[~complete.loc[latest]].tolist()
    if missing:
        # Permit a one-session publication delay, never an arbitrary rollback.
        previous = df.index[df.index < latest]
        if (
            not len(previous)
            or latest - previous[-1] > pd.Timedelta(days=4)
            or not complete.loc[previous[-1]].all()
        ):
            raise ValueError(
                f"Missing closing or adjusted prices for {', '.join(missing)} "
                f"on {latest:%Y-%m-%d}. Retry prices or check the symbols."
            )
        date = previous[-1]
    adj = adj.loc[:date].copy()
    close = close.loc[:date].copy()
    if date != df.index[-1]:
        reason = (
            "Missing prices for " + ", ".join(missing) + f" on {latest:%Y-%m-%d}"
            if missing
            else f"No quotes in the final row dated {df.index[-1]:%Y-%m-%d}"
        )
        close.attrs["date_notice"] = (
            f"{reason}. Historical data ends on {date:%Y-%m-%d}."
        )
    return adj, close


def current_quotes(positions, records, imported, scanned):
    """Resolve current quotes separately from all historical data."""
    originals = {
        r["symbol"].strip().upper().replace(".", "-"): r
        for r in imported
        if isinstance(r.get("symbol"), str)
    }
    quotes, sources = {}, {}
    for ticker, row in zip(positions, records, strict=True):
        original = originals.get(ticker, {})
        price = row.get("price")
        q, v = positions[ticker]
        if price is not None:
            source = (
                "Robinhood"
                if scanned
                and original.get("source") == "Robinhood"
                and original.get("price") == price
                else "Manual"
            )
        elif (
            scanned
            and original.get("source") == "Robinhood implied"
            and q
            and v
            and q == original.get("shares")
            and v == original.get("equity")
        ):
            price = v / q
            source = "Robinhood equity ÷ shares"
        else:
            source = "Yahoo close"
        if price is not None:
            if not 0 < price < 1e15:
                raise ValueError(f"Check the price per share for {ticker}.")
            quotes[ticker] = price
        sources[ticker] = source
    return quotes, sources


def valuation_prices(close, quotes):
    # Copy before applying any account-specific data. Historical frames stay untouched.
    spot = close.iloc[-1].astype(float).copy()
    for ticker, quote in quotes.items():
        spot.loc[ticker] = float(quote)
    return spot


@st.cache_data(max_entries=32, ttl=300, show_spinner=False)
def model_frontier(mu, cov, resolution, short, cap):
    # Only market estimates and model constraints are cached, never quantities.
    return efficient_frontier(mu, cov, n_points=resolution, allow_short=short, cap=cap)


def preview(
    positions,
    adj,
    close,
    nearest,
    model=None,
    *,
    valuation=None,
    rf=0.0,
    resolution=100,
    cap=1.0,
    short=False,
    sell=True,
):
    symbols = list(positions)
    history = adj.reindex(columns=symbols)
    spot = (close.iloc[-1] if valuation is None else valuation).reindex(symbols)
    bad = [
        s
        for s in symbols
        if not np.isfinite(spot[s])
        or spot[s] <= 0
        or history[s].count() < 61
        or history[s].last_valid_index() != close.index[-1]
    ]
    if bad:
        raise ValueError("Missing, short or stale data for " + ", ".join(bad))
    history = history.dropna()
    if (
        len(history) < 61
        or not np.isfinite(history.values).all()
        or (history <= 0).any().any()
    ):
        raise ValueError("At least 61 shared, valid closing prices are required.")
    qty = np.array(
        [q if q is not None else v / spot[t] for t, (q, v) in positions.items()]
    )
    value = qty * spot.to_numpy()
    total = value.sum()
    if model is None:
        metrics = compute_metrics(history)
        mu, cov = metrics["mu"].values, metrics["cov"].values
    else:
        mu, cov = model
    current = portfolio_stats(value / total, mu, cov, rf)
    points = model_frontier(mu, cov, resolution, short, cap)
    valid = [
        p
        for p in points
        if np.isfinite([p["return"], p["vol"], *p["weights"]]).all()
        and abs(sum(p["weights"]) - 1) < 1e-6
        and (short or min(p["weights"]) >= -1e-8)
    ]
    if not valid:
        raise ValueError("No feasible frontier. Try another lookback.")
    feasible = [
        p for p in valid if sell or np.all((value == 0) | (p["weights"] > 1e-8))
    ]
    target = nearest(feasible, current["return"], current["vol"]) if feasible else None
    table = trade_table(symbols, qty, spot, target, short, sell)
    return table, total, current, target, history.index[0], history.index[-1], valid


def trade_table(symbols, qty, spot, target, short=False, sell=True):
    if target is None:
        return None
    w = np.array(target["weights"], dtype=float)
    value = qty * spot.to_numpy()
    total = value.sum()
    if not short:
        w = np.maximum(w, 0)
    w /= w.sum()
    budget = total
    if not sell:
        held = value > 0
        if (w[held] <= 1e-8).any() or (w < 0).any():
            return None
        budget = max(total, np.max(value[held] / w[held]))
    delta = budget * w - value
    side = np.where(abs(delta) < 0.005, "Hold", np.where(delta > 0, "Buy", "Sell"))
    delta[side == "Hold"] = 0
    table = pd.DataFrame(
        {
            "Action": side,
            "Ticker": symbols,
            "Position": np.where(
                value == 0,
                np.where(
                    side == "Hold",
                    "Candidate",
                    np.where(delta > 0, "New buy", "New short"),
                ),
                "Owned",
            ),
            "Trade shares": abs(delta) / spot.values,
            "Trade USD": abs(delta),
            "Price USD": spot.values,
            "Held shares": qty,
            "Target shares": budget * w / spot.values,
            "Current %": 100 * value / total,
            "Target %": 100 * w,
        }
    )
    table = table.sort_values("Trade USD", ascending=False)
    return table
