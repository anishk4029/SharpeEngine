"""NYSE company ranking and optional candidate history, separate from owned shares."""

import re
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# Last known Yahoo NYQ equity screen. A missing or partial screen cannot replace it.
SNAPSHOT = "TSM BRK-B LLY V JPM XOM JNJ MA ABBV CVX PG KO ORCL GE MRK HD BAC UNH ANET PM NVS RTX SHEL AZN TMO IBM HSBC CAT MS TM".split()


def rank_companies(rows):
    eligible = {}
    for r in rows:
        t = r.get("symbol", "")
        cap = r.get("marketCap")
        if (
            r.get("exchange") != "NYQ"
            or r.get("quoteType") != "EQUITY"
            or r.get("currency") != "USD"
            or not cap
            or not np.isfinite(cap)
            or cap <= 0
            or not re.fullmatch(r"[A-Z]{1,6}(?:-[AB])?", t)
        ):
            continue
        if t == "BRK-A":
            t = "BRK-B"
        key = t.split("-")[0]
        if key not in eligible or cap > eligible[key][0]:
            eligible[key] = (cap, t)
    return [t for _, t in sorted(eligible.values(), reverse=True)[:30]]


@st.cache_data(ttl=21600, show_spinner=False)
def ranking():
    try:
        data = yf.screen(
            yf.EquityQuery("eq", ["exchange", "NYQ"]),
            size=100,
            sortField="intradaymarketcap",
            sortAsc=False,
        )
        names = rank_companies(data["quotes"])
        if len(names) == 30:
            return names, "Yahoo NYSE screen · checked " + pd.Timestamp.now(
                tz="America/New_York"
            ).strftime("%b %d, %Y %H:%M ET")
    except Exception:
        pass
    return SNAPSHOT, "Live ranking unavailable · using the Dec 22, 2026 NYSE screen"


def candidates(names, positions):
    existing = {t.split("-")[0] for t in positions}
    return [t for t in names if t.split("-")[0] not in existing]


@st.cache_data(ttl=300, max_entries=12, show_spinner=False)
def candidate_history(names, years):
    data = yf.download(
        list(names),
        period=f"{years}y",
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=4,
        timeout=12,
    )
    return data["Adj Close"], data["Close"]


def expand(positions, adj, close, names, years):
    extra = candidates(names, positions)
    if not extra:
        return positions, adj, close, []
    try:
        hist, raw = candidate_history(tuple(names), years)
        hist = hist.reindex(index=adj.index, columns=extra)
        raw = raw.reindex(index=adj.index, columns=extra)
    except Exception:
        return positions, adj, close, extra
    # An optional candidate cannot invalidate a holding, shift its quote date
    # or reduce the overlap below the minimum needed to calculate risk.
    valid = adj.pct_change(fill_method=None).notna().all(axis=1)
    included = []
    skipped = []
    for t in extra:
        x = hist[t]
        common = valid & x.pct_change(fill_method=None).notna()
        if (
            not common.iloc[-1]
            or common.sum() < 60
            or (x <= 0).any()
            or np.isinf(x).any()
            or not np.isfinite(raw[t].iloc[-1])
            or raw[t].iloc[-1] <= 0
        ):
            skipped.append(t)
            continue
        valid = common
        included.append(t)
    new = dict(positions)
    new.update({t: (None, 0.0) for t in included})
    return new, adj.join(hist[included]), close.join(raw[included]), skipped
