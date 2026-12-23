# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

import json
import hashlib
from guide import SAMPLE
from universe import ranking, expand, candidate_history
from rebalance import (
    validate,
    prices,
    preview,
    trade_table,
    current_quotes,
    valuation_prices,
)
from credibility import estimate, MODES
from lookback import choose_history, show_history
from metrics import portfolio_stats
from optimizer import max_sharpe
from portfolio_logic import investment_is_attractive
from ocr import scan_upload
from subprocess import SubprocessError
from PIL.Image import DecompressionBombError
from scipy.stats import t as student_t  # for t-based confidence intervals
from scipy.stats import norm

# ------------------ HELPERS ------------------ #


def find_closest_frontier_point(frontier, current_ret, current_vol):
    """
    Given a list of frontier points and the current portfolio's
    (return, vol), find the frontier portfolio closest in (μ, σ) space.
    """
    best = None
    min_dist = float("inf")
    for p in frontier:
        d = (p["return"] - current_ret) ** 2 + (p["vol"] - current_vol) ** 2
        if d < min_dist:
            min_dist = d
            best = p
    return best


def portfolio_return_ci(
    returns_df, weights, mu_index, conf_level=0.95, annualization_factor=252
):
    """
    Compute a t-based confidence interval for the *annualized* expected return
    of a portfolio with given weights.

    returns_df: DataFrame of daily returns for each asset.
    weights: 1D array-like of weights aligned with mu_index.
    mu_index: index (tickers) defining the asset order.
    conf_level: e.g. 0.90, 0.95, 0.975, 0.99
    """
    cols = list(mu_index)
    rets = returns_df[cols].values  # shape (T, N)
    w = np.asarray(weights, dtype=float)
    if rets.shape[1] != w.shape[0]:
        return None, None

    # daily portfolio returns
    r_p = rets @ w  # shape (T,)
    n = len(r_p)
    if n <= 1:
        return None, None

    mean_daily = np.mean(r_p)
    sd_daily = np.std(r_p, ddof=1)
    if sd_daily == 0:
        # no variability -> degenerate CI
        annual_mean = mean_daily * annualization_factor
        return annual_mean, annual_mean

    se_daily = sd_daily / np.sqrt(n)
    df = n - 1
    alpha = 1.0 - conf_level
    tcrit = student_t.ppf(1 - alpha / 2, df)

    lower_daily = mean_daily - tcrit * se_daily
    upper_daily = mean_daily + tcrit * se_daily

    # annualize
    lower_annual = lower_daily * annualization_factor
    upper_annual = upper_daily * annualization_factor
    return lower_annual, upper_annual


def portfolio_prob_negative_annual_return(returns_df, weights, mu_index):
    """
    Estimate probability that the portfolio's *annual* return is negative.
    Uses t-distribution when sample size n < 30; otherwise normal approximation.
    """
    cols = list(mu_index)
    rets = returns_df[cols].values  # shape (T, N)
    w = np.asarray(weights, dtype=float)
    if rets.shape[1] != w.shape[0]:
        return None, None, None, None

    # Daily portfolio returns
    r_p = rets @ w  # shape (T,)
    if len(r_p) <= 1:
        return None, None, None, None

    # Compound the daily portfolio returns within each calendar year.
    r_p_series = pd.Series(r_p, index=returns_df.index)
    yearly = (1 + r_p_series).groupby(r_p_series.index.year).prod()
    annual_returns = yearly.values - 1  # simple annual returns

    n = len(annual_returns)
    if n <= 1:
        return None, None, None, None

    mean_annual = float(np.mean(annual_returns))
    sd_annual = float(np.std(annual_returns, ddof=1))
    if sd_annual == 0:
        prob = 1.0 if mean_annual < 0 else 0.0
        return prob, n, "degenerate", mean_annual

    x = (0.0 - mean_annual) / sd_annual

    if n < 30:
        prob = float(student_t.cdf(x, df=n - 1))
        dist = "t"
    else:
        prob = float(norm.cdf(x))
        dist = "normal"

    return prob, n, dist, mean_annual


# ------------------ PAGE CONFIG ------------------ #

st.set_page_config(page_title="SharpeEngine | Portfolio Optimizer", layout="wide")

st.markdown(
    """<style>
.stMainBlockContainer{padding-top:3.8rem;max-width:1450px}
[data-testid=stSidebarUserContent]{padding-top:2.8rem}
[data-testid=stMetric]{border:1px solid #304552;background:#15242e;padding:12px 15px;border-radius:12px}
[data-testid=stMetricValue]{font-weight:700;letter-spacing:-.045em;font-size:clamp(1.2rem,2.2vw,2rem)}
[data-testid=stMetricLabel] p{color:#b8cdd7;font-size:.86rem}
.se-brand{display:flex;align-items:center;gap:11px;font-size:1.85rem;font-weight:700;letter-spacing:-.045em}
.se-brand i{display:inline-block;border-radius:10px;text-align:center;font:700 26px/37px Inter,sans-serif;width:37px;color:#08271c;background:#70efbc}
[data-testid=stSidebar] h2{font-size:1.16rem}
[data-testid=stSidebar] .stElementContainer{margin-bottom:0}
button[data-baseweb=tab] p{font-weight:700}
</style><div class="se-brand"><i>↗</i>SharpeEngine</div>""",
    unsafe_allow_html=True,
)
if st.query_params.get("view") == "guide":
    from guide import show_guide

    show_guide()
    st.stop()


# Older extension links open this same dashboard. Help opens separately to preserve edits.
if st.query_params.get("view") in ("full", "rebalance"):
    del st.query_params["view"]

st.caption("Portfolio analysis and trade previews · No orders are placed")
st.sidebar.markdown("[Tutorial & methods](?view=guide)")
st.sidebar.header("Portfolio settings")
broaden = st.sidebar.toggle(
    "Include NYSE top 30",
    value=True,
    help="Add the 30 largest NYSE-listed companies by market value. Existing holdings retain their shares. New names start at zero.",
)
requested_cap = (
    st.sidebar.slider(
        "Maximum position (%)",
        5,
        100,
        20,
        5,
        help="Applies to target positions only. Use 100% to allow an entire long-only plan in one holding.",
    )
    / 100
)
st.sidebar.caption(
    "New stocks start at 0%. The limit applies to each target position, including funds."
)
auto = st.sidebar.toggle("Automatic lookback", value=True, key="auto_history")
if auto:
    st.sidebar.caption(
        "SharpeEngine selects a history for each holding. Turn this off to choose years manually."
    )
years = (
    10
    if auto
    else st.sidebar.selectbox("History in years", [1, 3, 5, 10, 15, 20, 30], index=2)
)
shared = (
    False
    if auto
    else st.sidebar.checkbox(
        "Use shared dates for all means",
        value=True,
        help="Clear to use each stock’s full available history for returns. Risk always uses shared dates.",
    )
)
mode = st.sidebar.radio("Frontier model", list(MODES), index=3)
decay, shrink = MODES[mode]
compare = st.sidebar.checkbox("Compare all four models")
with st.sidebar.expander("Advanced model settings"):
    half = st.number_input(
        "EWMA half-life in trading days", 21, 2520, 252, disabled=not (decay or compare)
    )
    prior = (
        st.number_input(
            "Baseline annual return (%)",
            -90.0,
            100.0,
            7.0,
            disabled=not (shrink or compare),
        )
        / 100
    )
    spread = (
        st.number_input(
            "Annual return spread (pp)",
            0.1,
            100.0,
            10.0,
            disabled=not (shrink or compare),
        )
        / 100
    )
    st.caption(
        "These settings change estimates within the selected windows. The automatic window rule stays fixed across models."
    )

    rf = st.number_input("Annual risk-free rate (%)", -5.0, 20.0, 5.0, 0.5) / 100
    resolution = st.slider("Frontier resolution", 10, 100, 100, 5)
    confidence = st.selectbox(
        "Confidence level",
        [0.90, 0.95, 0.975, 0.99],
        index=1,
        format_func=lambda v: f"{100*v:g}%",
    )
sell = st.sidebar.checkbox("Allow selling", value=True)
short = st.sidebar.checkbox("Allow short selling", disabled=not sell) and sell
if short:
    st.warning("Short selling permits negative target weights and leverage.")
if not sell:
    st.sidebar.caption(
        "Buys only. SharpeEngine calculates the additional cash needed for each feasible target."
    )

upload = st.file_uploader(
    "SharpeEngine holdings or Robinhood screenshot",
    type=["json", "png", "jpg", "jpeg"],
    key="transfer",
)
scanned_at = None
is_image = False
if upload is None:
    st.session_state.pop("scans", None)
    st.session_state.pop("scan_digest", None)
    st.caption(
        "Send holdings from the Chrome extension, upload a file, or enter positions below."
    )
    sample = st.checkbox("Try sample portfolio")
    if sample:
        rows = SAMPLE["rows"]
        key = "sample"
        st.info("Fictional holdings priced using available market data.")
    else:
        tickers = st.text_input(
            "Tickers (comma-separated)", placeholder="VOO, NVDA, AAPL, MSFT"
        )
        rows = [
            dict(symbol=t.strip().upper(), shares=None, equity=None)
            for t in tickers.split(",")
            if t.strip()
        ]
        key = "manual" + hashlib.sha256(tickers.encode()).hexdigest()
else:
    if upload.size > 12 * 1024 * 1024:
        st.error("Please upload a file smaller than 12 MB.")
        st.stop()
    data = upload.getvalue()
    key = hashlib.sha256(data).hexdigest()
    is_image = not upload.name.lower().endswith(".json")
    try:
        if is_image:
            detailed = st.checkbox("Use original EasyOCR (slower)")
            key += str(detailed)
            with st.spinner("Reading holdings…"):
                detected, raw, elapsed, reused = scan_upload(
                    st.session_state, data, detailed
                )
            rows = [dict(symbol=t, shares=q, equity=None) for t, q in detected.items()]
            st.caption(
                ("Reused previous scan" if reused else f"Scanned in {elapsed:.2f}s")
                + f" · {len(rows)} symbols found"
            )
            with st.expander("Recognized text"):
                st.text(raw)
        else:
            payload = json.loads(data)
            rows = payload["rows"]
            validate(rows, minimum=1)
            if payload.get("scannedAt") and not payload.get("sample"):
                scanned_at = pd.Timestamp(str(payload["scannedAt"]))
                if pd.isna(scanned_at) or scanned_at.tzinfo is None:
                    raise ValueError("Invalid scan time. Rescan Robinhood.")
                scanned_at = scanned_at.tz_convert("UTC")
            if payload.get("sample"):
                st.info("Fictional holdings priced using available market data.")
    except (FileNotFoundError, ImportError):
        st.error(
            "The selected OCR engine is unavailable. Try the other scanner or enter holdings manually."
        )
        st.stop()
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        SubprocessError,
        DecompressionBombError,
    ) as exc:
        st.error(f"Could not import this file. {exc}")
        st.stop()

st.subheader("Your holdings")
st.caption(
    "Enter shares or equity in USD. Shares take priority. To test a new ticker, add a row with zero equity and blank shares."
)
if scanned_at is not None:
    age = pd.Timestamp.now(tz="UTC") - scanned_at
    message = f"Robinhood snapshot · Scanned {scanned_at:%Y-%m-%d %H:%M UTC}. Rescan and resend from the extension to update prices."
    if age > pd.Timedelta(minutes=15) or age < -pd.Timedelta(minutes=2):
        st.warning(message + " Check the scan time before using this snapshot.")
    else:
        st.caption(message)
st.caption(
    "Price per share overrides the Yahoo close. With a price and shares, equity is recalculated. Clear the price before changing a ticker."
)
frame = pd.DataFrame(rows, columns=["symbol", "shares", "equity", "price"])
for col in ["shares", "equity", "price"]:
    frame[col] = frame[col].astype(float)
frame["symbol"] = frame["symbol"].astype("string")
frame["half"] = np.nan
edited = st.data_editor(
    frame,
    num_rows="dynamic",
    key="review" + key,
    column_config={
        "half": st.column_config.NumberColumn(
            "Half-life override",
            min_value=21,
            max_value=2520,
            step=1,
            help="Trading days for this symbol’s mean. Blank uses sidebar. Applies to the two EWMA models only.",
        ),
        "price": st.column_config.NumberColumn(
            "Price per share (USD)", format="%.6f", min_value=0.0
        ),
        "shares": st.column_config.NumberColumn(format="%.8f"),
        "equity": st.column_config.NumberColumn(format="%.2f"),
    },
)
if is_image and not st.checkbox(
    "I checked the recognized tickers and quantities", key="checked" + key
):
    st.stop()
if edited.empty:
    st.info(
        "Add a holding or try the sample to see your allocation, risk and possible trades."
    )
    st.stop()
try:
    records = edited.astype(object).where(edited.notna(), None).to_dict("records")
    positions = validate(records, allow_candidates=True, minimum=1 if broaden else 2)
    quotes, sources = current_quotes(positions, records, rows, scanned_at is not None)
    missing = [s for s in positions if s not in quotes]
    if scanned_at is not None and missing:
        st.warning(
            "No current quote for "
            + ", ".join(missing)
            + ". Show prices in Stocks and rescan, or enter the price above."
        )
        if not st.checkbox(
            "Use the latest Yahoo close for " + ", ".join(missing),
            key="fallback" + key + str(missing),
        ):
            st.stop()

    if any(q is None and v for q, v in positions.values()):
        st.caption(
            "Quantities for equity-only positions are estimated from the valuation price."
        )

    def refresh_history():
        prices.clear(owned_names, years)
        if broaden:
            candidate_history.clear(tuple(screen), years)
            ranking.clear()

    owned_names = tuple(positions)
    screen, screen_date = ranking() if broaden else ([], "")
    st.sidebar.button(
        "Refresh Yahoo history",
        on_click=refresh_history,
        help="Refresh historical data and fallback closes. Robinhood snapshots only update when you rescan and send again.",
    )
    with st.spinner("Pricing holdings and calculating your portfolio…"):
        adj, close = prices(tuple(positions), years)
        if notice := close.attrs.get("date_notice"):
            st.warning(notice)
        skipped = []
        if broaden:
            positions, adj, close, skipped = expand(
                positions, adj, close, screen, years
            )
            for symbol in positions:
                sources.setdefault(symbol, "Yahoo close · candidate")
            if skipped:
                st.warning(
                    "Excluded NYSE candidates with missing or insufficient shared history: "
                    + ", ".join(skipped)
                    + ". Use Refresh Yahoo history to retry. Your holdings remain included."
                )
        added = [t for t in positions if t not in owned_names]
        if len(positions) < 2:
            raise ValueError(
                "At least two usable investments are needed. Refresh history or add a ticker."
            )
        cap = max(requested_cap, 1 / len(positions))
        if cap > requested_cap + 1e-9:
            st.warning(
                f"With {len(positions)} eligible positions, a {requested_cap:.0%} limit cannot be fully invested. The smallest feasible limit is {cap:.2%}, used here. Add more stocks to lower it."
            )
        spot = valuation_prices(close, quotes)
        selection = choose_history(adj) if auto else None
        overrides = {
            s: int(h) for s, h in zip(owned_names, edited["half"]) if pd.notna(h)
        }

        def evaluate(name):
            mu, cov, details = estimate(
                adj,
                half,
                prior,
                spread,
                overrides,
                mode=name,
                shared_only=shared,
                selection=selection,
            )
            result = preview(
                positions,
                adj,
                close,
                find_closest_frontier_point,
                (mu, cov),
                valuation=spot,
                rf=rf,
                resolution=resolution,
                cap=cap,
                short=short,
                sell=sell,
            )
            return result, details, mu, cov

        result, details, mu, cov = evaluate(mode)
        trades, total, current, target, start, end, points = result
except (ValueError, KeyError, ArithmeticError) as exc:
    st.error(str(exc))
    st.stop()

symbols = list(positions)
qty = np.array([q if q is not None else v / spot[t] for t, (q, v) in positions.items()])
weights = qty * spot.values / total
common = selection[1] if auto else adj.pct_change(fill_method=None).dropna()
ms = max_sharpe(mu, cov, rf, allow_short=short, cap=cap, frontier=points)
maximum = (
    dict(weights=ms[0], **portfolio_stats(ms[0], mu, cov, rf))
    if ms is not None
    else None
)
for col, label, value in zip(
    st.columns(4),
    ["Portfolio value", "Est. annual return", "Volatility", "Sharpe ratio"],
    [
        f"${total:,.2f}",
        f"{current['return']:.2%}",
        f"{current['vol']:.2%}",
        f"{current['sharpe']:.2f}",
    ],
):
    col.metric(label, value)
st.caption(
    f"{mode} · Yahoo history through {end:%Y-%m-%d} · Valuation sources: "
    + ", ".join(dict.fromkeys(sources.values()))
)
if broaden:
    st.caption(
        f"{len(added)} new candidates · {len(positions)} eligible investments · {screen_date}"
    )
    with st.expander("NYSE top 30 · starting weights"):
        st.caption(
            "Ranked by company market value, including NYSE-listed depositary shares. One class per issuer. Existing positions keep their weights. New names use Yahoo closing prices."
        )
        lookup = dict(zip(symbols, weights))
        rows_screen = []
        for i, t in enumerate(screen, 1):
            held = next(
                (x for x in owned_names if x.split("-")[0] == t.split("-")[0]), t
            )
            status = (
                "Unavailable"
                if t in skipped
                else ("Already held" if lookup.get(held, 0) > 0 else "Candidate")
            )
            rows_screen.append(
                {
                    "Rank": i,
                    "Ticker": held,
                    "Status": status,
                    "Current weight": lookup.get(held, 0.0),
                }
            )
        st.dataframe(
            pd.DataFrame(rows_screen).style.format({"Current weight": "{:.2%}"}),
            hide_index=True,
        )
with st.expander("Prices used for holdings and trades", expanded=False):
    st.dataframe(
        pd.DataFrame(
            {
                "Ticker": symbols,
                "Price USD": spot.values,
                "Source": [sources[t] for t in symbols],
                "Shares": qty,
                "Equity USD": qty * spot.values,
                "Yahoo close USD": close.iloc[-1].values,
            }
        ).style.format(
            {
                "Price USD": "{:,.6f}",
                "Shares": "{:,.8f}",
                "Equity USD": "{:,.2f}",
                "Yahoo close USD": "{:,.4f}",
            }
        ),
        hide_index=True,
    )
plans = {"Current": dict(current, weights=weights)}
if target is not None:
    plans["Closest frontier"] = dict(
        portfolio_stats(target["weights"], mu, cov, rf), weights=target["weights"]
    )
if maximum is not None:
    plans["Maximum Sharpe"] = maximum
comparisons = {mode: result}
if compare:
    with st.spinner("Comparing models on the same holdings…"):
        for name in MODES:
            if name != mode:
                try:
                    comparisons[name] = evaluate(name)[0]
                except (ValueError, ArithmeticError) as exc:
                    st.warning(f"{name} unavailable. {exc}")

overview, trade_tab, history_tab, risk_tab, candidate_tab = st.tabs(
    ["Overview", "Trades", "Holdings & history", "Risk", "Investment check"],
    default="Trades" if compare else "Overview",
)

if maximum is None:
    st.info(
        "No positive excess return was found on the frontier at this risk-free rate. Maximum Sharpe is unavailable for this model."
    )
with overview:
    st.subheader("Efficient frontier")
    axis = st.radio("Risk measure", ["Volatility", "Variance"], horizontal=True)
    power = 1 if axis == "Volatility" else 2
    fig = go.Figure()
    for name, other in comparisons.items():
        curve = other[-1]
        fig.add_scatter(
            x=[p["vol"] ** power for p in curve],
            y=[p["return"] for p in curve],
            mode="lines",
            line=dict(
                dash="solid" if name == mode else "dot",
                width=3 if name == mode else 1.5,
                color=(
                    "#70efbc"
                    if name == mode
                    else {
                        "Traditional": "#cfa3ff",
                        "EWMA only": "#ffca75",
                        "Bühlmann only": "#ff9385",
                        "EWMA + Bühlmann": "#7cb6ff",
                    }[name]
                ),
            ),
            name=name,
        )
    for label, p in plans.items():
        fig.add_scatter(
            x=[p["vol"] ** power],
            y=[p["return"]],
            mode="markers",
            marker=dict(
                size=14,
                color={
                    "Current": "#7cb6ff",
                    "Closest frontier": "#70efbc",
                    "Maximum Sharpe": "#ffca75",
                }[label],
                line=dict(color="#0d151c", width=2),
            ),
            name=label,
        )
    fig.update_xaxes(
        title="Annual " + axis.lower(), tickformat=".1%" if power == 1 else ".4f"
    )
    fig.update_yaxes(title="Annual return", tickformat=".1%")
    fig.update_layout(
        font=dict(family="Inter, sans-serif"),
        height=380,
        margin=dict(t=12, b=20),
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig)
    st.caption(
        "The closest feasible point uses distance in annual return and volatility. See Trades for share quantities."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Portfolio": label,
                    "Est. annual return": f"{p['return']:.2%}",
                    "Volatility": f"{p['vol']:.2%}",
                    "Variance": f"{p['var']:.4f}",
                    "Sharpe": f"{p['sharpe']:.3f}",
                }
                for label, p in plans.items()
            ]
        ),
        hide_index=True,
    )
    st.subheader("Largest position")
    for col, (label, plan) in zip(st.columns(len(plans)), plans.items()):
        w = plan["weights"]
        ix = int(np.argmax(abs(w)))
        col.metric(label, f"{symbols[ix]}  {w[ix]:.1%}")
        col.caption(f"{int((abs(w)>=.0001).sum())} positions of at least 0.01%")
    st.caption(
        f"Target limit {cap:.2%}. A larger stock list gives the optimizer more choices. Credibility changes return estimates and does not limit the size of a position."
    )
    st.subheader("Allocation")
    st.dataframe(
        pd.DataFrame(
            {label: p["weights"] for label, p in plans.items()}, index=symbols
        ).style.format("{:.2%}")
    )


def show_trades(table, label, slug):
    st.subheader(label)
    if table is None:
        st.info(
            "No feasible target under these settings. Try adjusting the portfolio constraints."
        )
        return
    sells, buys = [
        table.loc[table.Action == side, "Trade USD"].sum() for side in ("Sell", "Buy")
    ]
    for col, name, amount in zip(
        st.columns(3),
        ["Sell", "Buy", "Extra cash needed"],
        [sells, buys, max(0, buys - sells)],
    ):
        col.metric(name, f"${amount:,.2f}")
    turnover = table["Trade USD"].sum() / (2 * total)
    if sell and turnover >= 0.5:
        st.warning(
            f"High turnover · This plan trades the equivalent of {turnover:.0%} of the portfolio each way. Compare with NYSE top 30 switched off before acting."
        )
    new_buys = table.loc[table.Position == "New buy", "Ticker"].tolist()
    if new_buys:
        st.markdown("**New positions**  ·  " + ", ".join(new_buys))
    active = table.loc[table.Action != "Hold"]
    if active.empty:
        st.success("No trades needed at this target.")
    st.dataframe(
        active[
            [
                "Action",
                "Ticker",
                "Position",
                "Trade shares",
                "Trade USD",
                "Current %",
                "Target %",
                "Price USD",
                "Held shares",
                "Target shares",
            ]
        ].style.format(
            {c: ("{:.8f}" if "shares" in c else "{:,.2f}") for c in table.columns[3:]}
        ),
        hide_index=True,
    )
    st.caption("The CSV also includes unchanged positions and unused candidates.")
    st.download_button(
        "Download " + label.lower() + " trades",
        table.to_csv(index=False, float_format="%.8f"),
        f"SharpeEngine-{slug}.csv",
        "text/csv",
    )


with trade_tab:
    st.caption(
        "Estimates assume fractional shares and exclude fees, taxes and price changes. Verify live quotes before trading."
    )
    if compare:
        st.subheader("Trade comparison")
        st.caption(
            "Positive dollars are buys. Negative dollars are sells. Each available column shows a closest feasible plan for the same holdings."
        )
        amounts = pd.DataFrame(index=list(positions)).rename_axis("Ticker")
        targets = amounts.copy()
        for name in MODES:
            if name in comparisons and comparisons[name][0] is not None:
                t = comparisons[name][0].set_index("Ticker")
                amounts[name] = t["Trade USD"] * t.Action.map(
                    {"Buy": 1, "Hold": 0, "Sell": -1}
                )
                targets[name] = t["Target %"]
            elif name in comparisons:
                st.info(f"{name} has no feasible plan under the selected constraints.")
        dollars, allocations = st.tabs(["Trade dollars", "Target weights"])
        dollars.dataframe(amounts.style.format("{:+,.2f}"))
        allocations.dataframe(targets.style.format("{:.2f}%"))
        st.download_button(
            "Download comparison",
            pd.concat(
                [amounts.add_suffix(" USD"), targets.add_suffix(" target %")], axis=1
            ).to_csv(float_format="%.6f"),
            "SharpeEngine-comparison.csv",
            "text/csv",
        )

    show_trades(trades, "Closest frontier", "closest")
    if maximum is not None:
        show_trades(
            trade_table(symbols, qty, spot, maximum, short, sell),
            "Maximum Sharpe",
            "maximum",
        )

with history_tab:
    if auto:
        show_history(st, common, selection[2])
    if decay or shrink:
        st.subheader("Credibility by holding" if shrink else "EWMA by holding")
        if shrink:
            st.caption(
                f"Credibility weights each stock’s own estimated return. The remainder goes to the {prior:.1%} baseline. This weight measures reliance on historical data, not probability of success."
            )
        else:
            details = details.drop(columns=["Credibility", "Adjusted return"])
        if not decay:
            details = details.drop(columns=["Half-life", "Effective days"])
        else:
            st.caption(
                "After each half-life, an observation’s relative weight halves. Effective days approximate independent observations."
            )
        st.dataframe(
            details.style.format(
                {
                    "Effective days": "{:.1f}",
                    "Credibility": "{:.1%}",
                    "Raw return": "{:.2%}",
                    "Adjusted return": "{:.2%}",
                }
            ),
            hide_index=True,
        )

    vol = np.sqrt(np.diag(cov))
    st.subheader("Asset metrics")
    st.dataframe(
        pd.DataFrame(
            {"Valuation price": spot, "Annual return": mu, "Volatility": vol}
        ).style.format(
            {
                "Valuation price": "${:,.4f}",
                "Annual return": "{:.2%}",
                "Volatility": "{:.2%}",
            }
        )
    )
    st.subheader("Adjusted price snapshots")
    snapshots = {"Latest adjusted close": adj.iloc[-1]}
    for k in range(1, years + 1):
        prior_prices = adj.loc[: end - pd.DateOffset(years=k)]
        if not prior_prices.empty:
            snapshots[f"{k}Y ago"] = prior_prices.ffill().iloc[-1]
    st.dataframe(pd.DataFrame(snapshots).style.format("{:,.2f}", na_rep="—"))

with risk_tab:
    st.subheader("Historical uncertainty")
    st.caption(
        f"Equal-weighted observations on shared dates from {common.index[0]:%Y-%m-%d} to {common.index[-1]:%Y-%m-%d}. These intervals describe historical annual returns and can differ from the model estimates."
    )
    stats = []
    for label, p in plans.items():
        lo, hi = portfolio_return_ci(common, p["weights"], adj.columns, confidence)
        loss, n, dist, _ = portfolio_prob_negative_annual_return(
            common, p["weights"], adj.columns
        )
        stats.append(
            {
                "Portfolio": label,
                f"{confidence:.1%} interval": (
                    f"{lo:.2%} to {hi:.2%}" if lo is not None else "Unavailable"
                ),
                "Estimated annual loss probability": (
                    f"{loss:.2%}" if loss is not None else "Insufficient history"
                ),
                "Calendar years": n,
                "Distribution": dist,
            }
        )
    st.dataframe(pd.DataFrame(stats), hide_index=True)
    st.caption(
        "Calendar years may be partial. Small samples can make loss estimates unreliable."
    )
    st.subheader("Correlation matrix")
    st.dataframe(
        pd.DataFrame(
            cov / np.outer(vol, vol), index=symbols, columns=symbols
        ).style.format("{:.2f}")
    )
    st.subheader("Annual covariance")
    st.dataframe(
        pd.DataFrame(cov, index=symbols, columns=symbols).style.format("{:.5f}")
    )

with candidate_tab:
    st.subheader("Investment check")
    st.caption(
        "To evaluate a new symbol, add it to Your holdings with zero equity and no shares."
    )
    ticker = st.selectbox(
        "Candidate investment ticker to test", added + list(owned_names)
    )
    i = symbols.index(ticker)
    denom = current["vol"] * vol[i]
    if denom > 0:
        correlation = (weights @ cov[:, i]) / denom
        passed, info = investment_is_attractive(
            current["return"], current["vol"], mu[i], vol[i], correlation, rf
        )
        cols = st.columns(3)
        cols[0].metric("Est. annual return", f"{mu[i]:.2%}")
        cols[1].metric("Return threshold", f"{info['threshold']:.2%}")
        cols[2].metric("Correlation", f"{correlation:.2f}")
        st.write(
            f"{ticker} has estimated annual volatility of {vol[i]:.2%}. The threshold tests whether a small allocation could improve the modeled Sharpe ratio. It does not account for position limits."
        )
        st.info(
            "The estimate clears the model threshold."
            if passed
            else "The estimate falls below or equals the model threshold."
        )
    else:
        st.info("Correlation requires positive volatility.")
