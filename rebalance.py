"""Read-only, long-only trade preview for the browser extension."""
import hashlib
import json
import re
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from metrics import compute_metrics, portfolio_stats
from optimizer import efficient_frontier
from ocr import scan_upload
from lookback import choose_history, show_history
from credibility import estimate, MODES


def validate(records):
    if not isinstance(records, list) or not 2 <= len(records) <= 100:
        raise ValueError("Include 2–100 distinct stocks or ETFs.")
    positions = {}
    for r in records:
        if not isinstance(r, dict):
            raise ValueError("Invalid holding.")
        ticker = str(r.get("symbol", "")).strip().upper().replace(".", "-")
        if not re.fullmatch(r"[A-Z]{1,6}(-[A-Z])?", ticker) or ticker in positions:
            raise ValueError("Check for missing, invalid or repeated symbols.")
        q, v = r.get("shares"), r.get("equity")
        for x in (q, v):
            if x is not None and (type(x) not in (float, int) or not 0 < x < 1e15):
                raise ValueError(f"Check positive shares or equity for {ticker}.")
        if q is None and v is None:
            raise ValueError(f"Enter shares or equity for {ticker}.")
        positions[ticker] = (q, v)
    return positions


@st.cache_data(ttl=300, max_entries=16, show_spinner=False)
def prices(symbols, years):
    df = yf.download(list(symbols), period=f"{years}y", auto_adjust=False,
                     progress=False, group_by="column", timeout=12)
    if df.empty or "Close" not in df or "Adj Close" not in df:
        raise ValueError("No complete market data. Check the symbols and retry.")
    close = df["Close"].reindex(columns=list(symbols)).dropna(how="all")
    adj = df["Adj Close"].reindex(columns=list(symbols))
    if close.empty:
        raise ValueError("Closing prices are unavailable.")
    return adj, close


def preview(positions, adj, close, nearest, model=None):
    symbols = list(positions)
    history = adj.reindex(columns=symbols)
    spot = close.reindex(columns=symbols).iloc[-1]
    bad = [s for s in symbols if not np.isfinite(spot[s]) or spot[s] <= 0
           or history[s].count() < 61 or history[s].last_valid_index() != close.index[-1]]
    if bad:
        raise ValueError("Missing, short or stale data for " + ", ".join(bad))
    history = history.dropna()
    if len(history) < 61 or not np.isfinite(history.values).all() or (history <= 0).any().any():
        raise ValueError("At least 61 shared, valid closing prices are required.")
    qty = np.array([q if q is not None else v/spot[t] for t,(q,v) in positions.items()])
    value = qty * spot.to_numpy()
    total = value.sum()
    if model is None:
        metrics = compute_metrics(history)
        mu, cov = metrics["mu"].values, metrics["cov"].values
    else:
        mu, cov = model
    current = portfolio_stats(value/total, mu, cov, 0)
    points = efficient_frontier(mu, cov, n_points=100, allow_short=False)
    valid = [p for p in points if np.isfinite([p["return"],p["vol"],*p["weights"]]).all()
             and abs(sum(p["weights"])-1)<1e-6 and min(p["weights"])>=-1e-8]
    if not valid:
        raise ValueError("No feasible frontier. Try another lookback.")
    target = nearest(valid, current["return"], current["vol"])
    w = np.maximum(target["weights"],0)
    w /= w.sum()
    delta = total*w - value
    side = np.where(abs(delta)<0.005,"Hold",np.where(delta>0,"Buy","Sell"))
    delta[side=="Hold"] = 0
    table = pd.DataFrame({"Action":side,"Ticker":symbols,"Trade shares":abs(delta)/spot.values,
                          "Trade USD":abs(delta),"Price USD":spot.values,"Held shares":qty,
                          "Target shares":total*w/spot.values,"Current %":100*value/total,
                          "Target %":100*w})
    table = table.sort_values(["Action","Trade USD"],ascending=False)
    return table, total, current, target, history.index[0], history.index[-1], valid


def show(nearest):
    st.title("SharpeEngine · Rebalance")
    st.caption("Long-only preview • Imported holdings only • No orders are placed")
    auto = st.sidebar.toggle("Automatic lookback", value=True, key="rebalance_auto")
    if auto:
        st.sidebar.caption("SharpeEngine selects a history for each holding. Turn this off to choose years manually.")
    years = 10 if auto else st.sidebar.selectbox("History in years", [1,3,5,10], index=2)
    shared = False if auto else st.sidebar.checkbox("Use shared dates for all means", value=True,
        help="Clear to use each stock’s full available history for returns. Risk always uses shared dates.")
    mode = st.sidebar.radio("Frontier model", list(MODES), index=3)
    decay, shrink = MODES[mode]
    compare = st.sidebar.checkbox("Compare all four models")
    with st.sidebar.expander("Advanced model settings"):
        half = st.number_input("EWMA half-life in trading days", 21, 2520, 252, disabled=not (decay or compare))
        prior = st.number_input("Baseline annual return (%)", -90., 100., 7., disabled=not (shrink or compare))/100
        spread = st.number_input("Annual log drift spread (pp)", 0.1, 100., 10., disabled=not (shrink or compare))/100
        st.caption("These settings change estimates within the selected windows. The automatic window rule stays fixed across models.")
    if st.sidebar.button("Open full SharpeEngine"):
        st.session_state.open_rebalancer = False
        st.query_params["view"] = "full"
        st.rerun()
    upload = st.file_uploader("SharpeEngine holdings or Robinhood screenshot",
                              type=["json","png","jpg","jpeg"],key="transfer")
    if upload is None:
        st.info("Send holdings from Portfolio Lens or upload a cropped image showing tickers and shares.")
        return
    if upload.size > 12 * 1024 * 1024:
        st.error("Please upload a file smaller than 12 MB.")
        return
    data = upload.getvalue()
    key = hashlib.sha256(data).hexdigest()
    is_image = not upload.name.lower().endswith(".json")
    try:
        if is_image:
            positions, raw, _, _ = scan_upload(st.session_state, data)
            rows = [dict(symbol=t, shares=q, equity=None) for t,q in positions.items()]
            with st.expander("Recognized text"):
                st.text(raw)
        else:
            payload = json.loads(data)
            rows = payload["rows"]
            validate(rows)
            if payload.get("sample"):
                st.warning("Sample portfolio with fictional quantities.")
    except FileNotFoundError:
        st.error("Install Tesseract with English language data and restart for image support.")
        return
    except Exception as exc:
        st.error(f"Import failed. Check the file and retry. {exc}")
        return
    st.caption("Check for missed or duplicated rows. Shares take priority over equity. Leave shares blank to estimate them from equity.")
    frame = pd.DataFrame(rows, columns=["symbol","shares","equity"])
    for col in ["shares","equity"]:
        frame[col] = frame[col].astype(float)
    frame["half"] = np.nan
    edited = st.data_editor(frame, num_rows="dynamic", key="review"+key,
                            column_config={"half":st.column_config.NumberColumn("Half-life override",min_value=21,max_value=2520,step=1,help="Trading days for this symbol’s mean. Blank uses sidebar. Applies to the two EWMA models only."),
                                           "shares":st.column_config.NumberColumn(format="%.8f"),
                                           "equity":st.column_config.NumberColumn(format="%.2f")})
    if is_image and not st.checkbox("I checked the recognized tickers and quantities",key="checked"+key):
        return
    try:
        positions = validate(edited.astype(object).where(edited.notna(),None).to_dict("records"))
        if any(q is None for q,v in positions.values()):
            st.warning("Some quantities are estimates from dollar equity. Verify against actual shares.")
        with st.spinner("Pricing holdings and computing the closest frontier point…"):
            adj, close = prices(tuple(positions), years)
            selection = choose_history(adj) if auto else None
            overrides = {s:int(h) for s,h in zip(positions,edited["half"]) if pd.notna(h)}
            def evaluate(name):
                mu,cov,details = estimate(adj.reindex(columns=list(positions)),half,prior,
                                          spread,overrides,mode=name,shared_only=shared,selection=selection)
                return preview(positions,adj,close,nearest,(mu,cov)), details
            result,details = evaluate(mode)
            trades,total,current,target,start,end,points = result
    except (ValueError, KeyError, ArithmeticError) as exc:
        st.error(str(exc))
        return
    if auto:
        _, common, report = selection
        start, end = common.index[0], common.index[-1]
        show_history(st, common, report)
    st.subheader("Trades to the closest frontier point")
    st.caption(f"Model · {mode}")
    sells, buys = [trades.loc[trades.Action==side,"Trade USD"].sum() for side in ("Sell","Buy")]
    for col,name,amount in zip(st.columns(3),["Portfolio","Sell","Buy"],[total,sells,buys]):
        col.metric(name,f"${amount:,.2f}")
    st.dataframe(trades.style.format({c:("{:.8f}" if "shares" in c else "{:,.2f}")
                                      for c in trades.columns[2:]}),hide_index=True)
    st.caption(f"Prices as of {end:%Y-%m-%d}. Estimated cash left after trades ${sells-buys:,.2f}. "
               "Assumes fractional shares and excludes taxes, fees and price changes. Check live quotes before trading.")
    st.download_button("Download trade preview", trades.to_csv(index=False,float_format="%.8f"),
                       f"SharpeEngine-{mode.replace(' ','-')}.csv","text/csv")
    if decay or shrink:
        st.subheader("Credibility by holding" if shrink else "EWMA by holding")
        if shrink:
            st.caption(f"Credibility weights each stock’s own log return. The remainder goes to the {prior:.1%} baseline in log units. This weight measures reliance on historical data, not probability of success.")
        else:
            details = details.drop(columns=["Credibility","Adjusted return"])
        if not decay:
            details = details.drop(columns=["Half-life","Effective days"])
        else:
            st.caption("After each half-life, an observation’s relative weight halves. Effective days approximate independent observations.")
        st.dataframe(details.style.format({"Effective days":"{:.1f}","Credibility":"{:.1%}",
                                          "Raw return":"{:.2%}","Adjusted return":"{:.2%}"}),hide_index=True)
    comparisons = {mode:result}
    if compare:
        with st.spinner("Comparing models on the same holdings…"):
            for name in MODES:
                if name != mode:
                    try:
                        comparisons[name] = evaluate(name)[0]
                    except (ValueError,ArithmeticError) as exc:
                        st.warning(f"{name} unavailable. {exc}")
        st.subheader("Trade comparison")
        st.caption("Positive dollars are buys. Negative dollars are sells. Each column is an alternative plan for the same portfolio.")
        amounts = pd.DataFrame(index=list(positions)).rename_axis("Ticker")
        targets = amounts.copy()
        for name in MODES:
            if name in comparisons:
                t = comparisons[name][0].set_index("Ticker")
                amounts[name] = t["Trade USD"]*t.Action.map({"Buy":1,"Hold":0,"Sell":-1})
                targets[name] = t["Target %"]
        dollars, allocations = st.tabs(["Trade dollars", "Target weights"])
        dollars.dataframe(amounts.style.format("{:+,.2f}"))
        allocations.dataframe(targets.style.format("{:.2f}%"))
        st.download_button("Download comparison", pd.concat([amounts.add_suffix(" USD"),
            targets.add_suffix(" target %")],axis=1).to_csv(float_format="%.6f"),
            "SharpeEngine-comparison.csv","text/csv")
    st.subheader("Current vs. target")
    st.caption(f"Shared history {start:%Y-%m-%d} to {end:%Y-%m-%d} · Nearest by straight-line distance in annualized log return and volatility across a 100-target grid. This does not minimize turnover.")
    st.table(pd.DataFrame([{"Portfolio":label,"Annualized compounded return":f"{np.expm1(p['return']):.2%}",
                            "Annualized volatility":f"{p['vol']:.2%}"} for label,p in
                           [("Current",current),("Target",target)]]))
    import plotly.graph_objects as go
    fig = go.Figure(go.Scatter(x=[p["vol"] for p in points],y=[p["return"] for p in points],name=mode,mode="lines"))
    for name,other in comparisons.items():
        if name != mode:
            curve = other[-1]
            fig.add_scatter(x=[p["vol"] for p in curve],y=[p["return"] for p in curve],
                            mode="lines",line=dict(dash="dot"),name=name)
    if compare:
        st.caption("The solid line and both markers use the selected model. Dotted curves show the other models’ estimates.")
    for label,p in [("Current",current),("Target",target)]:
        fig.add_scatter(x=[p["vol"]],y=[p["return"]],mode="markers",marker_size=12,name=label)
    fig.update_xaxes(title="Annual volatility",tickformat=".1%")
    fig.update_yaxes(title="Annual log return",tickformat=".1%")
    st.plotly_chart(fig)
