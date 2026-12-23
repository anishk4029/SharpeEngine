"""Self-contained guide. No portfolio or quote requests on this route."""

import json
import math
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SAMPLE = {
    "sample": True,
    "rows": [
        {"symbol": s, "shares": q, "equity": q * price, "price": price}
        for s, q, price in (
            ("COST", 5, 1000),
            ("DIS", 20, 110),
            ("PEP", 10, 160),
            ("AMD", 8, 150),
        )
    ],
}


def go():
    st.query_params.clear()
    st.rerun()


def show_guide():
    st.caption("SHARPEENGINE   /   USER GUIDE")
    st.title("From holdings to a trade preview")
    st.markdown(
        "See how your portfolio is allocated, test how different assumptions change the weights, and read a trade preview. **SharpeEngine never submits orders.**"
    )
    with st.sidebar:
        st.subheader("SharpeEngine")
        if st.button("Open SharpeEngine", type="primary"):
            go()
        st.caption(
            "Starting a new view can clear edits. Save any results you want to keep."
        )
    quick, models, maths, full, help_tab = st.tabs(
        [
            "Walkthrough",
            "Four models",
            "How it works",
            "Dashboard tools",
            "Help & privacy",
        ]
    )
    with quick:
        left, right = st.columns([1.7, 1], gap="large")
        with left:
            st.subheader("Can you aim for higher returns with less volatility?")
            video = ROOT / "SharpeEngine-Walkthrough.mp4"
            if video.exists():
                st.caption(
                    "If the largest stock in a $10,000 portfolio fell 10%, how much would you lose? Take a guess, then follow the portfolio from Robinhood to the efficient frontier."
                )
                st.video(str(video))
            st.caption(
                "In this example, expected annual return rises from 9.60% to 13.11% and estimated volatility falls from 16.57% to 15.30%. Results depend on the data and constraints. The plan replaces all four holdings. Review taxes and fees before acting. No orders are placed."
            )
            with st.expander("Why aim for the efficient frontier?"):
                st.write("Imagine two portfolios with the same estimated volatility of 12.98%. One has an expected annual return of 10.47%. The other offers 12.93% at the same volatility. The second one sits on the efficient frontier in this example.")
                st.write("For the investments and limits you choose, a portfolio on the frontier has the highest modeled return available for its level of volatility. Moving up the curve means accepting more volatility for more expected return. Your preferred point depends on how much uncertainty you can tolerate.")
                st.write("In Overview, the blue point is your current mix. If a point on the curve is above it and to the left, that mix has higher expected return and lower estimated volatility. This is not always possible. Historical estimates can be wrong, and volatility captures only one kind of risk.")
            if (ROOT / "transcript.txt").exists():
                with st.expander("Video transcript and chapter times"):
                    st.text((ROOT / "transcript.txt").read_text())
        with right:
            st.subheader("Try it without an account")
            st.write(
                "Open the dashboard and select Try sample portfolio. You can also download the sample below and drop it into the uploader. No extension or brokerage login is needed."
            )
            st.download_button(
                "Download sample holdings",
                json.dumps(SAMPLE, indent=2),
                "SharpeEngine-sample.json",
                "application/json",
                type="primary",
            )
            if st.button("Go to dashboard →"):
                go()
            st.divider()
            st.markdown("**Using Chrome on desktop?**")
            extension = ROOT / "Portfolio-Lens.zip"
            if extension.exists():
                st.download_button(
                    "Download Chrome extension",
                    extension.read_bytes(),
                    extension.name,
                    "application/zip",
                )
            st.caption("Install the unpacked folder using the steps below.")
        st.divider()
        st.subheader("1  ·  Bring in your holdings")
        with st.expander("Install Portfolio Lens in desktop Chrome"):
            st.markdown("""
1. Download and unzip **Portfolio-Lens.zip**. Keep the folder on your computer.
2. Open `chrome://extensions`, enable **Developer mode** and click **Load unpacked**.
3. Select the folder that contains `manifest.json`. If you already installed it, replace its files and click **Reload**.
4. Pin **SharpeEngine** from Chrome’s extensions menu. Allow access to this Streamlit site for portfolio transfer.
""")
        st.markdown("""
**From Robinhood** · Open **Investing → Stocks & ETFs** with **Price** and shares or equity visible, or show **Stocks** in the sidebar with the share count on the left and price above the percentage change on the right, then open the extension. Click **Rescan** after the page loads. Only displayed rows can be read. Check the prices and positions against Robinhood. Rescan and send again to update the snapshot. An ≈ marks an estimate from equity divided by shares. If a quote is missing, enter it or explicitly allow a Yahoo close for that holding.

**From a screenshot** · Select **Use screenshot** or open the dashboard directly. Upload a cropped PNG or JPEG showing ticker symbols and share counts. Check the recognized rows against the image and tick the verification box. Remove balances, names and account identifiers before uploading.

**From scratch** · In the extension, expand **Review holdings**. Enter one line per stock in the order *ticker, shares, total dollar value, optional price per share*. Leave an unknown field empty. Use plain numbers, without thousands separators.
""")
        st.code("VOO, 10, 5200, 520\nNVDA, 20\nAAPL, , 1100", language=None)
        st.write(
            "VOO has a price and shares. NVDA has shares only. AAPL has equity only. SharpeEngine divides equity by the valuation price to estimate missing shares. Manual and screenshot rows without a price use the latest available Yahoo close. Combine duplicate tickers before importing."
        )
        st.subheader("2  ·  Choose a snapshot or a rebalance")
        st.markdown("""
- **Update allocation** shows portfolio value, position weights and concentration when every row has equity or shares and a price. **Try sample** loads fictional values.
- **Analyze 1 year** requests prices for the symbols and estimates annualized return, volatility and Sharpe using today’s weights. For a 5% annual risk-free rate, enter **5** here. A snapshot omits the timing of your actual trades and deposits.
- **Send & rebalance** asks you to confirm the transfer, then opens the hosted app. Review the imported table. Leave **Automatic lookback** on for a first run. The extension’s one-year summary can differ because the website selects history separately for each stock.
""")
        st.subheader("3  ·  Explore more stocks")
        st.write(
            "Include NYSE top 30 is on by default. The dashboard ranks NYSE-listed companies by market capitalization, including depositary shares. It counts one share class per company and uses BRK-B for Berkshire. Companies you already hold retain their balances. Other candidates start at zero and use Yahoo closing prices. Candidates without usable history are listed and excluded."
        )
        st.write(
            "The ranking refreshes every six hours. A dated backup is labeled if the screen fails. Turn off the switch to use just your entered tickers. Candidates can change the shared dates and therefore the risk estimates."
        )
        st.write(
            "Maximum position starts at 20% for each stock or fund. At least five eligible positions are needed for this limit. If fewer qualify, the dashboard shows the minimum feasible limit. At 100% a long-only plan can hold just one company. Changing the model or adding companies alone does not prevent concentration."
        )
        with st.expander(
            "Why did the combined model put almost everything in one stock?"
        ):
            st.write(
                "EWMA gives recent observations more influence. Bühlmann pulls uncertain estimates toward a baseline. Neither limits how much you can invest in a company. The closest point matches estimated return and risk, so it can have very different holdings. Sometimes the closest point is the end of the curve."
            )
            st.write(
                "We tried the same 24 randomly weighted six-investment portfolios in each setup. The table counts plans with at least 99.9% in one holding."
            )
            st.table(
                {
                    "Combined model": [
                        "Previous version, holdings only",
                        "Updated, holdings only",
                        "Updated, NYSE added",
                        "Updated, NYSE added and 20% limit",
                    ],
                    "Closest frontier": [4, 3, 5, 0],
                    "Maximum Sharpe": [1, 0, 0, 0],
                }
            )
            st.caption(
                "Diagnostic sample drawn from 33 stocks and funds using history through December 21, 2026. Long only, automatic lookback, 100 frontier points, 5% risk-free rate. Only the last row limits position sizes. The updated calculation and solver differ from the previous version. These counts cannot establish future performance or how often this happens across investors."
            )
            st.write(
                "With the limit and NYSE list, the median closest plan allocated 80% to new names. Check the proposed sales and compare with the NYSE switch off. The limit controls position size, while turnover tells you how much trading is involved."
            )
        st.subheader("4  ·  Read the trade preview")
        st.markdown("""
Open **Trades** in the dashboard and check **Prices used for holdings and trades**. Read **Action** together with **Trade shares** and **Trade USD**. **Target shares** is the balance after the hypothetical change.

For example, suppose you own 10 shares at 50 dollars in a 2,000-dollar portfolio. That holding accounts for 25%. A target of 20% means 400 dollars, or 8 shares. The row would say **Sell 2**, worth **100 dollars**.
""")
        st.table(
            [
                {
                    "Action": "Sell",
                    "Ticker": "EXAMPLE",
                    "Trade shares": 2,
                    "Trade USD": 100,
                    "Held shares": 10,
                    "Target shares": 8,
                    "Current %": 25,
                    "Target %": 20,
                }
            ]
        )
        st.write(
            "Select **Compare all four models** in the sidebar and open **Trades**. In Trade dollars, positive values mean buys and negative values mean sells. Switch to Target weights to compare allocations. Each column is a separate plan. Download the selected preview or the full comparison as a CSV."
        )
        st.info(
            "If one model says buy and another says sell, inspect the estimates and dates first. Large differences tell you the result is sensitive to assumptions."
        )
    with models:
        st.header("What changes between models?")
        st.markdown("""
| Model | How it estimates returns | How it estimates risk |
|---|---|---|
| Traditional | Equal weight for each day | Sample covariance |
| EWMA only | Recent days count more | Exponentially weighted covariance |
| Bühlmann only | Equal-weight mean blended with a baseline | Sample covariance |
| EWMA + Bühlmann | Recent-weighted mean blended with a baseline | Exponentially weighted covariance |

The combined model is the default. Compare **Traditional** with **Bühlmann only** to isolate the effect of blending. Compare **EWMA only** with **EWMA + Bühlmann** to see that effect with recent data weighted more heavily.
""")
        with st.container(border=True):
            st.subheader("Try a credibility adjustment")
            st.write(
                "Move the slider to change how much of a fictional stock’s own return estimate the model keeps. This example leaves your portfolio untouched."
            )
            z = st.slider("Weight on the stock’s own history (%)", 0, 100, 25, 5) / 100
            x, y = st.columns(2)
            raw = x.number_input("Stock’s annualized return (%)", -90.0, 200.0, 20.0)
            base = y.number_input("Baseline return (%)", -90.0, 100.0, 7.0)
            result = (z * raw + (1 - z) * base) / 100
            a, b, c = st.columns(3)
            a.metric("Stock weight", f"{z:.0%}")
            b.metric("Baseline weight", f"{1-z:.0%}")
            c.metric("Blended annual return", f"{result:.2%}")
            st.caption(
                "The model blends the estimated annual return with the baseline. Credibility measures reliance on experience. It gives no probability of profit."
            )
        st.subheader("Advanced model settings")
        st.markdown("""
- **EWMA half-life** defaults to 252 trading days. Shorten it to emphasize recent moves in both mean and risk. Each holding’s optional override changes its own mean and credibility calculation. Covariance keeps the global half-life.
- **Baseline annual return** defaults to 7%. It is the assumed return for a holding with zero credibility. It is separate from the risk-free rate.
- **Annual return spread** defaults to 10 percentage points. This describes how much underlying annual returns are assumed to differ across stocks. A larger spread gives individual experience more influence. It is distinct from day-to-day volatility.
- **Automatic lookback** applies the same selection rule before each model. Turn it off to select a period from 1 to 30 years. Clear **Use shared dates for all means** if older holdings should retain more history than newer ones.
""")
        st.warning(
            "The settings are illustrative. The four columns compare estimates on historical data. They do not establish which model will perform best on unseen data."
        )
    with maths:
        explain()
    with full:
        dashboard()
    with help_tab:
        support()


def explain():
    st.header("How the model turns prices into a plan")
    st.write(
        "The central idea is diversification. Two investments can each be volatile yet offset some of each other’s movements. SharpeEngine estimates how they move together, then searches for combinations that meet return targets with less estimated risk."
    )
    with st.container(border=True):
        st.subheader("Try changing the correlation")
        rho = st.slider("Correlation between the two assets", -1.0, 1.0, 0.3, 0.05)
        vol = 0.2 * math.sqrt((1 + rho) / 2)
        st.metric("Annual volatility of a 50/50 mix", f"{vol:.1%}")
        st.caption(
            "Both assets have 20% volatility in this illustration. At +1, they move together and mixing them gives no volatility reduction. At zero, the mix has about 14.1% volatility. Real correlations change."
        )
    st.subheader("1  ·  Value the holdings")
    st.write(
        "For each holding, multiply shares by the Robinhood snapshot price or the displayed substitute. Divide by the total to get its weight. Historical estimation uses adjusted closes to account for splits and distributions. Yahoo history is cached for up to five minutes. Refresh Yahoo history leaves your Robinhood snapshot unchanged."
    )
    st.latex(
        r"V=\sum_i q_iP_i,\qquad w_i=q_iP_i/V,\qquad r_{it}=P^{adj}_{it}/P^{adj}_{i,t-1}-1"
    )
    st.write(
        "A change from 100 to 102 is a 2% daily return. SharpeEngine weights daily percentage changes and multiplies the average by 252 trading days to estimate annual return. Your actual return depends on compounding, trades and cash flows."
    )
    st.subheader("2  ·  Decide how far back to look")
    st.markdown("""
**Automatic lookback** starts with 252 valid daily returns or all available returns for a newer listing. It considers up to ten years. The most recent year’s variance stays fixed while the selector tests progressively longer windows.

A noisy estimate generally needs more data. Older data also adds less information when its weight decays. The selector stops at the first eligible window reaching **50% selection weight** or **95% of the weight available over the full history**, whichever threshold is lower. If the maximum weight is 30%, the threshold is 28.5%.

All four models receive the same dates for each stock. Risk uses dates shared by all holdings over the longest selected span. The app needs at least 60 shared daily returns. A new listing can shorten the common risk history.
""")
    with st.expander("Selection weight and effective days"):
        st.latex(
            r"a_t=\frac{2^{-t/h}}{\sum_j 2^{-j/h}},\quad n_{eff}=\frac{1}{\sum_t a_t^2},\quad Z=\frac{n_{eff}}{n_{eff}+K}"
        )
        st.write(
            "Age t counts valid observations backward from today. For selection, h is fixed at 252 and K is recent daily variance divided by (0.10/252)². Equal weights give one effective day per observation. Concentrated weights reduce effective days. This approximation assumes independent observations of comparable variance."
        )
        st.write(
            "Selection weight determines when to stop. Final credibility determines how much of a stock’s estimated return to retain. The two can differ because the final estimate uses the chosen window and model settings."
        )
    st.subheader("3  ·  Estimate returns and uncertainty")
    st.write(
        "EWMA stands for exponentially weighted moving average. It reacts to new conditions faster but can amplify recent noise. Credibility dampens noisy return estimates by blending them with a common baseline. A poor baseline can bias every estimate."
    )
    st.latex(r"K_i=\frac{s_i^2}{(\tau/252)^2},\qquad \mu_i=Z_i(252\bar r_i)+(1-Z_i)b")
    st.write(
        "Here s² is the weighted daily sample variance, τ is the assumed spread of annual returns, and b is the annual baseline. The classical Bühlmann formula uses expected process variance divided by variance of hypothetical means. SharpeEngine substitutes an individual variance estimate and an assumed spread. It does not fit both components to a population of stocks."
    )
    st.write(
        "Without credibility blending, the annual estimate is the weighted daily average times 252. This is a historical estimate, not a forecast."
    )
    with st.expander("Covariance, volatility and annualization"):
        st.latex(
            r"\Sigma=252\,\frac{\sum_t a_t(r_t-\bar r)(r_t-\bar r)^\top}{1-\sum_t a_t^2}"
        )
        st.latex(r"\mu_p=w^\top\mu,\qquad \sigma_p=\sqrt{w^\top\Sigma w}")
        st.write(
            "The diagonal measures each asset’s variance. Off-diagonal terms capture co-movement. The correction in the denominator becomes the familiar sample variance correction with equal weights. Annualization assumes 252 trading days and negligible serial covariance. Concentration, extreme losses and sudden market shifts can escape these estimates."
        )
    st.subheader("4  ·  Find the frontier")
    st.latex(
        r"\min_w w^\top\Sigma w\quad\text{subject to}\quad w^\top\mu\ge R,\quad\sum_iw_i=1,\quad 0\le w_i\le c"
    )
    st.write(
        "The optimizer samples a grid between the lowest-risk mix and the largest feasible estimated annual return. For each target it minimizes variance subject to the position limit and full investment. Short selling is optional. A concentrated result can occur near the high end. If no feasible mix beats the risk-free rate, the dashboard withholds the maximum-Sharpe plan."
    )
    st.write(
        "On the dashboard chart, right means higher volatility and up means a higher estimated annual return. The solid curve represents the selected model. Dotted curves show alternatives. Current and Closest frontier refer to the solid curve’s assumptions."
    )
    st.latex(r"d^2=(\mu_{target}-\mu_{current})^2+(\sigma_{target}-\sigma_{current})^2")
    st.write(
        "The nearest feasible point minimizes this distance on the sampled frontier. Both axes use decimal units. A one percentage point change in either axis contributes equally. Similar risk and return can still require very different holdings."
    )
    st.subheader("5  ·  Translate weights into shares")
    st.latex(r"\Delta_i=Vw_i^{target}-q_iP_i,\qquad \Delta q_i=\Delta_i/P_i")
    st.write(
        "Positive changes become buys, negative changes become sells, and changes below half a cent are treated as holds in the dashboard. Sales fund purchases under the model. High turnover means a large share of the current portfolio would be sold and replaced. The closest mix is measured in risk and return, so it can require replacing every holding. Actual prices, rounding, fractional share availability, taxes, spreads and fees can change the result."
    )
    st.warning(
        "The lookback thresholds and baseline assumptions are heuristics. The app optimizes estimates from the past. It does not establish future performance, minimize taxes or measure your personal suitability for risk."
    )
    st.markdown(
        "[SOA credibility study note](https://www.soa.org/globalassets/assets/files/edu/c-21-01.pdf) · [SharpeEngine source and tests](https://github.com/anishk4029/SharpeEngine)"
    )


def dashboard():
    st.header("One portfolio across five tabs")
    st.markdown("""
1. **Overview** shows the current mix, the closest frontier point and the maximum-Sharpe allocation. Switch the chart between volatility and variance. The distance calculation always uses volatility.
2. **Trades** gives share quantities and dollar amounts for each target. Turn off **Allow selling** to calculate the additional cash needed. Short selling allows negative weights and leverage.
3. **Holdings & history** shows the selected dates, credibility weights when enabled, volatility and adjusted prices. Use **Advanced model settings** to change the risk-free rate (enter 5 for 5%), confidence level or frontier resolution.
4. **Risk** shows historical confidence intervals, estimated loss probabilities and the correlation and covariance matrices.
5. **Investment check** tests a candidate against your portfolio. Add a row under **Your holdings** with zero equity and blank shares to include a ticker you do not own. This also makes it eligible for both target allocations.
""")
    with st.expander("Maximum Sharpe and the candidate test", expanded=True):
        st.latex(r"S_p=(\mu_p-r_f)/\sigma_p,\qquad \mu_i>r_f+S_p\sigma_i\rho_{p,i}")
        st.write(
            "Maximum Sharpe seeks the highest estimated excess return per unit of volatility. The app subtracts the entered annual rate directly. Keep rate conventions consistent when comparing results."
        )
        st.write(
            "Select a candidate in Investment check. Its expected return must exceed the threshold on the right for a small allocation to improve model Sharpe, assuming positive portfolio volatility and proportional funding. Low correlation can lower that hurdle. The screen alone cannot determine position size."
        )
    with st.expander("How buys-only funding works"):
        st.latex(
            r"V_{required}=\max\left(V,\max_{i:w_i^*>0}\frac{q_iP_i}{w_i^*}\right)"
        )
        st.write(
            "For a long-only target, each existing position sets a minimum total portfolio size. Subtract current value from the largest required total to get the extra cash. A target of zero for an existing holding is infeasible without selling."
        )
    with st.expander("Confidence intervals and probability of loss"):
        st.latex(r"252\left(\bar r_p\pm t_{1-\alpha/2,n-1}\frac{s_p}{\sqrt n}\right)")
        st.write(
            "The interval estimates uncertainty in the historical annual return using shared daily dates. A higher confidence setting widens it. It does not predict next year’s range of returns or adjust for choosing the portfolio on the same data."
        )
        st.write(
            "For the loss estimate, the app compounds daily portfolio returns within each calendar year. It evaluates zero using a Student t approximation below 30 annual observations and a normal approximation otherwise. Short samples, partial calendar years and changing market conditions limit reliability."
        )


def support():
    st.header("Troubleshooting and data handling")
    for title, body in [
        (
            "Why are positions missing?",
            "Open the holdings list with share counts or labeled equity visible. Only rendered rows can be detected. Check every symbol against the account and add omissions manually. Rescanning can replace your edits.",
        ),
        (
            "Why does the transfer stall?",
            "Wake the hosted app, then try again from Robinhood. Allow Chrome access to sharpeengine.streamlit.app. If the extension shows an exclamation mark, choose Save holdings file and upload the JSON in the dashboard. Local mode requires the bundled server on port 8517.",
        ),
        (
            "Why did the screenshot fail?",
            "Use a clear crop under 12 MB showing tickers and shares. Correct recognition errors manually. SharpeEngine also offers slower EasyOCR and raw debug text. Use the extension’s editable rows when an image is unclear.",
        ),
        (
            "Why is there no trade preview?",
            "Enter up to 100 USD stocks or ETFs. At least two investments including candidates must have usable data. Check symbols, unavailable quotes and overlapping dates. A longer manual period may help with overlap. A very new listing may still lack enough data. A partial portfolio changes all weights.",
        ),
        (
            "What leaves my browser?",
            "The extension reads the active Robinhood page when invoked. Analyze 1 year requests ticker prices from Yahoo Finance. Send & rebalance asks before uploading symbols, shares, equity, prices, price sources and scan time to the hosted Streamlit app. A screenshot upload sends the image you select. Streamlit requests market data by ticker. Local mode runs the app on your computer and still requests prices. No brokerage password is needed.",
        ),
        (
            "Where are my results?",
            "The popup clears when closed. Save a holdings JSON or download the CSV before leaving. Protect those files like a brokerage statement. A CSV is a preview and cannot place an order.",
        ),
    ]:
        with st.expander(title):
            st.write(body)
    st.markdown(
        "[Chrome extension installation instructions](https://developer.chrome.com/docs/extensions/get-started/tutorial/hello-world) · [Open SharpeEngine](https://sharpeengine.streamlit.app/)"
    )
