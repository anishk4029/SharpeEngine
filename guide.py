"""Self-contained guide. No portfolio or quote requests on this route."""
import json
import math
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SAMPLE = {"sample": True, "rows": [
    {"symbol":s, "shares":q, "equity":v} for s,q,v in
    (("VOO",10,5200),("NVDA",20,2800),("AAPL",5,1100),("MSFT",2,900))]}


def go(view):
    st.session_state.open_rebalancer = view == "rebalance"
    st.query_params["view"] = view
    st.rerun()


def show_guide():
    st.caption("SHARPEENGINE   /   USER GUIDE")
    st.title("From holdings to a trade preview")
    st.markdown("See how your portfolio is allocated, test how different assumptions change the weights, and read a trade preview. **SharpeEngine never submits orders.**")
    with st.sidebar:
        st.subheader("SharpeEngine")
        if st.button("Open four-model rebalancer", type="primary"):
            go("rebalance")
        if st.button("Open full dashboard"):
            go("full")
        st.caption("Starting a new view can clear edits. Save any results you want to keep.")
    quick,models,maths,full,help_tab = st.tabs([
        "Walkthrough", "Four models", "How it works", "Full dashboard", "Help & privacy"])
    with quick:
        left,right=st.columns([1.7,1],gap="large")
        with left:
            st.subheader("One fund, two different trades")
            video=ROOT/"SharpeEngine-Walkthrough.mp4"
            if video.exists():
                st.caption("65-second demo · Follow VOO across the four models and see why a buy can turn into a sell.")
                st.video(str(video))
            st.caption("Fictional holdings and simulated prices. The app will use available market data, so your results will differ.")
            if (ROOT/"transcript.txt").exists():
                with st.expander("Video transcript and chapter times"):
                    st.text((ROOT/"transcript.txt").read_text())
        with right:
            st.subheader("Try it without an account")
            st.write("Download the sample below. Open the rebalancer and drop the JSON file into the uploader. No extension or brokerage login is needed.")
            st.download_button("Download sample holdings", json.dumps(SAMPLE,indent=2),
                               "SharpeEngine-sample.json","application/json",type="primary")
            if st.button("Start the rebalancer →"):
                go("rebalance")
            st.divider()
            st.markdown("**Using Chrome on desktop?**")
            extension=ROOT/"Portfolio-Lens.zip"
            if extension.exists():
                st.download_button("Download Chrome extension",extension.read_bytes(),extension.name,"application/zip")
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
**From Robinhood** · Open **Investing → Stocks & ETFs** with shares or equity visible, then open the extension. Click **Rescan** after the page loads. Only displayed rows can be read. Count your positions and check each one against Robinhood.

**From a screenshot** · Select **Use screenshot** or open the rebalancer directly. Upload a cropped PNG or JPEG showing ticker symbols and share counts. Check the recognized rows against the image and tick the verification box. Remove balances, names and account identifiers before uploading.

**From scratch** · In the extension, expand **Review holdings**. Enter one line per stock in the order *ticker, shares, total dollar value*. Leave an unknown field empty. Use plain numbers, without thousands separators.
""")
        st.code("VOO, 10, 5200\nNVDA, 20\nAAPL, , 1100",language=None)
        st.write("VOO has both fields. NVDA has shares only. AAPL has equity only. The rebalancer uses shares first and prices them at the latest available close. It estimates missing shares by dividing equity by that close. Combine duplicate tickers before importing.")
        st.subheader("2  ·  Choose a snapshot or a rebalance")
        st.markdown("""
- **Update allocation** shows portfolio value, position weights and concentration when every row has equity. **Try sample** loads fictional values.
- **Analyze 1 year** requests prices for the symbols and estimates annualized return, volatility and Sharpe using today’s weights. For a 5% annual risk-free rate, enter **5** here. A snapshot omits the timing of your actual trades and deposits.
- **Send & rebalance** asks you to confirm the transfer, then opens the hosted app. Review the imported table. Leave **Automatic lookback** on for a first run. The extension’s one-year summary can differ because the website selects history separately for each stock.
""")
        st.subheader("3  ·  Read the trade preview")
        st.markdown("""
Start with the **price date**. Read **Action** together with **Trade shares** and **Trade USD**. **Target shares** is the balance after the hypothetical change.

For example, suppose you own 10 shares at 50 dollars in a 2,000-dollar portfolio. That holding accounts for 25%. A target of 20% means 400 dollars, or 8 shares. The row would say **Sell 2**, worth **100 dollars**.
""")
        st.table([{"Action":"Sell","Ticker":"EXAMPLE","Trade shares":2,"Trade USD":100,"Held shares":10,"Target shares":8,"Current %":25,"Target %":20}])
        st.write("Select **Compare all four models**. In Trade dollars, positive values mean buys and negative values mean sells. Switch to Target weights to compare allocations. Each column is a separate plan. Download the selected preview or the full comparison as a CSV.")
        st.info("If one model says buy and another says sell, inspect the estimates and dates first. Large differences tell you the result is sensitive to assumptions.")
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
            st.write("Move the slider to change how much of a fictional stock’s own return estimate the model keeps. This example leaves your portfolio untouched.")
            z=st.slider("Weight on the stock’s own history (%)",0,100,25,5)/100
            x,y=st.columns(2)
            raw=x.number_input("Stock’s annualized return (%)",-90.,200.,20.)
            base=y.number_input("Baseline return (%)",-90.,100.,7.)
            result=math.expm1(z*math.log1p(raw/100)+(1-z)*math.log1p(base/100))
            a,b,c=st.columns(3)
            a.metric("Stock weight",f"{z:.0%}")
            b.metric("Baseline weight",f"{1-z:.0%}")
            c.metric("Blended annual return",f"{result:.2%}")
            st.caption("The model blends log returns before converting back to percentages. Credibility measures reliance on experience. It gives no probability of profit.")
        st.subheader("Advanced model settings")
        st.markdown("""
- **EWMA half-life** defaults to 252 trading days. Shorten it to emphasize recent moves in both mean and risk. Each holding’s optional override changes its own mean and credibility calculation. Covariance keeps the global half-life.
- **Baseline annual return** defaults to 7%. It is the assumed return for a holding with zero credibility. It is separate from the risk-free rate.
- **Annual log drift spread** defaults to 10 percentage points. This describes how much underlying annual log means are assumed to differ across stocks. A larger spread gives individual experience more influence. It is distinct from day-to-day volatility.
- **Automatic lookback** applies the same selection rule before each model. Turn it off to select 1, 3, 5 or 10 years. Clear **Use shared dates for all means** if older holdings should retain more history than newer ones.
""")
        st.warning("The settings are illustrative. The four columns compare estimates on historical data. They do not establish which model will perform best on unseen data.")
    with maths:
        explain()
    with full:
        dashboard()
    with help_tab:
        support()


def explain():
    st.header("How the model turns prices into a plan")
    st.write("The central idea is diversification. Two investments can each be volatile yet offset some of each other’s movements. SharpeEngine estimates how they move together, then searches for combinations that meet return targets with less estimated risk.")
    with st.container(border=True):
        st.subheader("Try changing the correlation")
        rho=st.slider("Correlation between the two assets", -1.,1.,.3,.05)
        vol=.2*math.sqrt((1+rho)/2)
        st.metric("Annual volatility of a 50/50 mix", f"{vol:.1%}")
        st.caption("Both assets have 20% volatility in this illustration. At +1, they move together and mixing them gives no volatility reduction. At zero, the mix has about 14.1% volatility. Real correlations change.")
    st.subheader("1  ·  Value the holdings")
    st.write("For each holding, multiply shares by its latest closing price. Divide by the total to get its weight. Historical estimation uses adjusted closes to account for splits and distributions. Quotes can be delayed and cached for up to five minutes in Streamlit.")
    st.latex(r"V=\sum_i q_iP_i,\qquad w_i=q_iP_i/V,\qquad r_{it}=\ln(P^{adj}_{it}/P^{adj}_{i,t-1})")
    st.write("A log return measures proportional growth. Log returns add over time for a single asset. The model approximates a portfolio’s daily return with a weighted sum of asset log returns. Replaying today’s weights misses trades, cash flows and changes in holdings.")
    st.subheader("2  ·  Decide how far back to look")
    st.markdown("""
**Automatic lookback** starts with 252 valid daily returns or all available returns for a newer listing. It considers up to ten years. The most recent year’s variance stays fixed while the selector tests progressively longer windows.

A noisy estimate generally needs more data. Older data also adds less information when its weight decays. The selector stops at the first eligible window reaching **50% selection weight** or **95% of the weight available over the full history**, whichever threshold is lower. If the maximum weight is 30%, the threshold is 28.5%.

All four models receive the same dates for each stock. Risk uses dates shared by all holdings over the longest selected span. The app needs at least 60 shared daily returns. A new listing can shorten the common risk history.
""")
    with st.expander("Selection weight and effective days"):
        st.latex(r"a_t=\frac{2^{-t/h}}{\sum_j 2^{-j/h}},\quad n_{eff}=\frac{1}{\sum_t a_t^2},\quad Z=\frac{n_{eff}}{n_{eff}+K}")
        st.write("Age t counts valid observations backward from today. For selection, h is fixed at 252 and K is recent daily variance divided by (0.10/252)². Equal weights give one effective day per observation. Concentrated weights reduce effective days. This approximation assumes independent observations of comparable variance.")
        st.write("Selection weight determines when to stop. Final credibility determines how much of a stock’s estimated return to retain. The two can differ because the final estimate uses the chosen window and model settings.")
    st.subheader("3  ·  Estimate returns and uncertainty")
    st.write("EWMA stands for exponentially weighted moving average. It reacts to new conditions faster but can amplify recent noise. Credibility dampens noisy return estimates by blending them with a common baseline. A poor baseline can bias every estimate.")
    st.latex(r"K_i=\frac{s_i^2}{(\tau/252)^2},\qquad \mu_i=Z_i(252\bar r_i)+(1-Z_i)\ln(1+b)")
    st.write("Here s² is the weighted daily sample variance, τ is the assumed spread of annual log means, and b is the compounded annual baseline. The classical Bühlmann formula uses expected process variance divided by variance of hypothetical means. SharpeEngine substitutes an individual variance estimate and an assumed spread. It does not fit both components to a population of stocks.")
    st.write("Models without credibility use the annualized sample mean directly. The rebalancer converts log estimates to compounded returns with exp(μ) − 1. For example, 25% annual log growth equals about 28.40% compounded growth.")
    with st.expander("Covariance, volatility and annualization"):
        st.latex(r"\Sigma=252\,\frac{\sum_t a_t(r_t-\bar r)(r_t-\bar r)^\top}{1-\sum_t a_t^2}")
        st.latex(r"\mu_p=w^\top\mu,\qquad \sigma_p=\sqrt{w^\top\Sigma w}")
        st.write("The diagonal measures each asset’s variance. Off-diagonal terms capture co-movement. The correction in the denominator becomes the familiar sample variance correction with equal weights. Annualization assumes 252 trading days and negligible serial covariance. Concentration, extreme losses and sudden market shifts can escape these estimates.")
    st.subheader("4  ·  Find the frontier")
    st.latex(r"\min_w w^\top\Sigma w\quad\text{subject to}\quad w^\top\mu\ge R,\quad\sum_iw_i=1,\quad w_i\ge0")
    st.write("For each of 100 target returns, the rebalancer uses SciPy’s SLSQP solver to search for the lowest variance it can achieve. The constraints keep the portfolio fully invested across imported assets, without short positions. Only feasible results are considered. Several target levels may lead to the same mix.")
    st.write("On the rebalancer chart, right means higher volatility and up means a higher estimated annual log return. The solid curve represents the selected model. Dotted curves show alternatives. Current and Target refer to the solid curve’s assumptions.")
    st.latex(r"d^2=(\mu_{target}-\mu_{current})^2+(\sigma_{target}-\sigma_{current})^2")
    st.write("The nearest feasible point minimizes this distance on the sampled frontier. Both axes use decimal units. A one percentage point change in either axis contributes equally. Similar risk and return can still require very different holdings.")
    st.subheader("5  ·  Translate weights into shares")
    st.latex(r"\Delta_i=Vw_i^{target}-q_iP_i,\qquad \Delta q_i=\Delta_i/P_i")
    st.write("Positive changes become buys, negative changes become sells, and changes below half a cent are treated as holds in the rebalancer. Sales fund purchases under the model. Actual prices, rounding, fractional share availability, taxes, spreads and fees can change the result.")
    st.warning("The lookback thresholds and baseline assumptions are heuristics. The app optimizes estimates from the past. It does not establish future performance, minimize taxes or measure your personal suitability for risk.")
    st.markdown("[SOA credibility study note](https://www.soa.org/globalassets/assets/files/edu/c-21-01.pdf) · [SharpeEngine source and tests](https://github.com/anishk4029/SharpeEngine)")


def dashboard():
    st.header("When to use the full dashboard")
    st.write("Use the full dashboard to explore an additional ticker, change selling constraints, check confidence intervals or compare the nearest portfolio with the maximum-Sharpe mix. This view has its own inputs and uses equal-weighted observations within selected windows.")
    st.markdown("""
1. Enter a comma-separated ticker list. Include any new candidate here, then give it **zero dollars** under **Current Portfolio** if you do not own it. Replace the example 1,000-dollar balances with your actual position values.
2. Keep automatic lookback on or set annual return periods manually. Manual mode requests an extra starting year for price comparisons. Inspect missing tickers, closing prices, volatilities and the correlation matrix.
3. Enter the risk-free rate as a decimal. Use **0.05** for 5%. Adjust the grid from 10 to 100 points to trade speed for finer spacing. The chart here uses **variance**, while the closest-point calculation uses volatility.
4. Review both rebalancing tables. Allow selling to move capital between positions. Disable selling to estimate how much additional cash would be needed. Short selling allows negative weights and can produce leverage. Leave it off for a long-only comparison.
""")
    with st.expander("Maximum Sharpe and the candidate test",expanded=True):
        st.latex(r"S_p=(\mu_p-r_f)/\sigma_p,\qquad \mu_i>r_f+S_p\sigma_i\rho_{p,i}")
        st.write("Maximum Sharpe seeks the highest estimated excess log return per unit of volatility. The app subtracts the entered annual rate directly. Keep rate conventions consistent when comparing results.")
        st.write("Select a candidate at the bottom. Its expected return must exceed the threshold on the right for a small allocation to improve model Sharpe, assuming positive portfolio volatility and proportional funding. Low correlation can lower that hurdle. The screen alone cannot determine position size.")
    with st.expander("How buys-only funding works"):
        st.latex(r"V_{required}=\max\left(V,\max_{i:w_i^*>0}\frac{q_iP_i}{w_i^*}\right)")
        st.write("For a long-only target, each existing position sets a minimum total portfolio size. Subtract current value from the largest required total to get the extra cash. A target of zero for an existing holding is infeasible without selling.")
    with st.expander("Confidence intervals and probability of loss"):
        st.latex(r"252\left(\bar r_p\pm t_{1-\alpha/2,n-1}\frac{s_p}{\sqrt n}\right)")
        st.write("The interval estimates uncertainty in the historical annualized mean log return using shared daily dates. A higher confidence setting widens it. It does not predict next year’s range of returns or adjust for choosing the portfolio on the same data.")
        st.write("For the loss estimate, the app sums daily portfolio log returns by calendar year and converts to simple returns. It evaluates zero using a Student t approximation below 30 annual observations and a normal approximation otherwise. Short samples, partial calendar years and changing market conditions limit reliability.")


def support():
    st.header("Troubleshooting and data handling")
    for title,body in [
        ("Why are positions missing?", "Open the holdings list with share counts or labeled equity visible. Only rendered rows can be detected. Check every symbol against the account and add omissions manually. Rescanning can replace your edits."),
        ("Why does the transfer stall?", "Wake the hosted app, then try again from Robinhood. Allow Chrome access to sharpeengine.streamlit.app. If the extension shows an exclamation mark, choose Save holdings file and upload the JSON in the rebalancer. Local mode requires the bundled server on port 8517."),
        ("Why did the screenshot fail?", "Use a clear crop under 12 MB showing tickers and shares. Correct recognition errors manually. The full dashboard also offers slower EasyOCR and raw debug text. Use the extension’s editable rows when an image is unclear."),
        ("Why is there no trade preview?", "Use 2–100 distinct USD stocks or ETFs with positive shares or equity. Check symbols, unavailable quotes and overlapping dates. A longer manual period may help with overlap. A very new listing may still lack enough data. A partial portfolio changes all weights."),
        ("What leaves my browser?", "The extension reads the active Robinhood page when invoked. Analyze 1 year requests ticker prices from Yahoo Finance. Send & rebalance asks before uploading symbols, shares and equity to the hosted Streamlit app. A screenshot upload sends the image you select. Streamlit requests market data by ticker. Local mode runs the app on your computer and still requests prices. No brokerage password is needed."),
        ("Where are my results?", "The popup clears when closed. Save a holdings JSON or download the CSV before leaving. Protect those files like a brokerage statement. A CSV is a preview and cannot place an order.")]:
        with st.expander(title):
            st.write(body)
    st.markdown("[Chrome extension installation instructions](https://developer.chrome.com/docs/extensions/get-started/tutorial/hello-world) · [Open the hosted rebalancer](https://sharpeengine.streamlit.app/?view=rebalance)")
