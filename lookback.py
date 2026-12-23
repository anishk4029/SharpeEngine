"""Choose return histories before fitting any of the four frontier models."""

import numpy as np
import pandas as pd

YEAR = 252
MIN_SHARED = 60


def choose_history(prices):
    """Return per-symbol daily return counts, common risk dates and an audit table.

    Hold process variance fixed while adding older observations. Otherwise a
    historically calm period could look useful simply because it lowers K.
    """
    if (
        prices.empty
        or not prices.index.is_monotonic_increasing
        or not prices.index.is_unique
        or not prices.columns.is_unique
    ):
        raise ValueError("Expected one price per symbol and date, oldest first.")
    if (prices <= 0).any().any() or np.isinf(prices.values).any():
        raise ValueError("Check for invalid adjusted prices.")
    prices = prices.loc[prices.index[-1] - pd.DateOffset(years=10) :]
    returns = prices.pct_change(fill_method=None)
    counts, rows, starts = {}, [], []
    for symbol in prices:
        x = returns[symbol].dropna()
        if len(x) < MIN_SHARED:
            raise ValueError(
                f"{symbol} returned {len(x)} valid daily returns. At least {MIN_SHARED} are required. Retry prices or check the available history."
            )
        if x.index[-1] != prices.index[-1]:
            raise ValueError(
                f"{symbol} is missing a price needed to calculate the daily return for {prices.index[-1]:%Y-%m-%d}. Retry prices."
            )
        # Pilot volatility uses the last trading year or all available returns.
        k = x.tail(YEAR).var() / (0.10 / YEAR) ** 2
        age = np.arange(len(x))
        a = np.exp2(-age / YEAR)
        effective = a.cumsum() ** 2 / (a * a).cumsum()
        z = effective / (effective + k)
        threshold = min(0.50, 0.95 * z[-1])
        count = max(min(YEAR, len(x)), int(np.searchsorted(z, threshold)) + 1)
        if len(x) <= YEAR:
            reason = "All available history"
        elif z[count - 1] >= 0.50:
            reason = "Reached 50% weight"
        else:
            reason = "Older data adds little weight"
        counts[symbol] = count
        starts.append(x.index[-count])
        rows.append(
            [
                symbol,
                x.index[-count].date(),
                x.index[-1].date(),
                count,
                effective[count - 1],
                z[count - 1],
                reason,
            ]
        )
    common = returns.loc[min(starts) :].dropna()
    if len(common) < MIN_SHARED:
        raise ValueError(
            "The selected histories need at least 60 shared daily returns for risk."
        )
    report = pd.DataFrame(
        rows,
        columns=[
            "Ticker",
            "First return",
            "Last return",
            "Trading days",
            "Effective days",
            "Selection weight",
            "Reason",
        ],
    )
    return counts, common, report


def show_history(st, common, report):
    st.subheader("History selected for each holding")
    st.caption(
        f"Return estimates use the dates below. Portfolio risk uses {len(common):,} shared daily returns "
        f"from {common.index[0]:%Y-%m-%d} to {common.index[-1]:%Y-%m-%d}."
    )
    st.dataframe(
        report.style.format({"Effective days": "{:.0f}", "Selection weight": "{:.1%}"}),
        hide_index=True,
    )
    with st.expander("How was history selected?"):
        st.write(
            "We start with one trading year or all available data for newer listings. "
            "More volatile stocks generally need more observations. We stop when the selection weight "
            "reaches 50% or 95% of the weight attainable with up to ten years of data, whichever comes first."
        )
        st.write(
            "The selection weight uses recent daily variance, a 10 percentage point annual return spread "
            "and a 252-day half-life. It measures how much information older prices add under these assumptions. "
            "It is separate from the final model’s credibility and does not predict the chance of a gain."
        )
        st.caption(
            "This is a rule of thumb. All models use the same selected dates. Risk uses overlapping "
            "observations over the longest selected window. Manual mode lets you choose a different period."
        )
