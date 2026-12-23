import unittest
import numpy as np
import pandas as pd
from rebalance import validate, preview


class Tests(unittest.TestCase):
    def test_preview(self):
        random = np.random.default_rng(25)
        prices = pd.DataFrame(
            100 * np.exp(random.normal(0, 0.015, (253, 3)).cumsum(axis=0)),
            columns=["A", "B", "C"],
        )
        positions = validate(
            [
                dict(symbol="C", shares=3),
                dict(symbol="A", shares=2),
                dict(symbol="B", equity=250),
            ]
        )

        def nearest(points, r, v):
            return min(
                points, key=lambda p: (p["return"] - r) ** 2 + (p["vol"] - v) ** 2
            )

        trades, total, cur, target, *_ = preview(positions, prices, prices, nearest)
        self.assertAlmostEqual(
            total, 250 + 2 * prices.A.iloc[-1] + 3 * prices.C.iloc[-1]
        )
        self.assertAlmostEqual(trades["Target %"].sum(), 100)
        self.assertAlmostEqual(
            trades.loc[trades.Action == "Sell", "Trade USD"].sum(),
            trades.loc[trades.Action == "Buy", "Trade USD"].sum(),
            places=2,
        )
        self.assertTrue((trades["Target shares"] >= 0).all())
        with self.assertRaises(ValueError):
            preview(positions, prices.drop(columns="B"), prices, nearest)

    def test_validation(self):
        for rows in [
            [dict(symbol="A", shares=1)] * 2,
            [dict(symbol="A", shares=1), dict(symbol="B", shares=-1)],
        ]:
            with self.assertRaises(ValueError):
                validate(rows)

    def test_candidate_validation(self):
        rows = [dict(symbol="AAA", shares=3), dict(symbol="BBB", equity=0)]
        with self.assertRaises(ValueError):
            validate(rows)
        self.assertEqual(validate(rows, allow_candidates=True)["BBB"], (None, 0))
        for symbol in (None, "", "AAA"):
            with self.assertRaises(ValueError):
                validate(
                    [rows[0], dict(symbol=symbol, equity=0)], allow_candidates=True
                )

    def test_funding_and_short_targets(self):
        from rebalance import trade_table

        spot = pd.Series([10.0, 20.0], index=["AAA", "BBB"])
        qty = np.array([8.0, 1.0])

        def table(w, **kwargs):
            return trade_table(list(spot.index), qty, spot, {"weights": w}, **kwargs)

        funded = table([0.5, 0.5], sell=False)
        self.assertAlmostEqual(funded["Trade USD"].sum(), 60.0)
        self.assertNotIn("Sell", set(funded.Action))
        self.assertIsNone(table([0.0, 1.0], sell=False))
        short = table([1.2, -0.2], short=True).set_index("Ticker")
        self.assertAlmostEqual(short.loc["BBB", "Target shares"], -1.0)
        self.assertAlmostEqual(short.loc["BBB", "Trade shares"], 2.0)
        self.assertAlmostEqual(short.loc["AAA", "Trade USD"], 40.0)
