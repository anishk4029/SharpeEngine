import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from universe import expand, rank_companies, candidates, SNAPSHOT
from optimizer import efficient_frontier, max_sharpe
from rebalance import preview
from credibility import estimate, MODES
from lookback import choose_history


class UniverseTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            100
            * np.cumprod(
                1 + np.random.default_rng(42).normal(0.0005, 0.009, (310, 6)), axis=0
            ),
            columns=list("ABCDEF"),
            index=pd.bdate_range("2024-01-01", periods=310),
        )

    def test_rank(self):
        quotes = [
            dict(
                symbol=t,
                exchange="NYQ",
                quoteType="EQUITY",
                currency="USD",
                marketCap=cap,
            )
            for t, cap in [
                ("BRK-A", 10),
                ("BRK-B", 9),
                ("ABC", 20),
                ("JPM-PC", 30),
                ("XYZ", 1),
            ]
        ]
        quotes.append(dict(quotes[0], symbol="MSFT", exchange="NMS", marketCap=50))
        self.assertEqual(rank_companies(quotes), ["ABC", "BRK-B", "XYZ"])
        self.assertEqual(
            candidates(
                ["BRK-B", "ABC", "XYZ"], {"BRK-A": (1, None), "ABC": (10, None)}
            ),
            ["XYZ"],
        )
        self.assertEqual(len(set(SNAPSHOT)), 30)

    def test_expand(self):
        original = {"A": (1, None), "B": (2, None)}
        saved = original.copy()
        stock = self.data[["A", "B"]]
        data = self.data.copy()
        data.iloc[-1, -1] = np.nan
        data.iloc[:-45, -2] = np.nan
        with patch("universe.candidate_history", return_value=(data, data)):
            pos, adj, close, excluded = expand(original, stock, stock, list("BCDEF"), 5)
        self.assertEqual(original, saved)
        self.assertEqual(list(pos), list("ABCD"))
        self.assertEqual(excluded, ["E", "F"])
        self.assertEqual(pos["C"], (None, 0.0))
        self.assertEqual(list(adj.columns), list(pos))
        for name in MODES:
            mu, cov, _ = estimate(adj, mode=name, selection=choose_history(adj))
            table, total, *_ = preview(
                pos, adj, close, lambda p, r, v: p[0], (mu, cov), cap=0.3, resolution=10
            )
            self.assertAlmostEqual(total, stock.A.iloc[-1] + 2 * stock.B.iloc[-1])
            self.assertEqual(table.loc[table.Ticker == "C", "Current %"].iloc[0], 0.0)
            self.assertIn("New buy", table.Position.values)
            self.assertLessEqual(table["Target %"].max(), 30.0001)

    def test_cap_applies_to_both_plans(self):
        mu = np.array([0.62, 0.06, 0.07, 0.03, 0.05, 0.04])
        cov = np.diag([0.02, 0.03, 0.02, 0.05, 0.07, 0.02])
        for short in [True, False]:
            points = efficient_frontier(mu, cov, 20, short, 0.2)
            self.assertGreater(len(points), 1)
            ms = max_sharpe(mu, cov, 0.04, short, 0.2, points)
            for w in [p["weights"] for p in points] + [ms[0]]:
                self.assertLessEqual(np.abs(w).max(), 0.200001)
                self.assertAlmostEqual(w.sum(), 1.0)
        self.assertIsNone(max_sharpe(mu, cov, 0.9))
        with self.assertRaises(ValueError):
            efficient_frontier(mu, cov, 10, cap=0.15)

    def test_regular_percentage_return(self):
        x = pd.DataFrame({"A": 1.001 ** np.arange(90), "B": 0.999 ** np.arange(90)})
        mu, _, _ = estimate(x, mode="Traditional")
        np.testing.assert_allclose(mu, [0.252, -0.252])

    def test_candidate_outage(self):
        stock = self.data[["A", "B"]]
        pos = dict(A=(1, None), B=(2, None))
        with patch("universe.candidate_history", side_effect=ValueError):
            self.assertEqual(expand(pos, stock, stock, ["C", "D"], 5)[-1], ["C", "D"])
