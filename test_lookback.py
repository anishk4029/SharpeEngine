import unittest
import numpy as np
import pandas as pd
from lookback import choose_history
from credibility import estimate, MODES


class HistoryTests(unittest.TestCase):
    def setUp(self):
        x = np.random.default_rng(51).normal(size=(2200, 3)) * [0.004, 0.012, 0.035]
        self.prices = pd.DataFrame(
            100 * np.exp(x.cumsum(0)),
            columns=["A", "B", "C"],
            index=pd.bdate_range("2017-01-01", periods=len(x)),
        )

    def test_volatility_and_recent_change(self):
        counts, shared, _ = choose_history(self.prices)
        self.assertEqual(counts["A"], 252)
        self.assertLess(counts["A"], counts["B"])
        self.assertLess(counts["B"], counts["C"])
        self.assertEqual(len(shared), counts["C"])
        changed = self.prices.copy()
        changed.loc[changed.index[-252:], "A"] *= np.exp(0.04 * np.sin(np.arange(252)))
        self.assertGreater(choose_history(changed)[0]["A"], counts["A"])

    def test_short_history_and_gaps(self):
        self.prices.iloc[:-101, 2] = np.nan
        self.prices.iloc[-30, 1] = np.nan
        counts, common, _ = choose_history(self.prices)
        self.assertEqual(counts["C"], 100)
        self.assertEqual(len(common), 98)
        self.assertGreater(counts["B"], 100)
        with self.assertRaises(ValueError):
            choose_history(self.prices.tail(60))
        self.prices.iloc[-1, 2] = np.nan
        with self.assertRaises(ValueError):
            choose_history(self.prices)

    def test_model_inputs(self):
        sel = choose_history(self.prices)
        for mode in MODES:
            mu, cov, details = estimate(self.prices, mode=mode, selection=sel)
            self.assertEqual(details.Days.tolist(), list(sel[0].values()))
            self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(), -1e-10)
            if mode == "Traditional":
                np.testing.assert_allclose(cov, sel[1].cov() * 252)
                self.assertAlmostEqual(
                    mu[0],
                    self.prices.A.pct_change(fill_method=None).tail(252).mean() * 252,
                )

    def test_flat(self):
        self.prices["A"] = 100.0
        self.assertEqual(choose_history(self.prices)[0]["A"], 252)
