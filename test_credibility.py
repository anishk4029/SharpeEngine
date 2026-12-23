import unittest
import numpy as np
import pandas as pd
from credibility import estimate, weights


class CredibilityTests(unittest.TestCase):
    def setUp(self):
        x = np.tile([-0.01, 0.01], 252)
        self.df = pd.DataFrame(
            {"A": 100 * np.exp(x.cumsum()), "B": 100 * np.exp((3 * x).cumsum())}
        )

    def test_decay(self):
        a = weights(505, 252)
        self.assertAlmostEqual(a[-253] / a[-1], 0.5)
        self.assertAlmostEqual(a[0] / a[-1], 0.25)
        self.assertAlmostEqual(a.sum(), 1.0)

    def test_shrinkage(self):
        mu, cov, d = estimate(self.df)
        self.assertLess(d.Credibility[1], d.Credibility[0])
        self.assertTrue((d.Credibility.between(0, 1)).all())
        self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(), -1e-10)
        self.assertTrue((abs(mu - 0.07) <= abs(d["Raw return"] - 0.07)).all())
        self.assertTrue(np.allclose(mu, d["Adjusted return"]))

    def test_separate_history(self):
        full = estimate(self.df)[2]
        self.df.loc[:200, "B"] = np.nan
        _, _, d = estimate(self.df, overrides={"B": 42})
        self.assertEqual(d.Days.tolist(), [503, 302])
        self.assertAlmostEqual(full.Credibility[0], d.Credibility[0])
        self.assertLess(d["Effective days"][1], full["Effective days"][1])
        with self.assertRaises(ValueError):
            estimate(self.df.tail(30))

    def test_four_modes(self):
        from credibility import MODES

        sample = pd.DataFrame(
            np.exp(
                np.random.default_rng(8).normal(0.001, 0.02, (400, 3)).cumsum(axis=0)
            )
        )
        raw, ewma, buhl, both = [
            estimate(sample, mode=m, shared_only=True) for m in MODES
        ]
        daily = sample.pct_change(fill_method=None).dropna()
        np.testing.assert_allclose(raw[0], daily.mean().values * 252)
        np.testing.assert_allclose(raw[1], daily.cov().values * 252)
        np.testing.assert_allclose(raw[1], buhl[1])
        np.testing.assert_allclose(ewma[1], both[1])
        self.assertFalse(np.allclose(ewma[1], raw[1]))
        for plain, adjusted in [(raw, buhl), (ewma, both)]:
            z = adjusted[2].Credibility.to_numpy()
            np.testing.assert_allclose(adjusted[0], z * plain[0] + (1 - z) * 0.07)
            self.assertTrue((plain[2].Credibility == 1).all())
            self.assertTrue((z < 1).all())
        np.testing.assert_allclose(
            estimate(sample, mode="Bühlmann only", overrides={0: 24})[0], buhl[0]
        )
        np.testing.assert_allclose(
            estimate(sample, mode="EWMA only", prior=0.4)[0], ewma[0]
        )

    def test_history_alignment(self):
        from credibility import MODES

        self.df.loc[:200, "B"] = np.nan
        for mode in MODES:
            details = estimate(self.df, mode=mode, shared_only=True)[2]
            self.assertEqual(details.Days.tolist(), [302, 302])
