import unittest
import numpy as np
import pandas as pd
from rebalance import current_quotes, valuation_prices, validate, preview
from credibility import estimate, MODES


class QuoteTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(
                symbol="GOOGL", shares=2.5, equity=700, price=300.1, source="Robinhood"
            ),
            dict(symbol="VOO", shares=4, equity=2400, source="Robinhood implied"),
            dict(symbol="AAPL", shares=None, equity=750, price=250, source="Manual"),
        ]
        self.pos = validate(self.rows)
        self.close = pd.DataFrame(
            100 * np.exp(np.random.default_rng(12).normal(0, 0.01, (300, 3)).cumsum(0)),
            columns=list(self.pos),
        )

    def test_valuation_does_not_change_history(self):
        q, s = current_quotes(self.pos, self.rows, self.rows, True)
        self.assertEqual(q, {"GOOGL": 300.1, "VOO": 600.0, "AAPL": 250.0})
        self.assertEqual(s["VOO"], "Robinhood equity ÷ shares")
        before = self.close.copy()
        spot = valuation_prices(self.close, q)
        for mode in MODES:
            model = estimate(self.close, mode=mode)[:2]
            table, total, cur, *_ = preview(
                self.pos,
                self.close,
                self.close,
                lambda points, r, v: points[0],
                model,
                valuation=spot,
                resolution=10,
            )
            self.assertAlmostEqual(total, 3900.25)
            self.assertEqual(table.set_index("Ticker")["Price USD"].to_dict(), q)
            self.assertAlmostEqual(
                table.set_index("Ticker").loc["AAPL", "Held shares"], 3
            )
            self.assertAlmostEqual(
                cur["return"], np.array([750.25, 2400, 750]) @ model[0] / total
            )
        pd.testing.assert_frame_equal(before, self.close)

    def test_edited_and_missing_quotes(self):
        rows = [
            dict(self.rows[0], price=301),
            dict(self.rows[1], shares=5),
            self.rows[2],
        ]
        q, s = current_quotes(validate(rows), rows, self.rows, True)
        self.assertEqual(s["GOOGL"], "Manual")
        self.assertNotIn("VOO", q)
        self.assertEqual(
            valuation_prices(self.close, q)["VOO"], self.close.iloc[-1]["VOO"]
        )

    def test_invalid_quote(self):
        for val in (0, -2, True, float("nan"), float("inf"), "9"):
            with self.assertRaises(ValueError):
                validate([dict(self.rows[0], price=val), self.rows[1]])

    def test_old_file(self):
        rows = [
            dict(symbol="GOOGL", shares=2, equity=240),
            dict(symbol="VOO", shares=5),
        ]
        q, s = current_quotes(validate(rows), rows, rows, False)
        self.assertFalse(q)
        self.assertEqual(set(s.values()), {"Yahoo close"})
