import unittest
import numpy as np
import pandas as pd
from rebalance import align_prices
from lookback import choose_history


class PriceAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.symbols = ("GOOGL", "VOO")
        history = pd.DataFrame(
            np.arange(200).reshape(100, 2) + 100.0,
            columns=self.symbols,
            index=pd.bdate_range(end="2026-12-22", periods=100),
        )
        self.df = pd.concat({"Close": history, "Adj Close": history}, axis=1)

    def test_empty_final_session(self):
        self.df.iloc[-1] = np.nan
        adj, close = align_prices(self.df, self.symbols)
        self.assertTrue(adj.index.equals(close.index))
        self.assertEqual(close.index[-1], pd.Timestamp("2026-12-21"))
        self.assertIn("2026-12-21", close.attrs["date_notice"])
        self.assertEqual(choose_history(adj)[0], {"GOOGL": 98, "VOO": 98})

    def test_one_lagging_quote(self):
        self.df.loc[self.df.index[-1], ("Adj Close", "GOOGL")] = np.nan
        adj, close = align_prices(self.df, self.symbols)
        self.assertIn("GOOGL", close.attrs["date_notice"])
        self.assertEqual(adj.index[-1], self.df.index[-2])
        self.assertEqual(close.iloc[-1]["VOO"], self.df["Close"]["VOO"].iloc[-2])

    def test_stale_symbol_blocks_preview(self):
        self.df.iloc[-2:, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "GOOGL"):
            align_prices(self.df, self.symbols)

    def test_interior_gaps_are_not_bridged(self):
        self.df.iloc[-5] = np.nan
        adj, close = align_prices(self.df, self.symbols)
        self.assertNotIn("date_notice", close.attrs)
        self.assertEqual(choose_history(adj)[0]["GOOGL"], 97)

    def test_short_history_reports_count(self):
        adj, close = align_prices(self.df.tail(60), self.symbols)
        with self.assertRaisesRegex(ValueError, "GOOGL returned 59"):
            choose_history(adj)

    def test_empty_download(self):
        with self.assertRaisesRegex(ValueError, "No closing prices"):
            align_prices(self.df * np.nan, self.symbols)
