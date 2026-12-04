import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.stock import Stock
from models.market import Market
from backtesting.evaluator import Evaluator
from indicators.indicator_pipeline import IndicatorPipeline
from strategies.weighted_strategy import WeightedStrategy
from utils.data_slice import DataSlice


def _make_stock(symbol, n=250, seed=0, start_price=100.0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-01", periods=n)
    rets = rng.normal(0.0003, 0.02, n)
    close = start_price * np.cumprod(1 + rets)
    high = close * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.01, n)))
    open_ = close * (1 + rng.normal(0, 0.005, n))
    volume = rng.integers(100_000, 1_000_000, n)
    data = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    return Stock(symbol, data)


def _old_style_evaluate(strategy, market, stock, buy_index):
    """
    Reproduces the ORIGINAL (pre-optimization) Evaluator.evaluate:
    deepcopy the whole stock, reslice to buy_index, recompute every
    indicator from scratch on the slice. Kept here only as a ground
    -truth oracle for the equivalence test below.
    """
    historical_stock = deepcopy(stock)
    historical_stock.set_data(DataSlice.until(stock.data, buy_index))

    index_data = None
    if market is not None:
        buy_date = historical_stock.data.index[-1]
        index_data = market.index_data.loc[:buy_date]

    IndicatorPipeline().calculate(historical_stock, index_data)
    strategy.score(historical_stock, market)

    return historical_stock


class EvaluatorEquivalenceTests(unittest.TestCase):
    """
    The fast Evaluator computes indicators once per stock and slices the
    precomputed values per buy_index, instead of recomputing the whole
    indicator pipeline for every candidate bar. Every indicator is a
    causal (backward-looking) rolling/ewm/shift function, so this must
    be numerically IDENTICAL to the naive recompute-per-index approach,
    never merely similar. This test proves that across many buy indices.
    """

    def setUp(self):
        self.stock = _make_stock("TESTSTOCK", n=250, seed=1)
        index_data = _make_stock("NIFTY", n=250, seed=2, start_price=20000).data
        self.market = Market({"TESTSTOCK": self.stock}, index_data)

    def test_fast_evaluate_matches_naive_recompute_per_index(self):
        fast_stock = _make_stock("TESTSTOCK", n=250, seed=1)
        evaluator = Evaluator(strategy=WeightedStrategy(), market=self.market)
        evaluator.prepare(fast_stock)

        checked = 0
        for buy_index in range(30, len(self.stock.data) - 10, 5):
            expected = _old_style_evaluate(
                WeightedStrategy(), self.market, self.stock, buy_index
            )
            actual = evaluator.evaluate(fast_stock, buy_index)

            checked += 1
            self.assertEqual(actual.score, expected.score)
            self.assertEqual(actual.normalized_score, expected.normalized_score)
            self.assertEqual(actual.grade, expected.grade)
            self.assertEqual(
                actual.data["Close"].iloc[-1],
                expected.data["Close"].iloc[-1],
            )

        self.assertGreater(checked, 20, "sanity check: test actually exercised enough indices")


if __name__ == "__main__":
    unittest.main()
