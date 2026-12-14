import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backtesting.risk_metrics import RiskMetrics
from backtesting.trade import Trade
from models.market import Market


class CagrTests(unittest.TestCase):
    def test_doubling_over_one_year_is_100_percent_cagr(self):
        start = pd.Timestamp("2023-01-01")
        end = pd.Timestamp("2024-01-01")
        cagr = RiskMetrics.cagr(100.0, start, end)
        self.assertAlmostEqual(cagr, 100.0, places=0)

    def test_doubling_over_two_years_is_roughly_41_percent_cagr(self):
        start = pd.Timestamp("2022-01-01")
        end = pd.Timestamp("2024-01-01")
        cagr = RiskMetrics.cagr(100.0, start, end)
        # sqrt(2) - 1 ~= 41.4%
        self.assertAlmostEqual(cagr, 41.4, delta=0.5)

    def test_zero_or_missing_span_returns_zero(self):
        self.assertEqual(RiskMetrics.cagr(50.0, None, None), 0.0)


class SharpeTests(unittest.TestCase):
    def _trade(self, buy, sell, ret):
        return Trade("AAA", pd.Timestamp(buy), pd.Timestamp(sell), 100, 100, ret)

    def test_zero_variance_returns_zero_sharpe(self):
        trades = [
            self._trade("2023-01-01", "2023-01-05", 2.0),
            self._trade("2023-02-01", "2023-02-05", 2.0),
        ]
        sharpe = RiskMetrics.sharpe_ratio(
            trades, pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31")
        )
        self.assertEqual(sharpe, 0.0)

    def test_positive_mean_return_gives_positive_sharpe(self):
        trades = [
            self._trade("2023-01-01", "2023-01-05", 5.0),
            self._trade("2023-02-01", "2023-02-05", 3.0),
            self._trade("2023-03-01", "2023-03-05", 4.0),
            self._trade("2023-04-01", "2023-04-05", 6.0),
        ]
        sharpe = RiskMetrics.sharpe_ratio(
            trades, pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31")
        )
        self.assertGreater(sharpe, 0)

    def test_fewer_than_two_trades_returns_zero(self):
        trades = [self._trade("2023-01-01", "2023-01-05", 5.0)]
        sharpe = RiskMetrics.sharpe_ratio(
            trades, pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31")
        )
        self.assertEqual(sharpe, 0.0)


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_return_matches_simple_buy_and_hold(self):
        dates = pd.bdate_range("2023-01-01", periods=100)
        index_data = pd.DataFrame(
            {
                "Open": range(100), "High": range(100), "Low": range(100),
                "Close": [100 + i for i in range(100)],  # 100 -> 199
                "Volume": [1000] * 100,
            },
            index=dates,
        )
        market = Market({}, index_data, total_return_index_data=index_data)

        bench = market.benchmark_return(dates[10], dates[90])
        expected = ((index_data["Close"].iloc[90] - index_data["Close"].iloc[10])
                    / index_data["Close"].iloc[10]) * 100
        self.assertAlmostEqual(bench, expected, places=6)


if __name__ == "__main__":
    unittest.main()
