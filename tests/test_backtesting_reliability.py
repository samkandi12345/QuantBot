import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import config.settings as settings
from backtesting.portfolio import Portfolio
from backtesting.simulator import Simulator
from backtesting.trade import Trade
from models.stock import Stock
from utils.rolling_time_split import RollingTimeSplit


class PortfolioTimingTests(unittest.TestCase):
    def test_open_positions_cannot_use_unrealized_proceeds(self):
        portfolio = Portfolio(starting_capital=100_000)
        first = Trade("AAA", pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-10"), 100, 110, 10)
        second = Trade("BBB", pd.Timestamp("2025-01-03"), pd.Timestamp("2025-01-09"), 100, 110, 10)

        portfolio.open_position(first)
        portfolio.open_position(second)

        self.assertEqual(portfolio.cash, 81_000)
        self.assertEqual(
            portfolio.open_positions[1]["invested_amount"], 9_000,
            "The second position must use available cash, not first trade's future profit."
        )


class DailyExitPolicyTests(unittest.TestCase):
    def setUp(self):
        self.original_priority = settings.INTRADAY_EXIT_PRIORITY
        self.original_atr = settings.USE_ATR_EXITS
        settings.USE_ATR_EXITS = True

        data = pd.DataFrame(
            {
                "Open": [100, 100],
                "High": [100, 115],
                "Low": [100, 85],
                "Close": [100, 100],
                "Volume": [1_000, 1_000],
            },
            index=pd.to_datetime(["2025-01-01", "2025-01-02"]),
        )
        self.stock = Stock("AAA", data)
        self.stock.add_indicator("ATR_14", pd.Series([5, 5], index=data.index))

    def tearDown(self):
        settings.INTRADAY_EXIT_PRIORITY = self.original_priority
        settings.USE_ATR_EXITS = self.original_atr

    def test_stop_priority_when_both_exit_levels_are_touched(self):
        settings.INTRADAY_EXIT_PRIORITY = "stop_loss"
        trade = Simulator().simulate_trade(self.stock, signal_index=0, holding_period=1)
        self.assertEqual(trade.exit_reason, "STOP_LOSS")

    def test_target_priority_when_configured(self):
        settings.INTRADAY_EXIT_PRIORITY = "take_profit"
        trade = Simulator().simulate_trade(self.stock, signal_index=0, holding_period=1)
        self.assertEqual(trade.exit_reason, "TAKE_PROFIT")


class RollingSplitTests(unittest.TestCase):
    def test_test_stock_keeps_pre_window_history_for_indicators(self):
        dates = pd.bdate_range("2024-01-01", periods=20)
        data = pd.DataFrame(
            {
                "Open": range(20), "High": range(20), "Low": range(20),
                "Close": range(20), "Volume": [1_000] * 20,
            },
            index=dates,
        )
        stock = Stock("AAA", data)

        fold = RollingTimeSplit.generate_folds([stock], n_folds=2, initial_train_ratio=0.5)[0]
        test_stock = fold["test_set"][0]

        self.assertEqual(test_stock.data.index[0], dates[0])
        self.assertEqual(test_stock.data.index[-1], fold["test_end"])
        self.assertLess(test_stock.data.index[0], fold["test_start"])


if __name__ == "__main__":
    unittest.main()
