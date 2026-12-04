import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from recommendations import decide


class RecommendationTests(unittest.TestCase):
    def setUp(self):
        self.base = {
            "Close": 110, "SMA": 100, "EMA": 101, "RSI": 60,
            "MACD": 2, "Signal": 1, "Normalized Score": 80,
            "Volume Ratio": 1.2, "Upper Band": 120,
        }

    def test_buy_requires_confirmed_score_trend_momentum_and_volume(self):
        action, _ = decide(self.base)
        self.assertEqual(action, "Buy")

    def test_bearish_trend_and_macd_produce_exit_signal(self):
        row = self.base | {"Close": 90, "SMA": 100, "EMA": 101, "MACD": -2, "Signal": -1}
        action, _ = decide(row)
        self.assertEqual(action, "Sell / Exit")

    def test_overbought_upper_band_produces_exit_signal(self):
        row = self.base | {"Close": 125, "RSI": 76, "Upper Band": 120}
        action, _ = decide(row)
        self.assertEqual(action, "Sell / Exit")

    def test_incomplete_data_is_not_actionable(self):
        row = self.base | {"RSI": float("nan")}
        action, _ = decide(row)
        self.assertEqual(action, "Insufficient data")


if __name__ == "__main__":
    unittest.main()
