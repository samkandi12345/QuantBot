from enum import Enum

import pandas as pd


class MarketRegime(Enum):
    BULL = "Bull"
    SIDEWAYS = "Sideways"
    BEAR = "Bear"


class MarketRegimeDetector:

    def __init__(self, short_period=50, long_period=200):
        self.short_period = short_period
        self.long_period = long_period

    def detect(self, data):
        """
        Regime as of the LAST row of `data` only.

        This is causal ONLY if `data` has already been cut off at the
        date you actually care about. Calling this on the full multi-year
        index history (as Market does, for the "as of today" display) is
        fine for display purposes - but NEVER use this method's result to
        gate/score historical backtest trades, since it reflects hindsight
        knowledge of where the market ended up. Use detect_series() +
        regime_at() for anything that touches historical evaluation.
        """

        if len(data) < self.long_period:
            return MarketRegime.SIDEWAYS

        close = data["Close"]

        sma_short = close.rolling(self.short_period).mean().iloc[-1]
        sma_long = close.rolling(self.long_period).mean().iloc[-1]
        current = close.iloc[-1]

        if current > sma_short > sma_long:
            return MarketRegime.BULL

        if current < sma_short < sma_long:
            return MarketRegime.BEAR

        return MarketRegime.SIDEWAYS

    def detect_series(self, data):
        """
        Computes the regime for EVERY date in a single pass using
        standard trailing rolling windows. Each row's regime depends only
        on that row and earlier rows - so, unlike calling detect() on a
        list of ever-growing slices, this is both correct (no leakage)
        and cheap (one rolling pass instead of O(n) rolling passes).

        Returns a DataFrame aligned to `data`'s index with a 'regime'
        column of MarketRegime values.
        """

        close = data["Close"]
        sma_short = close.rolling(self.short_period).mean()
        sma_long = close.rolling(self.long_period).mean()

        frame = pd.DataFrame({
            "Close": close,
            "SMA_SHORT": sma_short,
            "SMA_LONG": sma_long
        })

        bull = (
            (frame["Close"] > frame["SMA_SHORT"]) &
            (frame["SMA_SHORT"] > frame["SMA_LONG"])
        )
        bear = (
            (frame["Close"] < frame["SMA_SHORT"]) &
            (frame["SMA_SHORT"] < frame["SMA_LONG"])
        )

        frame["regime"] = MarketRegime.SIDEWAYS
        frame.loc[bull, "regime"] = MarketRegime.BULL
        frame.loc[bear, "regime"] = MarketRegime.BEAR
        frame.loc[frame["SMA_LONG"].isna(), "regime"] = MarketRegime.SIDEWAYS

        return frame

    def regime_at(self, regime_series, date):
        """
        Point-in-time lookup: the regime as of the most recent index
        trading day on or before `date`. Safe even if `date` doesn't
        appear exactly in regime_series's index.
        """

        idx = regime_series.index
        pos = idx.searchsorted(date, side="right") - 1

        if pos < 0:
            return MarketRegime.SIDEWAYS

        return regime_series.iloc[pos]["regime"]
