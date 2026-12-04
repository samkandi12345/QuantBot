from utils.market_regime import MarketRegimeDetector, MarketRegime
from config.markets import INDIA


class Market:

    def __init__(self, stocks, index_data, market_config=INDIA,
                 total_return_index_data=None):

        self.stocks = stocks
        self.index_data = index_data
        self.total_return_index_data = total_return_index_data
        # Which exchange/market this scan belongs to (currency, index
        # label, etc.) - defaults to India so existing callers that
        # don't pass it keep working exactly as before.
        self.market_config = market_config

        self._detector = MarketRegimeDetector()

        # "As of today" - fine for the informational banner main.py
        # prints. NOT used for backtest scoring (see regime_as_of below).
        self.regime = self._detector.detect(index_data)

        # Full causal regime history, computed once. Every backtest
        # lookup goes through this, via regime_as_of(), so historical
        # evaluations only ever see the regime as it actually stood on
        # that day - not where the market ended up years later.
        self.regime_series = self._detector.detect_series(index_data)

    def regime_as_of(self, date):
        return self._detector.regime_at(self.regime_series, date)

    def regime_breakdown(self, start_date, end_date):
        """
        Day-count breakdown of BULL/SIDEWAYS/BEAR within [start_date, end_date],
        using the causal per-day regime series. Diagnostic only - lets you
        check whether the regime detector actually flagged a given window
        as bad, independent of whether the filter changed any results.
        """

        window = self.regime_series.loc[start_date:end_date]

        counts = window["regime"].value_counts()
        total = len(window)

        return {
            "total_days": total,
            "bull": int(counts.get(MarketRegime.BULL, 0)),
            "sideways": int(counts.get(MarketRegime.SIDEWAYS, 0)),
            "bear": int(counts.get(MarketRegime.BEAR, 0)),
        }

    def benchmark_return(self, start_date, end_date):
        """
        Buy-and-hold % return of the market index (e.g. NIFTY 50) over
        [start_date, end_date], for comparing strategy performance
        against simply holding the market instead. Uses the last
        available index close on/before each boundary date.
        """

        benchmark = self.total_return_index_data
        if benchmark is None or benchmark.empty:
            return None

        window = benchmark.loc[:end_date]

        if window.empty:
            return None

        start_window = benchmark.loc[:start_date]

        if start_window.empty:
            return None

        start_price = start_window["Close"].iloc[-1]
        end_price = window["Close"].iloc[-1]

        if start_price == 0:
            return None

        return ((end_price - start_price) / start_price) * 100

    def is_bull(self):
        return self.regime.name == "BULL"

    def is_bear(self):
        return self.regime.name == "BEAR"

    def is_sideways(self):
        return self.regime.name == "SIDEWAYS"
