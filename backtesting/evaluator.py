from utils.data_slice import DataSlice
from indicators.indicator_pipeline import IndicatorPipeline
from strategies.weighted_strategy import WeightedStrategy
from models.stock import Stock


class Evaluator:
    """
    Point-in-time stock evaluation for backtesting.

    Every indicator in IndicatorPipeline (SMA/EMA/RSI/MACD/Bollinger/
    ATR/Volume/Relative Strength) is a strictly causal, backward-looking
    function: pandas .rolling()/.ewm()/.shift() at row t only ever reads
    rows <= t. DataSlice.until() always slices a series from row 0 up to
    a cutoff, never from a later start. Combined, this means: the value
    of any indicator at row `buy_index`, computed on the FULL series, is
    mathematically identical to recomputing that same indicator from
    scratch on a series truncated to `buy_index` rows. (Relative
    strength's index-vs-stock reindex/ffill step is likewise
    prefix-invariant: the forward-filled value at row t depends only on
    index rows <= t.)

    So indicators only need to be computed ONCE per stock (`prepare`);
    `evaluate` then just reads a point-in-time slice of the already
    -computed values instead of recomputing the whole pipeline for every
    candidate bar. This turns an O(n^2) per-stock scan (recompute every
    indicator ~n/2 times, once per candidate buy_index) into O(n)
    (compute once) + cheap O(k) slicing - with provably identical
    output, since no future data is ever visible either way.
    """

    def __init__(self, strategy=None, market=None):

        self.pipeline = IndicatorPipeline()

        # Use the supplied strategy or default to the weighted strategy.
        self.strategy = strategy or WeightedStrategy()

        # Store the current market.
        self.market = market

    def prepare(self, stock):
        """
        Computes every indicator ONCE over `stock`'s full history and
        caches it on `stock.indicators`. Call this once per stock,
        before looping `evaluate()` over that stock's candidate buy
        indices. Safe to call on a fold-scoped stock (train/test slice)
        - indicators are computed on whatever `stock.data` currently is.
        """

        index_data = self.market.index_data if self.market is not None else None
        self.pipeline.calculate(stock, index_data)

        return stock

    def evaluate(self, stock, buy_index):
        """
        Returns a point-in-time view of `stock` as it looked at
        `buy_index`: OHLCV truncated through that row, and every
        indicator sliced to the same cutoff, then scored. Requires
        `prepare(stock)` to have been called first on this stock.
        """

        historical_stock = Stock(
            stock.symbol,
            DataSlice.until(stock.data, buy_index)
        )

        historical_stock.indicators = {
            name: self._slice_indicator(value, buy_index)
            for name, value in stock.indicators.items()
        }

        # Score the stock using the selected strategy.
        self.strategy.score(historical_stock, self.market)

        return historical_stock

    @staticmethod
    def _slice_indicator(value, buy_index):
        """
        Slices a precomputed indicator value to the same point-in-time
        cutoff as the stock data. Indicators are stored either as a
        single Series/DataFrame (SMA, EMA, RSI, ATR, RELATIVE_STRENGTH)
        or as a dict of named Series (MACD, BOLLINGER, VOLUME).
        """

        if isinstance(value, dict):
            return {
                key: series.iloc[:buy_index + 1]
                for key, series in value.items()
            }

        return value.iloc[:buy_index + 1]
