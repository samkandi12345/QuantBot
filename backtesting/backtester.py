import config.settings as settings

from backtesting.simulator import Simulator
from backtesting.evaluator import Evaluator
from backtesting.statistics import Statistics
from backtesting.portfolio import Portfolio
from backtesting.analytics import Analytics
from backtesting.report import Report
from utils.market_regime import MarketRegime
from data.nifty50_history import membership_as_of, valid_price_window


class Backtester:

    HOLDING_PERIOD = settings.DEFAULT_HOLDING_PERIOD

    def __init__(self, strategy, market=None):
        self.strategy = strategy
        self.market = market

    def generate_candidates(
        self,
        ranked_stocks,
        min_score=None,
        min_holding_period=None,
        start_date=None,
        verbose=False
    ):

        if min_score is None:
            min_score = settings.BUY_THRESHOLD

        if min_holding_period is None:
            min_holding_period = self.HOLDING_PERIOD

        evaluator = Evaluator(
            strategy=self.strategy,
            market=self.market
        )

        # Apply dated NIFTY 50 membership to candidate dates. The history
        # module rejects dates outside its documented coverage window.
        candidates = []

        # Diagnostics: how much work is the regime filter actually doing?
        regime_stats = {"passed": 0, "blocked_bear": 0}

        for stock in ranked_stocks:

            data = stock.data

            if len(data) <= min_holding_period + 30:
                continue

            # Compute every indicator ONCE for this stock's full (fold
            # -scoped) history. evaluate() below then just slices these
            # already-correct, backward-looking values per buy_index
            # instead of recomputing the whole pipeline every time -
            # see Evaluator's docstring for why this is safe.
            evaluator.prepare(stock)

            for buy_index in range(
                30,
                len(data) - min_holding_period,
                2
            ):

                historical_stock = evaluator.evaluate(
                    stock,
                    buy_index
                )

                # CHANGED: use normalized score
                if historical_stock.normalized_score < min_score:
                    continue

                buy_date = data.index[buy_index]

                if (
                    self.market is not None
                    and not membership_as_of(stock.symbol, buy_date)
                ):
                    continue

                if start_date is not None and buy_date < start_date:
                    continue

                if (
                    settings.REGIME_FILTER_ENABLED
                    and self.market is not None
                    and self.market.regime_as_of(buy_date) == MarketRegime.BEAR
                ):
                    regime_stats["blocked_bear"] += 1
                    continue

                regime_stats["passed"] += 1

                candidates.append(
                    (
                        buy_date,
                        historical_stock.normalized_score,  # CHANGED
                        stock.symbol,
                        stock,
                        buy_index
                    )
                )

        candidates.sort(key=lambda c: (c[0], -c[1], c[2]))

        # Store on the instance so callers (e.g. RollingWalkForward) can
        # inspect it without changing this method's return signature.
        self.last_regime_stats = regime_stats

        if verbose and self.market is not None:
            total = regime_stats["passed"] + regime_stats["blocked_bear"]
            blocked_pct = (
                (regime_stats["blocked_bear"] / total * 100) if total else 0
            )
            print(
                f"Regime filter: {regime_stats['blocked_bear']}/{total} "
                f"({blocked_pct:.1f}%) qualifying signals blocked as BEAR"
            )

        return candidates

    def simulate(
        self,
        candidates,
        stocks_tested,
        buy_threshold=None,
        holding_period=None
    ):

        if buy_threshold is None:
            buy_threshold = settings.BUY_THRESHOLD

        if holding_period is None:
            holding_period = self.HOLDING_PERIOD

        # c[1] is now normalized_score
        filtered = [c for c in candidates if c[1] >= buy_threshold]

        simulator = Simulator()
        statistics = Statistics()
        analytics = Analytics()
        portfolio = Portfolio()
        trades = []
        daily_entries = {}

        for signal_date, score, symbol, stock, buy_index in filtered:
            trade = simulator.simulate_trade(
                stock,
                buy_index,
                holding_period
            )

            if trade is None:
                continue

            # Preserve the information needed to audit execution against the
            # signal that produced it. Indicators were evaluated only through
            # buy_index, so this is also the feature data cutoff.
            trade.signal_date = signal_date
            trade.feature_cutoff_date = signal_date

            if (
                self.market is not None
                and not valid_price_window(symbol, trade.buy_date, trade.sell_date)
            ):
                continue

            # Entries occur at the next day's open. Only positions that
            # closed on an earlier day can fund or free a slot for it.
            portfolio.settle_positions_before(trade.buy_date)

            if (
                any(p["trade"].symbol == symbol for p in portfolio.open_positions)
                or len(portfolio.open_positions) >= settings.MAX_OPEN_POSITIONS
                or daily_entries.get(trade.buy_date, 0) >= settings.MAX_DAILY_TRADES
            ):
                continue

            if not portfolio.open_position(trade):
                continue

            trades.append(trade)
            daily_entries[trade.buy_date] = daily_entries.get(trade.buy_date, 0) + 1

        portfolio.settle_all_positions()
        portfolio.mark_to_market_history(trades)

        stats = statistics.calculate(trades)
        analysis = analytics.calculate(trades)

        metadata = {
            "stocks_tested": stocks_tested,
            "holding_period": holding_period,
            "position_size": settings.POSITION_SIZE * 100,
            "buy_threshold": buy_threshold
        }

        return Report(
            metadata=metadata,
            trades=trades,
            statistics=stats,
            analytics=analysis,
            portfolio=portfolio
        )

    def run(self, ranked_stocks, start_date=None):

        if not ranked_stocks:
            return Report(
                metadata={},
                trades=[],
                statistics={},
                analytics={},
                portfolio=Portfolio()
            )

        candidates = self.generate_candidates(
            ranked_stocks,
            start_date=start_date,
            verbose=True
        )

        return self.simulate(candidates, len(ranked_stocks))
