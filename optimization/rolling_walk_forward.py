from copy import deepcopy

from optimization.optimizer import Optimizer
from utils.rolling_time_split import RollingTimeSplit
from backtesting.statistics import Statistics
from backtesting.analytics import Analytics
from backtesting.portfolio import Portfolio
from backtesting.report import Report
from backtesting.backtester import Backtester
from utils.market_regime import MarketRegime
from data.nifty50_history import HISTORY_START

import config.settings as settings


class RollingWalkForward:

    def __init__(
        self,
        strategy,
        market=None,
        n_folds=4,
        initial_train_ratio=0.4,
        parameter_grid=None,
        progress_callback=None,
    ):

        self.strategy = strategy
        self.market = market
        self.n_folds = n_folds
        self.initial_train_ratio = initial_train_ratio
        self.parameter_grid = parameter_grid
        self.progress_callback = progress_callback

    def run(self, ranked_stocks):

        folds = RollingTimeSplit.generate_folds(
            ranked_stocks,
            n_folds=self.n_folds,
            initial_train_ratio=self.initial_train_ratio,
            start_date=HISTORY_START,
        )
        optimization_runs = []

        if not folds:
            print("Not enough data to generate rolling folds.")
            return {
                "fold_reports": [],
                "fold_statuses": [],
                "aggregate_report": None,
                "optimization_runs": [],
            }

        fold_reports = []
        fold_statuses = []
        all_test_trades = []

        print("\n" + "=" * 50)
        print("ROLLING WALK FORWARD ANALYSIS")
        print("=" * 50)

        for fold in folds:

            print(
                f"\n--- Fold {fold['fold']}/{self.n_folds} "
                f"({fold['test_start'].date()} to {fold['test_end'].date()}) ---"
            )

            if self.market is not None:
                breakdown = self.market.regime_breakdown(
                    fold["test_start"], fold["test_end"]
                )
                total_days = breakdown["total_days"] or 1
                print(
                    f"Test window regime mix: "
                    f"BULL {breakdown['bull']} ({breakdown['bull']/total_days*100:.0f}%) | "
                    f"SIDEWAYS {breakdown['sideways']} ({breakdown['sideways']/total_days*100:.0f}%) | "
                    f"BEAR {breakdown['bear']} ({breakdown['bear']/total_days*100:.0f}%)"
                )

            optimizer = Optimizer(
                self.strategy,
                market=self.market,
                parameter_grid=self.parameter_grid,
            )
            progress_label = f"{self.strategy.identifier} : fold {fold['fold']}/{self.n_folds}"
            train_results = optimizer.run(
                fold["train_set"],
                progress_callback=self.progress_callback,
                progress_label=progress_label,
            )
            all_train_results = getattr(optimizer, "all_results", [])
            optimization_runs.append({
                "fold": fold["fold"],
                "results": all_train_results,
            })

            if not train_results:
                print(
                    "No training parameters met the minimum trade-count "
                    "and profitability requirements; the strategy holds cash "
                    "for this test fold."
                )
                if self.progress_callback:
                    self.progress_callback(progress_label, 1, 1, "done: held cash; no qualifying training set")
                test_report = optimizer.backtester.simulate(
                    [], len(fold["test_set"])
                )
                test_report.metadata.update(
                    evaluation_start=fold["test_start"],
                    evaluation_end=fold["test_end"],
                )
                benchmark_return = (
                    self.market.benchmark_return(
                        fold["test_start"], fold["test_end"]
                    )
                    if self.market is not None else None
                )
                fold_reports.append({
                    "fold": fold["fold"],
                    "train_end": fold["train_end"],
                    "test_start": fold["test_start"],
                    "test_end": fold["test_end"],
                    "benchmark_return": benchmark_return,
                    "excess_return": (
                        -benchmark_return
                        if benchmark_return is not None else None
                    ),
                    "stop_loss": None,
                    "take_profit": None,
                    "buy_threshold": None,
                    "holding_period": None,
                    "report": test_report,
                    "train_results": [],
                    "all_train_results": all_train_results,
                })
                fold_statuses.append({
                    "fold": fold["fold"],
                    "train_end": fold["train_end"],
                    "test_start": fold["test_start"],
                    "test_end": fold["test_end"],
                    "status": "held_cash",
                    "reason": "No training parameter set met the trade-count and profitability requirements; return is 0% for this fold.",
                })
                continue

            best = train_results[0]

            if best.exit_mode == "ATR":
                settings.ATR_STOP_MULTIPLIER = best.stop_loss
                settings.ATR_TARGET_MULTIPLIER = best.take_profit
            else:
                settings.STOP_LOSS = best.stop_loss
                settings.TAKE_PROFIT = best.take_profit
            settings.BUY_THRESHOLD = best.buy_threshold
            optimizer.backtester.HOLDING_PERIOD = best.holding_period

            test_report = optimizer.backtester.run(
                fold["test_set"],
                start_date=fold["test_start"]
            )
            test_report.metadata.update(
                evaluation_start=fold["test_start"],
                evaluation_end=fold["test_end"],
            )

            fold_return = test_report.portfolio.total_return()
            benchmark_return = (
                self.market.benchmark_return(fold["test_start"], fold["test_end"])
                if self.market is not None else None
            )
            excess_return = (
                fold_return - benchmark_return
                if benchmark_return is not None else None
            )
            if self.progress_callback:
                self.progress_callback(
                    progress_label, 1, 1,
                    f"done: OOS {fold_return:+.2f}% | {len(test_report.trades)} trades",
                )

            print(
                f"Fold {fold['fold']} Test Return: {fold_return:.2f}% "
                f"| Trades: {len(test_report.trades)} "
                f"| WR: {test_report.statistics.get('win_rate', 0)}% "
                f"| Hold:{best.holding_period}d Threshold:{best.buy_threshold} "
                f"{Optimizer._exit_description(best)}"
            )

            fold_reports.append({
                "fold": fold["fold"],
                "train_end": fold["train_end"],
                "test_start": fold["test_start"],
                "test_end": fold["test_end"],
                "benchmark_return": benchmark_return,
                "excess_return": excess_return,
                "stop_loss": best.stop_loss,
                "take_profit": best.take_profit,
                "buy_threshold": best.buy_threshold,
                "holding_period": best.holding_period,
                "report": test_report,
                # Top training-set combos (already sorted by stability
                # score) for this fold, capped to keep exports small -
                # lets downstream reporting show the robust REGION of
                # parameter space this fold's pick came from, not just
                # the single winning combo in isolation.
                "train_results": train_results[:15],
                "all_train_results": all_train_results,
            })
            fold_statuses.append({
                "fold": fold["fold"],
                "train_end": fold["train_end"],
                "test_start": fold["test_start"],
                "test_end": fold["test_end"],
                "status": "evaluated",
                "reason": "",
            })

            all_test_trades.extend(test_report.trades)

        all_test_trades.sort(key=lambda t: t.buy_date)

        # Replay all out-of-sample trades as one account across the ordered
        # folds. Applying each trade serially compounds positions that were
        # actually open at the same time and distorts the reported return.
        aggregate_portfolio = Portfolio()
        aggregate_trades = [deepcopy(trade) for trade in all_test_trades]
        accepted_trades = []
        daily_entries = {}
        for trade in aggregate_trades:
            aggregate_portfolio.settle_positions_before(trade.buy_date)
            if (
                any(position["trade"].symbol == trade.symbol
                    for position in aggregate_portfolio.open_positions)
                or len(aggregate_portfolio.open_positions) >= settings.MAX_OPEN_POSITIONS
                or daily_entries.get(trade.buy_date, 0) >= settings.MAX_DAILY_TRADES
            ):
                continue
            if aggregate_portfolio.open_position(trade):
                accepted_trades.append(trade)
                daily_entries[trade.buy_date] = daily_entries.get(trade.buy_date, 0) + 1
        aggregate_portfolio.settle_all_positions()
        aggregate_portfolio.mark_to_market_history(accepted_trades)
        aggregate_trades = accepted_trades
        if not aggregate_trades and fold_reports:
            # Keep a dated flat line for a strategy that elected to hold cash
            # throughout the full out-of-sample evaluation window.
            aggregate_portfolio.history = [
                aggregate_portfolio.starting_capital,
                aggregate_portfolio.starting_capital,
            ]
            aggregate_portfolio.history_dates = [
                None,
                max(fr["test_end"] for fr in fold_reports),
            ]

        aggregate_stats = Statistics().calculate(aggregate_trades)
        aggregate_analytics = Analytics().calculate(aggregate_trades)

        aggregate_report = Report(
            metadata={
                "stocks_tested": len(ranked_stocks),
                "holding_period": Backtester.HOLDING_PERIOD,
                "position_size": settings.POSITION_SIZE * 100,
                "buy_threshold": settings.BUY_THRESHOLD,
                "folds": len(fold_reports),
                "evaluation_start": min(fr["test_start"] for fr in fold_reports),
                "evaluation_end": max(fr["test_end"] for fr in fold_reports),
            },
            trades=aggregate_trades,
            statistics=aggregate_stats,
            analytics=aggregate_analytics,
            portfolio=aggregate_portfolio
        )

        returns = [
            fr["report"].portfolio.total_return() for fr in fold_reports
        ]

        profitable_folds = sum(1 for r in returns if r > 0)

        self._print_regime_attribution(aggregate_trades)

        print("\n" + "=" * 50)
        print("ROLLING SUMMARY")
        print("=" * 50)
        print(f"Folds Run              : {len(fold_reports)}")
        print(f"Profitable Folds       : {profitable_folds}/{len(fold_reports)}")
        print(f"Fold Returns           : {[round(r, 2) for r in returns]}")
        print(f"Aggregate Return        : {aggregate_portfolio.total_return():.2f}%")
        print(f"Aggregate CAGR          : {aggregate_report.cagr:.2f}%")
        print(f"Aggregate Sharpe (trade-level) : {aggregate_report.sharpe_ratio:.2f}")
        print(f"Aggregate Win Rate      : {aggregate_stats['win_rate']}%")
        print(f"Aggregate Profit Factor : {aggregate_analytics.get('profit_factor', 0)}")
        print(f"Total Trades (all folds): {len(aggregate_trades)}")

        if self.market is not None:
            start, end = aggregate_report._evaluation_span
            bench = self.market.benchmark_return(start, end)
            if bench is not None:
                print(f"NIFTY Buy & Hold (same OOS window) : {bench:.2f}%")
                print(f"Strategy vs Benchmark              : {aggregate_portfolio.total_return() - bench:+.2f} pts")

        print("=" * 50)

        return {
            "fold_reports": fold_reports,
            "fold_statuses": fold_statuses,
            "aggregate_report": aggregate_report,
            "optimization_runs": optimization_runs,
        }

    def _print_regime_attribution(self, trades):
        """
        Buckets every executed trade by the regime it was ENTERED in
        (causally looked up, same as everywhere else) and reports count/
        win rate/average return per bucket. Answers directly: is the
        surviving loss concentrated in SIDEWAYS trades, or spread evenly
        across BULL trades too?
        """

        if self.market is None or not trades:
            return

        buckets = {
            MarketRegime.BULL: [],
            MarketRegime.SIDEWAYS: [],
            MarketRegime.BEAR: []
        }

        for trade in trades:
            regime = self.market.regime_as_of(trade.buy_date)
            buckets.setdefault(regime, []).append(trade)

        print("\n" + "=" * 50)
        print("TRADE ATTRIBUTION BY ENTRY REGIME")
        print("=" * 50)

        for regime, bucket in buckets.items():

            if not bucket:
                print(f"{regime.value:<10} Trades:   0")
                continue

            wins = sum(1 for t in bucket if t.return_percent > 0)
            win_rate = wins / len(bucket) * 100
            avg_return = sum(t.return_percent for t in bucket) / len(bucket)

            print(
                f"{regime.value:<10} "
                f"Trades:{len(bucket):>4}  "
                f"WR:{win_rate:>6.2f}%  "
                f"AvgReturn:{avg_return:>6.2f}%"
            )

        print("=" * 50)
