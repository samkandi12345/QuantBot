from concurrent.futures import ProcessPoolExecutor

from tqdm import tqdm

from optimization.result import OptimizationResult
from backtesting.backtester import Backtester

import config.settings as settings


# ---------------------------------------------------------------------
# Parallel worker plumbing. Each (holding_period, threshold, sl, tp)
# combination is fully independent of every other one - simulate() only
# reads `candidates` (already computed once, before the sweep) plus the
# module-level settings this worker itself sets. A ProcessPoolExecutor
# worker is a separate OS process with its own copy of config.settings,
# so setting settings.STOP_LOSS/TAKE_PROFIT/ATR_* here can never race
# with another worker doing the same - unlike threads, which would
# share (and corrupt) that global state.
#
# `candidates` is sent to each worker ONCE via initargs when the pool
# starts (not once per task), so the per-task IPC cost is just the tiny
# (holding_period, threshold, sl, tp) tuple.
# ---------------------------------------------------------------------

_worker_candidates = None
_worker_stocks_tested = None
_worker_exit_mode = None


def _init_worker(candidates, stocks_tested, exit_mode):
    global _worker_candidates, _worker_stocks_tested, _worker_exit_mode
    _worker_candidates = candidates
    _worker_stocks_tested = stocks_tested
    _worker_exit_mode = exit_mode


def _run_combination(params):

    holding_period, threshold, sl, tp = params

    if _worker_exit_mode == "ATR":
        settings.ATR_STOP_MULTIPLIER = sl
        settings.ATR_TARGET_MULTIPLIER = tp
    else:
        settings.STOP_LOSS = sl
        settings.TAKE_PROFIT = tp

    # strategy/market are never read by simulate() - only generate_
    # candidates() (already run, serially, before the sweep) needs
    # them. A bare Backtester here is exactly equivalent to reusing the
    # original instance for this call.
    backtester = Backtester(strategy=None, market=None)

    report = backtester.simulate(
        _worker_candidates,
        _worker_stocks_tested,
        buy_threshold=threshold,
        holding_period=holding_period
    )

    stats = report.statistics
    analytics = report.analytics
    portfolio = report.portfolio

    return OptimizationResult(
        stop_loss=sl,
        take_profit=tp,
        buy_threshold=threshold,
        holding_period=holding_period,
        total_return=portfolio.total_return(),
        win_rate=stats.get("win_rate", 0),
        profit_factor=analytics.get("profit_factor", 0),
        expectancy=analytics.get("expectancy", 0),
        trade_count=stats.get("total_trades", 0),
        max_drawdown=report.max_drawdown,
        exit_mode=_worker_exit_mode
    )


class Optimizer:

    def __init__(self, strategy, market=None, parameter_grid=None):

        self.strategy = strategy
        self.backtester = Backtester(strategy, market=market)
        self.parameter_grid = parameter_grid or {}

    def run(self, ranked_stocks, progress_callback=None, progress_label=None):

        if settings.USE_ATR_EXITS:
            stop_losses = self.parameter_grid.get("stop_losses", [1.5, 2.0, 2.5])
            take_profits = self.parameter_grid.get("take_profits", [2.0, 3.0, 4.0])
            exit_mode = "ATR"
        else:
            stop_losses = self.parameter_grid.get("stop_losses", [5, 7, 10])
            take_profits = self.parameter_grid.get("take_profits", [10, 15, 20])
            exit_mode = "percent"
        buy_thresholds = self.parameter_grid.get("buy_thresholds", [70, 80, 90])
        holding_periods = self.parameter_grid.get("holding_periods", [10, 20, 30])

        print("\n" + "=" * 50)
        print("RUNNING OPTIMIZATION")
        print("=" * 50)

        candidates = self.backtester.generate_candidates(
            ranked_stocks,
            min_score=min(buy_thresholds),
            min_holding_period=min(holding_periods)
        )

        # Keep the combination order deterministic as worker jobs finish.
        param_combinations = [
            (holding_period, threshold, sl, tp)
            for holding_period in holding_periods
            for threshold in buy_thresholds
            for sl in stop_losses
            for tp in take_profits
        ]
        total = len(param_combinations)

        if progress_callback:
            progress_callback(progress_label, 0, total, "optimizing")

        results = self._run_parallel(
            param_combinations, candidates, len(ranked_stocks), exit_mode,
            progress_callback=progress_callback,
            progress_label=progress_label,
        )
        # Keep every evaluated combination for the consolidated analysis export.
        self.all_results = results

        self._apply_neighbor_stability(results, stop_losses, take_profits)

        qualified = [
            r for r in results
            if r.trade_count >= settings.MIN_TRADES_FOR_SELECTION
            and r.total_return > 0
            and r.expectancy > 0
            and r.profit_factor > 1.0
        ]

        if qualified:
            ranked_results = qualified
        else:
            print(
                f"WARNING: no combination reached the "
                f"selection requirements (at least "
                f"{settings.MIN_TRADES_FOR_SELECTION} trades, positive net "
                "return and expectancy, and profit factor > 1). "
                "Refusing to select parameters from this sample."
            )
            return []

        # Rank by stability_score, NOT raw total_return. A combo that
        # spikes on return but is surrounded by weak/losing neighbors, or
        # that only got there via a brutal drawdown, is exactly the kind
        # of thing that looks great in-sample and falls apart out-of-sample.
        ranked_results.sort(key=lambda x: x.stability_score, reverse=True)

        print("\n" + "=" * 50)
        print(
            "TOP RESULTS (profitable training candidates only; min " +
            str(settings.MIN_TRADES_FOR_SELECTION) +
            " trades, ranked by drawdown-adjusted, neighbor-stability score)"
        )
        print("=" * 50)

        for r in ranked_results[:5]:
            print(
                f"Hold:{r.holding_period}d Threshold:{r.buy_threshold} "
                f"{self._exit_description(r)} "
                f"Return:{r.total_return:.2f}% "
                f"MaxDD:{r.max_drawdown:.2f}% "
                f"StabilityScore:{r.stability_score:.2f} "
                f"PF:{r.profit_factor} "
                f"WR:{r.win_rate}% "
                f"Trades:{r.trade_count}"
            )

        return ranked_results

    @staticmethod
    def _run_parallel(
        param_combinations, candidates, stocks_tested, exit_mode,
        progress_callback=None, progress_label=None,
    ):

        total = len(param_combinations)
        print(
            f"Running {total} combinations across up to "
            f"{settings.MAX_WORKER_PROCESSES} worker processes..."
        )

        with ProcessPoolExecutor(
            max_workers=settings.MAX_WORKER_PROCESSES,
            initializer=_init_worker,
            initargs=(candidates, stocks_tested, exit_mode)
        ) as executor:
            # executor.map() yields results in submission order even
            # though workers finish out of order. tqdm wraps that
            # same iterator for a live progress bar; it doesn't change
            # what gets returned or the order it comes back in.
            mapped = executor.map(_run_combination, param_combinations)
            if progress_callback:
                results = []
                for index, result in enumerate(mapped, start=1):
                    results.append(result)
                    progress_callback(progress_label, index, total, "optimizing")
            else:
                results = list(tqdm(
                    mapped, total=total, unit="combo",
                    desc=(
                        "Optimizing (parallel x"
                        f"{settings.MAX_WORKER_PROCESSES})"
                    ),
                ))

        return results

    @staticmethod
    def _exit_description(result):
        if result.exit_mode == "ATR":
            return f"ATR SL:{result.stop_loss}x TP:{result.take_profit}x"
        return f"SL:{result.stop_loss}% TP:{result.take_profit}%"

    def _apply_neighbor_stability(self, results, stop_losses, take_profits):
        """
        For every combo, blends its own risk_adjusted_score with the
        average risk_adjusted_score of its immediate SL/TP grid neighbors
        (same holding_period & buy_threshold). A combo that only looks
        good in complete isolation - with worse-performing neighbors on
        every side - gets pulled back down; a combo sitting in a plateau
        of similarly-good neighbors gets confirmed rather than punished.
        """

        by_key = {
            (r.holding_period, r.buy_threshold, r.stop_loss, r.take_profit): r
            for r in results
        }

        weight = settings.NEIGHBOR_STABILITY_WEIGHT

        for r in results:

            sl_idx = stop_losses.index(r.stop_loss)
            tp_idx = take_profits.index(r.take_profit)

            neighbor_keys = []

            for delta in (-1, 1):
                if 0 <= sl_idx + delta < len(stop_losses):
                    neighbor_keys.append((
                        r.holding_period, r.buy_threshold,
                        stop_losses[sl_idx + delta], r.take_profit
                    ))
                if 0 <= tp_idx + delta < len(take_profits):
                    neighbor_keys.append((
                        r.holding_period, r.buy_threshold,
                        r.stop_loss, take_profits[tp_idx + delta]
                    ))

            neighbor_scores = [
                by_key[k].risk_adjusted_score
                for k in neighbor_keys
                if k in by_key
            ]

            if neighbor_scores:
                neighbor_avg = sum(neighbor_scores) / len(neighbor_scores)
                r.stability_score = (
                    (1 - weight) * r.risk_adjusted_score
                    + weight * neighbor_avg
                )
            else:
                r.stability_score = r.risk_adjusted_score
