import csv

from backtesting.drawdown import Drawdown
from research.diagnostics import cost_sensitivity_rows, exit_regime_summary


class ResearchExporter:
    """
    Writes the RollingWalkForward research output to a handful of flat
    CSV files, so the (separate-process) Streamlit dashboard can render
    equity curves, drawdown, fold-by-fold walk-forward results,
    parameter robustness, and benchmark comparison without re-running
    any backtests itself. Purely additive - main.py's console output
    and return values are unchanged; this only writes extra files.
    """

    def export(self, strategy_runs, market, suffix=""):
        """
        `strategy_runs` is a list of dicts:
            {"strategy": strategy, "fold_reports": [...], "aggregate_report": Report}
        as produced per-strategy in main.py.
        """

        self._export_summary(strategy_runs, suffix)
        self._export_equity_curves(strategy_runs, market, suffix)
        self._export_fold_results(strategy_runs, suffix)
        self._export_parameter_robustness(strategy_runs, suffix)
        self._export_trade_diagnostics(strategy_runs, market, suffix)
        self._export_exit_regime_summary(strategy_runs, market, suffix)
        self._export_cost_sensitivity(strategy_runs, suffix)

        print("\nResearch results exported for dashboard "
              "(summary, equity curve, fold results, parameter robustness).")

    def _export_summary(self, strategy_runs, suffix=""):

        with open(f"kanditrades_strategy_summary{suffix}.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "Strategy", "Description", "Return %", "CAGR %", "Sharpe",
                "Max Drawdown %", "Win Rate %", "Profit Factor", "Trade Count",
                "Profitable Folds", "Total Folds",
                "Mean Return (Common Folds) %",
                "Mean Benchmark Return (Common Folds) %",
                "Mean Excess Return vs Benchmark (Common Folds) %",
                "Common Folds Compared"
            ])

            for run in strategy_runs:

                report = run["aggregate_report"]

                if report is None:
                    continue

                fold_returns = [
                    fr["report"].portfolio.total_return()
                    for fr in run["fold_reports"]
                ]
                profitable_folds = sum(1 for r in fold_returns if r > 0)

                writer.writerow([
                    run["strategy"].identifier,
                    run["strategy"].description,
                    round(report.portfolio.total_return(), 2),
                    round(report.cagr, 2),
                    round(report.sharpe_ratio, 2),
                    report.max_drawdown,
                    report.statistics.get("win_rate", 0),
                    report.analytics.get("profit_factor", 0),
                    report.statistics.get("total_trades", 0),
                    profitable_folds,
                    len(run["fold_reports"]),
                    (round(run["common_fold_return"], 2)
                     if run.get("common_fold_return") is not None else ""),
                    (round(run["common_fold_benchmark_return"], 2)
                     if run.get("common_fold_benchmark_return") is not None else ""),
                    (round(run["common_fold_excess_return"], 2)
                     if run.get("common_fold_excess_return") is not None else ""),
                    run.get("common_fold_count", 0),
                ])

    def _export_equity_curves(self, strategy_runs, market, suffix=""):

        with open(f"kanditrades_equity_curve{suffix}.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "Strategy", "Date", "Equity", "Drawdown %", "NIFTY 50 TRI Equity"
            ])

            for run in strategy_runs:

                report = run["aggregate_report"]

                if report is None:
                    continue

                portfolio = report.portfolio
                history = portfolio.history
                dates = portfolio.history_dates

                drawdown_series = Drawdown.series(history)

                start_date, end_date = report._evaluation_span

                benchmark_start_price = None
                if market is not None:
                    benchmark_data = market.total_return_index_data
                    window = benchmark_data.loc[:start_date] if benchmark_data is not None else None
                    if window is not None and not window.empty:
                        benchmark_start_price = window["Close"].iloc[-1]

                for i, (value, date) in enumerate(zip(history, dates)):

                    # The first history point (starting capital) has no
                    # real date yet - anchor it at the fold window start
                    # so the chart has a clean t=0 point.
                    point_date = date if date is not None else start_date

                    benchmark_equity = ""
                    if market is not None and benchmark_start_price:
                        px_window = benchmark_data.loc[:point_date]
                        if not px_window.empty:
                            px = px_window["Close"].iloc[-1]
                            benchmark_equity = round(
                                portfolio.starting_capital
                                * (px / benchmark_start_price), 2
                            )

                    writer.writerow([
                        run["strategy"].identifier,
                        point_date.date() if hasattr(point_date, "date") else point_date,
                        round(value, 2),
                        round(drawdown_series[i], 2),
                        benchmark_equity,
                    ])

    def _export_fold_results(self, strategy_runs, suffix=""):

        with open(f"kanditrades_fold_results{suffix}.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "Strategy", "Fold", "Fold Status", "Fold Note",
                "Train End", "Test Start", "Test End",
                "Benchmark Return %", "Excess Return vs Benchmark (pts)",
                "Stop Loss", "Take Profit", "Buy Threshold", "Holding Period",
                "Test Return %", "Trades", "Win Rate %", "Max Drawdown %"
            ])

            for run in strategy_runs:
                reports_by_fold = {
                    fr["fold"]: fr for fr in run["fold_reports"]
                }
                statuses = run.get("fold_statuses") or [
                    {
                        "fold": fr["fold"],
                        "train_end": fr["train_end"],
                        "test_start": fr["test_start"],
                        "test_end": fr["test_end"],
                        "status": "evaluated",
                        "reason": "",
                    }
                    for fr in run["fold_reports"]
                ]
                for status in statuses:
                    fr = reports_by_fold.get(status["fold"])
                    report = fr["report"] if fr is not None else None
                    writer.writerow([
                        run["strategy"].identifier,
                        status["fold"],
                        status["status"],
                        status.get("reason", ""),
                        status["train_end"].date(),
                        status["test_start"].date(),
                        status["test_end"].date(),
                        (round(fr["benchmark_return"], 2)
                         if fr is not None and fr.get("benchmark_return") is not None else ""),
                        (round(fr["excess_return"], 2)
                         if fr is not None and fr.get("excess_return") is not None else ""),
                        fr["stop_loss"] if fr is not None else "",
                        fr["take_profit"] if fr is not None else "",
                        fr["buy_threshold"] if fr is not None else "",
                        fr["holding_period"] if fr is not None else "",
                        round(report.portfolio.total_return(), 2) if report is not None else "",
                        len(report.trades) if report is not None else "",
                        report.statistics.get("win_rate", 0) if report is not None else "",
                        report.max_drawdown if report is not None else "",
                    ])

    def _export_trade_diagnostics(self, strategy_runs, market, suffix=""):
        """Export fills and holding lengths to investigate early losses."""
        with open(f"kanditrades_trade_diagnostics{suffix}.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "Strategy", "Fold", "Symbol", "Signal Date", "Buy Date", "Sell Date",
                "Entry Regime", "Holding Days", "Exit Reason", "Gross Return %",
                "Net Return %", "Costs"
            ])
            for run in strategy_runs:
                strategy_name = run["strategy"].identifier
                for fold in run["fold_reports"]:
                    for trade in fold["report"].trades:
                        regime = market.regime_as_of(trade.buy_date)
                        writer.writerow([
                            strategy_name, fold["fold"], trade.symbol,
                            getattr(trade, "signal_date", ""), trade.buy_date,
                            trade.sell_date, getattr(regime, "value", str(regime)),
                            trade.holding_days, trade.exit_reason,
                            round(trade.return_percent, 4),
                            round(getattr(trade, "net_return_percent", trade.return_percent), 4),
                            round(getattr(trade, "cost_amount", 0.0), 2),
                        ])

    def _export_exit_regime_summary(self, strategy_runs, market, suffix=""):
        """Write a compact realized-trade breakdown by exit and entry regime."""
        rows = exit_regime_summary(strategy_runs, market)
        with open(f"kanditrades_exit_diagnostics{suffix}.csv", "w", newline="") as file:
            columns = [
                "Strategy", "Fold", "Exit Reason", "Entry Regime", "Trade Count",
                "Win Rate %", "Average Gross Return %", "Average Net Return %",
                "Median Net Return %", "Profit Factor", "Average Holding Days",
                "Modeled Costs",
            ]
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: round(value, 4) if isinstance(value, float) and value != float("inf") else value
                    for key, value in row.items()
                })

    def _export_cost_sensitivity(self, strategy_runs, suffix=""):
        """Export fee stress scenarios with gross fills held fixed."""
        rows = cost_sensitivity_rows(strategy_runs)
        with open(f"kanditrades_cost_sensitivity{suffix}.csv", "w", newline="") as file:
            columns = [
                "Strategy", "Other Charges Multiplier", "Brokerage Rate",
                "Slippage BPS Per Side", "Brokerage Charges", "Other Modeled Charges",
                "Total Modeled Charges", "Return %", "Trade Count", "Scenario",
            ]
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: round(value, 4) if isinstance(value, float) else value
                    for key, value in row.items()
                })

    def _export_parameter_robustness(self, strategy_runs, suffix=""):

        with open(f"kanditrades_parameter_robustness{suffix}.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "Strategy", "Fold", "Stop Loss", "Take Profit", "Buy Threshold",
                "Holding Period", "Return %", "Max Drawdown %", "Win Rate %",
                "Profit Factor", "Trade Count", "Stability Score"
            ])

            for run in strategy_runs:
                optimization_runs = run.get("optimization_runs")
                if optimization_runs is None:
                    optimization_runs = [
                        {"fold": fr["fold"], "results": fr.get("all_train_results", fr.get("train_results", []))}
                        for fr in run["fold_reports"]
                    ]
                for fold_run in optimization_runs:
                    for r in fold_run["results"]:
                        writer.writerow([
                            run["strategy"].identifier,
                            fold_run["fold"],
                            r.stop_loss,
                            r.take_profit,
                            r.buy_threshold,
                            r.holding_period,
                            round(r.total_return, 2),
                            r.max_drawdown,
                            r.win_rate,
                            r.profit_factor,
                            r.trade_count,
                            round(r.stability_score, 3),
                        ])
