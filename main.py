import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
import webbrowser

# Keep numerical libraries single-threaded inside each optimizer worker.
# With the four-process worker cap this prevents nested BLAS/OpenMP pools
# from multiplying CPU use beyond the intended four-way parallel sweep.
for _thread_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_env] = "1"

import config.settings as settings

from scanner.stock_scanner import StockScanner
from indicators.indicator_pipeline import IndicatorPipeline
from exporters.csv_exporter import CSVExporter
from exporters.analysis_exporter import consolidate_analysis_csv
from config.markets import INDIA
from data.nifty50 import NIFTY50
from data.nifty50_history import research_universe, validate_research_coverage

from strategies.registry import StrategyRegistry
from strategies.trend_strategy import TrendStrategy
from optimization.rolling_walk_forward import RollingWalkForward
from backtesting.report_printer import ReportPrinter
from exporters.research_exporter import ResearchExporter
from research.audit import audit_market, audit_fold, audit_trades, finalize_report, new_audit
from research.run_context import ResearchRun
from ml_signal_generator import MLSignalModel
from train_ml_model import train_ml_model


DASHBOARD_PORT = 8501
DASHBOARD_ADDRESS = "127.0.0.1"


def _dashboard_command(port):
    return [sys.executable, "-m", "streamlit", "run", "dashboard.py",
            "--server.address", DASHBOARD_ADDRESS,
            "--server.port", str(port), "--server.headless", "true"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the complete India-only KandiTrades research pipeline."
    )
    return parser.parse_args()


class TerminalProgress:
    """Compact progress display; detailed progress is also copied to the log."""

    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file
        self._last_logged_percent = {}
        self._line_open = False

    def write(self, message):
        self.finish_line()
        self.terminal.write(message + "\n")
        self.terminal.flush()

    def finish_line(self):
        if self._line_open:
            self.terminal.write("\n")
            self.terminal.flush()
            self._line_open = False

    def update(self, label, current, total, status=""):
        total = max(int(total), 1)
        current = min(max(int(current), 0), total)
        percent = int(current * 100 / total)
        width = 20
        filled = int(width * current / total)
        bar = "#" * filled + "." * (width - filled)
        line = f"{label} [{bar}] {percent:3d}% ({current}/{total})"
        if status:
            line += f" | {status}"
        self.terminal.write("\r" + line)
        self.terminal.flush()
        self._line_open = True

        milestone = percent // 10
        previous = self._last_logged_percent.get(label, -1)
        is_final = status.startswith(("done:", "skipped:"))
        if milestone > previous or is_final:
            self.log_file.write(line + "\n")
            self.log_file.flush()
            self._last_logged_percent[label] = milestone
        if is_final:
            self.finish_line()

    def scan_update(self, current, total, passed, failed):
        status = f"pass {passed} | fail {failed}"
        self.update("Stocks scanned", current, total, status)


def _dashboard_port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("localhost", port)) == 0


def run_dashboard_until_stopped(open_browser=False, console_progress=None):
    """
    Runs Streamlit attached to this process so Ctrl+C in the same
    terminal stops hosting. Keep dashboard output in its own log so the
    research terminal stays compact.
    """
    port = DASHBOARD_PORT
    while _dashboard_port_in_use(port):
        port += 1
    url = f"http://{DASHBOARD_ADDRESS}:{port}"

    project_root = os.path.dirname(os.path.abspath(__file__))
    log_path = os.path.join(project_root, "dashboard_launch.log")

    try:
        log_file = open(log_path, "w", encoding="utf-8")
        process = subprocess.Popen(
            _dashboard_command(port),
            cwd=project_root,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    except Exception as exc:
        if console_progress:
            console_progress.write(f"Dashboard failed to start: {exc}")
        return False

    try:
        started = False
        for _ in range(20):
            if process.poll() is not None:
                break
            if _dashboard_port_in_use(port):
                started = True
                break
            time.sleep(0.5)

        if not started:
            if console_progress:
                console_progress.write(
                    f"Dashboard failed to start; see {log_path}"
                )
            process.wait()
            return False

        if console_progress:
            console_progress.write(
                f"Dashboard ready: {url} | press Ctrl+C here to stop hosting"
            )
        if open_browser:
            webbrowser.open(url)
        process.wait()
        if console_progress:
            console_progress.write("Dashboard hosting stopped.")
        return True
    except KeyboardInterrupt:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if console_progress:
            console_progress.write("Dashboard hosting stopped.")
        return True
    finally:
        if process.poll() is None:
            process.terminate()
        log_file.close()


def run_india_research(console_progress=None):
    """Runs the complete Indian scan and research pipeline and
    returns a one-line summary string for the end-of-run recap."""

    market_config = INDIA
    universe_name = "NIFTY50"
    universe = NIFTY50

    print("\n" + "#" * 60)
    print(f"# {market_config.flag} {market_config.name} ({market_config.exchange_label})")
    print("#" * 60)
    print(f"Universe      : {universe_name} "
          f"({len(universe)} symbols)")

    scanner = StockScanner(market_config=market_config)
    pipeline = IndicatorPipeline()
    exporter = CSVExporter()

    scan_universe = research_universe(universe)
    if scan_universe != universe:
        print(
            f"Research price-history universe: {len(scan_universe)} symbols; "
            "signals are filtered by dated NIFTY 50 membership."
        )
    market = scanner.scan_market(
        scan_universe,
        progress_callback=(console_progress.scan_update if console_progress else None),
    )
    if console_progress:
        console_progress.finish_line()

    research_run = ResearchRun(
        market_config,
        universe_name,
    )
    research_run.add_market_data(market_config, scan_universe)
    market_audit = audit_market(market, scan_universe)
    research_run.update(market_data_audit=market_audit)
    if market_audit["errors"]:
        research_run.finish("failed")
        raise RuntimeError(
            "Refusing to run research because the market-data audit failed: "
            + "; ".join(market_audit["errors"])
        )

    coverage_gaps = validate_research_coverage(market, scan_universe)
    if coverage_gaps:
        details = "\n  - ".join(coverage_gaps)
        raise RuntimeError(
            "Refusing to publish Indian research results because required "
            "point-in-time constituent history is incomplete:\n  - "
            f"{details}\nRepair the indicated source/history before rerunning."
        )
    print(
        f"Research coverage check: all {len(scan_universe)} resolved "
        "price series cover their NIFTY 50 membership windows."
    )

    print(f"\nMarket Regime : {market.regime.value}")

    for stock in market.stocks.values():
        pipeline.calculate(stock, market.index_data)

    # Score with the default/primary strategy BEFORE exporting, so the
    # exported CSV reflects real Score/Grade values instead of the
    # pre-scoring zeros every Stock starts with.
    # Trend signals populate the scanner's displayed score and grade.
    default_strategy = TrendStrategy()
    for stock in market.stocks.values():
        default_strategy.score(stock, market)

    scan_stocks = [
        stock for symbol, stock in market.stocks.items() if symbol in universe
    ]
    exporter.export(
        scan_stocks,
        filename="kanditrades_results.csv",
        market_config=market_config,
    )

    print("\n" + "=" * 60)
    print(f"KANDITRADES STRATEGY RESEARCH - {market_config.name}")
    print("=" * 60)

    summaries = []
    strategy_runs = []

    strategies = StrategyRegistry.all()
    n_folds = 4
    initial_train_ratio = 0.4
    parameter_grid = None
    print(
        f"Complete run: {len(strategies)} available strategies, "
        "4 scheduled folds, 81 combinations per fold"
    )

    grid = parameter_grid or {}
    research_run.update(
        requested_mode="complete_india",
        strategy_ids=[item.__class__.__name__ for item in strategies],
        unavailable_strategies=StrategyRegistry.unavailable_strategies,
        strategy_parameters={
            "buy_threshold": settings.BUY_THRESHOLD,
            "use_atr_exits": settings.USE_ATR_EXITS,
            "atr_period": settings.ATR_PERIOD,
            "atr_stop_multiplier": settings.ATR_STOP_MULTIPLIER,
            "atr_target_multiplier": settings.ATR_TARGET_MULTIPLIER,
            "stop_loss_percent": settings.STOP_LOSS,
            "take_profit_percent": settings.TAKE_PROFIT,
            "holding_period_days": settings.DEFAULT_HOLDING_PERIOD,
            "regime_filter_enabled": settings.REGIME_FILTER_ENABLED,
        },
        optimization_parameter_ranges={
            "stop_losses": grid.get("stop_losses", [1.5, 2.0, 2.5] if settings.USE_ATR_EXITS else [5, 7, 10]),
            "take_profits": grid.get("take_profits", [2.0, 3.0, 4.0] if settings.USE_ATR_EXITS else [10, 15, 20]),
            "buy_thresholds": grid.get("buy_thresholds", [70, 80, 90]),
            "holding_periods": grid.get("holding_periods", [10, 20, 30]),
        },
        fold_dates=[],
    )

    for strat in strategies:

        print(f"\nTesting Strategy: {strat.identifier}")
        print(f"Description: {strat.description}")
        print("-" * 60)

        for stock in market.stocks.values():
            strat.score(stock, market)

        ranked_stocks = sorted(
            market.stocks.values(),
            key=lambda s: s.score,
            reverse=True
        )

        result = RollingWalkForward(
            strat,
            market=market,
            n_folds=n_folds,
            initial_train_ratio=initial_train_ratio,
            parameter_grid=parameter_grid,
            progress_callback=(console_progress.update if console_progress else None),
        ).run(ranked_stocks)

        fold_status_by_id = {
            item["fold"]: item for item in result.get("fold_statuses", [])
        }
        for fold in result.get("fold_reports", []):
            if "audit" not in fold:
                fold_audit = new_audit()
                audit_fold(fold["train_end"], fold["test_start"], fold_audit, fold["fold"])
                audit_trades(fold["report"].trades, market, fold["fold"], fold_audit)
                fold["audit"] = finalize_report(fold_audit)
                research_run.manifest["fold_dates"].append({
                    "strategy": strat.identifier,
                    "fold": fold["fold"],
                    "train_end": fold["train_end"],
                    "test_start": fold["test_start"],
                    "test_end": fold["test_end"],
                    "fold_status": fold_status_by_id.get(
                        fold["fold"], {}
                    ).get("status", "evaluated"),
                    "fold_note": fold_status_by_id.get(
                        fold["fold"], {}
                    ).get("reason", ""),
                    "selected_parameters": {
                        "stop_loss": fold["stop_loss"],
                        "take_profit": fold["take_profit"],
                        "buy_threshold": fold["buy_threshold"],
                        "holding_period_days": fold["holding_period"],
                    },
                    "audit_status": fold["audit"]["status"],
                })
                research_run.write_manifest()

        fold_reports = result.get("fold_reports", [])
        aggregate_report = result.get("aggregate_report")

        strategy_runs.append({
            "strategy": strat,
            "fold_reports": fold_reports,
            "fold_statuses": result.get("fold_statuses", []),
            "aggregate_report": aggregate_report,
            "optimization_runs": result.get("optimization_runs", []),
        })

        if aggregate_report is not None:

            ReportPrinter().print(aggregate_report, market=market)

            returns = [
                fr["report"].portfolio.total_return()
                for fr in fold_reports
            ]

            profitable_folds = sum(1 for r in returns if r > 0)

            summaries.append({
                "metadata": strat.metadata(),
                "return": aggregate_report.portfolio.total_return(),
                "cagr": aggregate_report.cagr,
                "sharpe": aggregate_report.sharpe_ratio,
                "max_drawdown": aggregate_report.max_drawdown,
                "win_rate": aggregate_report.statistics["win_rate"],
                "profit_factor": aggregate_report.analytics.get("profit_factor", 0),
                "trade_count": aggregate_report.statistics["total_trades"],
                "profitable_folds": profitable_folds,
                "total_folds": len(fold_reports)
            })
            if console_progress:
                console_progress.write(
                    f"{strat.identifier}: {aggregate_report.portfolio.total_return():+.2f}% "
                    f"| PF {aggregate_report.analytics.get('profit_factor', 0):.2f} "
                    f"| {aggregate_report.statistics.get('total_trades', 0)} trades "
                    f"| {len(fold_reports)} folds in OOS window"
                )
        elif console_progress:
            console_progress.write(f"{strat.identifier}: no qualifying out-of-sample results")

    # Compare every strategy on identical out-of-sample folds. When no
    # training parameters qualify, that fold is represented as a cash period.
    if strategy_runs:
        common_folds = set(fr["fold"] for fr in strategy_runs[0]["fold_reports"])
        for run in strategy_runs[1:]:
            common_folds.intersection_update(fr["fold"] for fr in run["fold_reports"])
    else:
        common_folds = set()

    for run in strategy_runs:
        excess_by_fold = {
            fr["fold"]: fr.get("excess_return") for fr in run["fold_reports"]
        }
        return_by_fold = {
            fr["fold"]: fr["report"].portfolio.total_return()
            for fr in run["fold_reports"]
        }
        benchmark_by_fold = {
            fr["fold"]: fr.get("benchmark_return")
            for fr in run["fold_reports"]
        }
        matched_excess = [
            excess_by_fold[fold_id]
            for fold_id in sorted(common_folds)
            if excess_by_fold.get(fold_id) is not None
        ]
        matched_returns = [
            return_by_fold[fold_id]
            for fold_id in sorted(common_folds)
            if fold_id in return_by_fold and benchmark_by_fold.get(fold_id) is not None
        ]
        matched_benchmark = [
            benchmark_by_fold[fold_id]
            for fold_id in sorted(common_folds)
            if fold_id in return_by_fold and benchmark_by_fold.get(fold_id) is not None
        ]
        run["common_fold_excess_return"] = (
            sum(matched_excess) / len(matched_excess) if matched_excess else None
        )
        run["common_fold_return"] = (
            sum(matched_returns) / len(matched_returns) if matched_returns else None
        )
        run["common_fold_benchmark_return"] = (
            sum(matched_benchmark) / len(matched_benchmark)
            if matched_benchmark else None
        )
        run["common_fold_count"] = len(matched_excess)

    for summary in summaries:
        run = next(
            (item for item in strategy_runs
             if item["strategy"].identifier == summary["metadata"]["identifier"]),
            None,
        )
        summary["common_fold_excess_return"] = (
            run["common_fold_excess_return"] if run else None
        )
        summary["common_fold_return"] = run["common_fold_return"] if run else None
        summary["common_fold_benchmark_return"] = (
            run["common_fold_benchmark_return"] if run else None
        )
        summary["common_fold_count"] = run["common_fold_count"] if run else 0

    summaries.sort(key=lambda x: x["return"], reverse=True)

    print("\n" + "=" * 60)
    print(f"STRATEGY COMPARISON - {market_config.name} (ROLLING, MULTI-PERIOD)")
    print("=" * 60)

    for s in summaries:
        excess_label = (
            f"Common {s['common_fold_count']} folds: strategy "
            f"{s['common_fold_return']:+.2f}% | "
            f"{market_config.index_label} {s['common_fold_benchmark_return']:+.2f}% | "
            f"cash +0.00% | excess {s['common_fold_excess_return']:+.2f} pts"
            if s["common_fold_excess_return"] is not None
            else f"Common-fold comparison vs {market_config.index_label}: N/A"
        )
        print(
            f"{s['metadata']['description'][:40]:<40} "
            f"{s['metadata']['identifier']:<25}"
            f"Return: {s['return']:>8.2f}%   "
            f"CAGR: {s['cagr']:>7.2f}%   "
            f"Sharpe: {s['sharpe']:>6.2f}   "
            f"MaxDD: {s['max_drawdown']:>6.2f}%   "
            f"WR: {s['win_rate']:>6.2f}%   "
            f"PF: {s['profit_factor']:.2f}   "
            f"Trades: {s['trade_count']:>4}   "
            f"Consistent: {s['profitable_folds']}/{s['total_folds']} folds   "
            f"{excess_label}"
        )

    ResearchExporter().export(strategy_runs, market)

    # Store a compact audit alongside the root CSVs used by the dashboard.
    full_audit = new_audit()
    full_audit["checks"].extend(market_audit["checks"])
    full_audit["errors"].extend(market_audit["errors"])
    full_audit["warnings"].extend(market_audit["warnings"])
    for run in strategy_runs:
        for fold in run["fold_reports"]:
            fold_audit = fold.get("audit", new_audit())
            full_audit["checks"].extend(fold_audit["checks"])
            full_audit["errors"].extend(fold_audit["errors"])
            full_audit["warnings"].extend(fold_audit["warnings"])
    finalize_report(full_audit)
    research_run.update(audit=full_audit)

    analysis_path = consolidate_analysis_csv(
        Path(__file__).resolve().parent / "kanditrades_analysis.csv"
    )

    # Keep the consolidated analysis table with the run archive.
    run_outputs = research_run.output_dir / "exports"
    run_outputs.mkdir(parents=True, exist_ok=True)
    shutil.copy2(analysis_path, run_outputs / analysis_path.name)
    with (research_run.output_dir / "audit.json").open("w") as target:
        json.dump(full_audit, target, indent=2, default=str)
        target.write("\n")
    research_run.finish("complete" if not full_audit["errors"] else "audit_failed")
    print(f"Research run archive: {research_run.output_dir}")

    best = summaries[0] if summaries else None
    if best and best["return"] > 0:
        best_desc = (
            f"highest historical return: {best['metadata']['identifier']} "
            f"({best['return']:+.2f}%)"
        )
    elif best:
        best_desc = (
            f"least negative: {best['metadata']['identifier']} "
            f"({best['return']:+.2f}%); no strategy was profitable"
        )
    else:
        best_desc = "no qualifying results"
    return f"{market_config.flag} {market_config.name}: {len(strategies)} strategies tested, {best_desc}"


def ensure_ml_model(console_progress=None):
    """Load the India model or train it when its artifact is missing/legacy."""
    model_path = Path(__file__).resolve().parent / "models" / "ml_signal_model.pkl"
    model = MLSignalModel(model_path=str(model_path))
    try:
        model.load()
        status = f"ML model ready (eligible from {model.safe_after_date.date()})"
    except Exception as load_error:
        message = (
            "ML model needs training; preparing the NIFTY 50 training data. "
            "This can take a while on the first run."
        )
        if console_progress:
            console_progress.write(message)
        else:
            print(message)

        try:
            trained_model = train_ml_model(
                model_path=str(model_path),
                verbose=False,
            )
            if trained_model is None:
                raise RuntimeError("the trainer produced no training samples")
            model = MLSignalModel(model_path=str(model_path))
            model.load()
        except Exception as train_error:
            raise RuntimeError(
                "ML training failed; the India research run stopped so it "
                "cannot silently report results without the requested ML strategy. "
                f"Original model issue: {load_error}. Training issue: {train_error}"
            ) from train_error
        status = f"ML model trained (eligible from {model.safe_after_date.date()})"

    if console_progress:
        console_progress.write(status)
    else:
        print(status)
    return model


def main(console_progress=None):
    print("=" * 60)
    print("KANDITRADES")
    print("Market        : India (NIFTY50)")
    print("Research      : all strategies, 4 scheduled folds, sequential order")
    print(f"Optimization  : parallel parameter sweeps, max {settings.MAX_WORKER_PROCESSES} workers")
    print("=" * 60)

    ensure_ml_model(console_progress=console_progress)

    recap = [run_india_research(console_progress=console_progress)]

    print("\n" + "=" * 60)
    print("INDIA RESEARCH COMPLETE")
    print("=" * 60)
    for line in recap:
        print(f"  {line}")

    return recap


def ask_to_open_dashboard(terminal):
    terminal.write("\nOpen the dashboard? [y/N]: ")
    terminal.flush()
    try:
        answer = sys.stdin.readline()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in {"y", "yes"}


if __name__ == "__main__":
    parse_args()
    os.chdir(Path(__file__).resolve().parent)
    log_directory = Path(__file__).resolve().parent / "logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    log_path = log_directory / f"kanditrades_run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.txt"
    terminal = sys.stdout
    succeeded = True
    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        progress = TerminalProgress(terminal, log_file)
        try:
            with redirect_stdout(log_file), redirect_stderr(log_file):
                main(console_progress=progress)
        except Exception as exc:
            succeeded = False
            traceback.print_exc(file=log_file)
            progress.finish_line()
            terminal.write(f"Run failed: {exc}\n")
            terminal.flush()
        finally:
            progress.finish_line()
    if not succeeded:
        raise SystemExit(1)
    if ask_to_open_dashboard(terminal):
        run_dashboard_until_stopped(open_browser=True, console_progress=progress)
