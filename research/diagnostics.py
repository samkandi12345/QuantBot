"""Aggregate descriptive diagnostics for executed out-of-sample trades."""

from collections import defaultdict
import math
import statistics

import config.settings as settings
from backtesting.portfolio import Portfolio


COST_MULTIPLIERS = settings.COST_SENSITIVITY_MULTIPLIERS
SLIPPAGE_SCENARIOS_BPS = settings.SLIPPAGE_SENSITIVITY_BPS_PER_SIDE


def _replay_aggregate_return(
    trades, starting_capital, cost_multiplier, slippage_bps=0
):
    """Replay concurrent positions under fee and per-side slippage scenarios."""
    cash = starting_capital
    brokerage_charges = 0.0
    other_charges = 0.0
    calculator = Portfolio(starting_capital=starting_capital)
    open_positions = []
    daily_entries = {}
    slippage = slippage_bps / 10000

    def settle(position):
        nonlocal cash, brokerage_charges, other_charges
        trade = position["trade"]
        invested = position["invested"]
        gross_factor = 1 + float(trade.return_percent) / 100
        slipped_factor = gross_factor * (1 - slippage) / (1 + slippage)
        exit_value = invested * slipped_factor
        turnover = invested + exit_value
        brokerage = turnover * settings.BROKERAGE_RATE
        brokerage_gst = brokerage * settings.GST_RATE
        total_charges = calculator.calculate_costs(invested, exit_value)
        non_broker_charges = max(0.0, total_charges - brokerage - brokerage_gst)
        charges = brokerage + brokerage_gst + non_broker_charges * cost_multiplier
        brokerage_charges += brokerage + brokerage_gst
        other_charges += non_broker_charges * cost_multiplier
        cash += exit_value - charges

    def settle_before(date):
        remaining = []
        matured = []
        for position in open_positions:
            if position["trade"].sell_date < date:
                matured.append(position)
            else:
                remaining.append(position)
        open_positions[:] = remaining
        for position in sorted(matured, key=lambda item: item["trade"].sell_date):
            settle(position)

    for trade in sorted(trades, key=lambda item: item.buy_date):
        settle_before(trade.buy_date)
        if (
            any(position["trade"].symbol == trade.symbol for position in open_positions)
            or len(open_positions) >= settings.MAX_OPEN_POSITIONS
            or daily_entries.get(trade.buy_date, 0) >= settings.MAX_DAILY_TRADES
        ):
            continue
        invested = cash * settings.POSITION_SIZE
        if invested <= 0:
            continue
        cash -= invested
        open_positions.append({"trade": trade, "invested": invested})
        daily_entries[trade.buy_date] = daily_entries.get(trade.buy_date, 0) + 1

    for position in sorted(open_positions, key=lambda item: item["trade"].sell_date):
        settle(position)
    return (
        (cash - starting_capital) / starting_capital * 100,
        brokerage_charges,
        other_charges,
    )


def cost_sensitivity_rows(strategy_runs):
    """Compare aggregate returns under scaled versions of modeled fees."""
    rows = []
    for run in strategy_runs:
        report = run["aggregate_report"]
        if report is None:
            continue
        for multiplier in COST_MULTIPLIERS:
            for slippage_bps in SLIPPAGE_SCENARIOS_BPS:
                result, brokerage_charges, other_charges = _replay_aggregate_return(
                    report.trades,
                    report.portfolio.starting_capital,
                    multiplier,
                    slippage_bps,
                )
                rows.append({
                    "Strategy": run["strategy"].identifier,
                    "Other Charges Multiplier": multiplier,
                    "Slippage BPS Per Side": slippage_bps,
                    "Brokerage Rate": settings.BROKERAGE_RATE,
                    "Brokerage Charges": brokerage_charges,
                    "Other Modeled Charges": other_charges,
                    "Total Modeled Charges": brokerage_charges + other_charges,
                    "Return %": result,
                    "Trade Count": len(report.trades),
                    "Scenario": "same concurrent account; slippage applied on entry and exit",
                })
    return rows

def exit_regime_summary(strategy_runs, market):
    """Summarize realized trades by strategy, fold, exit reason, and regime."""
    groups = defaultdict(list)
    for run in strategy_runs:
        strategy = run["strategy"].identifier
        for fold in run["fold_reports"]:
            for trade in fold["report"].trades:
                regime = market.regime_as_of(trade.buy_date)
                regime = getattr(regime, "value", str(regime))
                groups[(strategy, fold["fold"], trade.exit_reason, regime)].append(trade)

    rows = []
    for (strategy, fold_id, exit_reason, regime), trades in sorted(groups.items()):
        net_returns = [
            float(getattr(trade, "net_return_percent", trade.return_percent))
            for trade in trades
        ]
        gross_returns = [float(trade.return_percent) for trade in trades]
        gains = sum(value for value in net_returns if value > 0)
        losses = -sum(value for value in net_returns if value < 0)
        profit_factor = gains / losses if losses else (math.inf if gains else 0.0)
        rows.append({
            "Strategy": strategy,
            "Fold": fold_id,
            "Exit Reason": exit_reason,
            "Entry Regime": regime,
            "Trade Count": len(trades),
            "Win Rate %": 100 * sum(value > 0 for value in net_returns) / len(trades),
            "Average Gross Return %": statistics.mean(gross_returns),
            "Average Net Return %": statistics.mean(net_returns),
            "Median Net Return %": statistics.median(net_returns),
            "Profit Factor": profit_factor,
            "Average Holding Days": statistics.mean(trade.holding_days for trade in trades),
            "Modeled Costs": sum(float(getattr(trade, "cost_amount", 0.0)) for trade in trades),
        })
    return rows
