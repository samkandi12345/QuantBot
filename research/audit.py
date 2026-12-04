"""Integrity checks for cached market data and out-of-sample trades."""

import math

import pandas as pd

from data.nifty50_history import (
    membership_as_of,
    validate_research_coverage,
    valid_price_window,
)


REQUIRED_OHLCV = ("Open", "High", "Low", "Close", "Volume")


def new_audit():
    return {"status": "passed", "checks": [], "errors": [], "warnings": []}


def _check(report, name, passed, message, severity="error"):
    report["checks"].append({
        "name": name,
        "status": "passed" if passed else severity,
        "message": message,
    })
    if not passed and severity == "error":
        report["errors"].append(message)
    elif not passed:
        report["warnings"].append(message)


def _validate_frame(frame, label, report):
    if frame is None or frame.empty:
        _check(report, f"{label}_present", False, f"{label} price history is empty")
        return
    missing = [column for column in REQUIRED_OHLCV if column not in frame]
    _check(report, f"{label}_ohlcv_columns", not missing,
           f"{label} missing OHLCV columns: {missing}" if missing
           else f"{label} contains required OHLCV columns")
    if missing:
        return

    index = frame.index
    _check(report, f"{label}_dates_unique", index.is_unique,
           f"{label} contains duplicate price dates")
    _check(report, f"{label}_dates_monotonic", index.is_monotonic_increasing,
           f"{label} price dates are not monotonic")
    values = frame.loc[:, REQUIRED_OHLCV].apply(pd.to_numeric, errors="coerce")
    finite = bool(values.notna().all().all() and values.map(math.isfinite).all().all())
    _check(report, f"{label}_finite_ohlcv", finite,
           f"{label} has missing or non-finite OHLCV values")
    if not finite:
        return
    positive = bool((values[["Open", "High", "Low", "Close"]] > 0).all().all())
    _check(report, f"{label}_positive_prices", positive,
           f"{label} has zero or negative prices")
    ranges = bool(
        (values["High"] >= values["Low"]).all()
        and (values["High"] >= values[["Open", "Close"]].max(axis=1)).all()
        and (values["Low"] <= values[["Open", "Close"]].min(axis=1)).all()
        and (values["Volume"] >= 0).all()
    )
    _check(report, f"{label}_ohlc_ranges", ranges,
           f"{label} has invalid OHLC bounds or negative volume")


def audit_market(market, symbols, research=True):
    report = new_audit()
    _validate_frame(market.index_data, "benchmark", report)
    benchmark_provenance = getattr(market, "index_data_provenance", None) or {}
    benchmark_adjusted = (
        benchmark_provenance.get("source") == "yahoo_finance"
        and benchmark_provenance.get("auto_adjust") is True
        and bool(benchmark_provenance.get("sha256"))
        and bool(benchmark_provenance.get("fetched_at_utc"))
    )
    _check(
        report,
        "benchmark_adjustment_provenance",
        benchmark_adjusted,
        "Benchmark history must have verified Yahoo auto_adjust=True cache provenance",
    )
    tri = getattr(market, "total_return_index_data", None)
    tri_provenance = getattr(market, "total_return_index_provenance", None) or {}
    tri_valid = (
        tri is not None and not tri.empty and "Close" in tri
        and tri.index.is_unique and tri.index.is_monotonic_increasing
        and bool((pd.to_numeric(tri["Close"], errors="coerce") > 0).all())
        and tri_provenance.get("source") == "nse_indices_tri"
        and bool(tri_provenance.get("sha256"))
        and bool(tri_provenance.get("fetched_at_utc"))
    )
    _check(
        report, "benchmark_total_return_index", tri_valid,
        "NIFTY 50 Total Return Index history and source provenance are required",
    )
    for symbol, stock in market.stocks.items():
        _validate_frame(stock.data, f"stock_{symbol}", report)
        provenance = getattr(stock, "price_data_provenance", None) or {}
        adjusted = (
            provenance.get("source") == "yahoo_finance"
            and provenance.get("auto_adjust") is True
            and bool(provenance.get("sha256"))
            and bool(provenance.get("fetched_at_utc"))
        )
        _check(
            report,
            f"stock_{symbol}_adjustment_provenance",
            adjusted,
            f"{symbol} history must have verified Yahoo auto_adjust=True cache provenance",
        )
    if research:
        gaps = validate_research_coverage(market, symbols)
        _check(report, "membership_price_coverage", not gaps,
               "; ".join(gaps) if gaps else
               "Required price histories overlap supported NIFTY membership windows")
    return finalize_report(report)


def audit_fold(train_end, test_start, report, fold_id):
    valid = train_end < test_start
    _check(report, f"fold_{fold_id}_chronological", valid,
           f"Fold {fold_id}: train end {train_end} must be before test start {test_start}")
    return valid


def audit_trades(trades, market, fold_id, report):
    stock_lookup = market.stocks
    checked = 0
    for trade in trades:
        prefix = f"fold_{fold_id}_trade_{checked}"
        signal_date = getattr(trade, "signal_date", None)
        _check(report, f"{prefix}_signal_before_entry",
               signal_date is not None and signal_date < trade.buy_date,
               f"{trade.symbol}: missing signal date or signal is not before entry")
        stock = stock_lookup.get(trade.symbol)
        if stock is not None and signal_date is not None:
            dates = stock.data.index
            loc = dates.get_indexer([signal_date])[0]
            next_day_ok = loc >= 0 and loc + 1 < len(dates) and dates[loc + 1] == trade.buy_date
            fill_ok = next_day_ok and trade.buy_price == stock.data["Open"].iloc[loc + 1]
            _check(report, f"{prefix}_next_open", fill_ok,
                   f"{trade.symbol}: entry is not at the next available session open")
        else:
            _check(report, f"{prefix}_stock_data", False,
                   f"{trade.symbol}: trade has no matching stock history or signal date")
        prices_ok = all(pd.notna(value) and value > 0
                        for value in (trade.buy_price, trade.sell_price))
        _check(report, f"{prefix}_prices", prices_ok,
               f"{trade.symbol}: missing or invalid entry/exit price")
        _check(report, f"{prefix}_feature_cutoff",
               getattr(trade, "feature_cutoff_date", None) == signal_date,
               f"{trade.symbol}: feature cutoff does not match its signal date")
        if signal_date is not None:
            _check(report, f"{prefix}_membership",
                   membership_as_of(trade.symbol, signal_date),
                   f"{trade.symbol}: signal date is outside supported NIFTY membership")
            _check(report, f"{prefix}_corporate_action_window",
                   valid_price_window(trade.symbol, trade.buy_date, trade.sell_date),
                   f"{trade.symbol}: trade crosses a known corporate-action window")
        checked += 1
    return checked


def finalize_report(report):
    report["status"] = "failed" if report["errors"] else (
        "passed_with_warnings" if report["warnings"] else "passed"
    )
    return report
