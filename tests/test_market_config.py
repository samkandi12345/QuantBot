"""India-only ticker and cache naming regression checks."""

from config.markets import INDIA
from data.nifty50 import NIFTY50
from scanner.stock_scanner import StockScanner


def test_india_yfinance_symbols():
    assert INDIA.to_yf_symbol("RELIANCE") == "RELIANCE.NS"
    assert INDIA.to_yf_symbol("bajaj-auto") == "BAJAJ-AUTO.NS"
    assert INDIA.to_yf_symbol("^NSEI") == "^NSEI"


def test_india_cache_names_preserve_existing_files():
    assert INDIA.cache_key("RELIANCE") == "RELIANCE"
    assert INDIA.cache_key("^NSEI") == "IDX_NSEI"
    assert StockScanner(market_config=INDIA)._cache_path("RELIANCE").endswith(
        "RELIANCE_5y.csv"
    )


def test_research_universe_is_nifty50():
    assert len(NIFTY50) == 50
    assert "RELIANCE" in NIFTY50
