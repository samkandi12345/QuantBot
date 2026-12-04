"""Configuration for the supported Indian equity market."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MarketConfig:
    code: str                  # stable internal market id
    name: str                  # display name
    flag: str                  # emoji flag for the UI
    currency_code: str         # ISO currency code
    currency_symbol: str       # display symbol
    yf_suffix: str             # appended to bare tickers for yfinance
    index_symbol: str          # yfinance symbol for the benchmark index
    index_label: str           # human label for the benchmark, e.g. "NIFTY 50"
    exchange_label: str        # exchange label

    def to_yf_symbol(self, symbol: str) -> str:
        """Build the yfinance ticker for a bare local symbol."""
        symbol = symbol.strip().upper()
        if symbol.startswith("^"):
            # Already an index/raw symbol - don't append a suffix.
            return symbol
        return f"{symbol}{self.yf_suffix}"

    def cache_key(self, symbol: str) -> str:
        """Filesystem-safe cache key for a symbol under this market.

        Keep the historical Indian cache naming so existing price files
        continue to work without a re-download.
        """
        safe = symbol.replace("^", "IDX_").replace("/", "_")
        return safe


INDIA = MarketConfig(
    code="IN",
    name="India",
    flag="🇮🇳",
    currency_code="INR",
    currency_symbol="₹",
    yf_suffix=".NS",
    index_symbol="^NSEI",
    index_label="NIFTY 50",
    exchange_label="NSE/BSE",
)
