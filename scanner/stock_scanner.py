import json
import hashlib
import http.cookiejar
import os
import ssl
import time
import urllib.request
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf
import certifi
from tqdm import tqdm

from models.stock import Stock
from models.market import Market

from config.settings import DATA_PERIOD
from config.markets import MarketConfig, INDIA
import config.settings as settings
from data.nifty50_history import price_data_symbol


class StockScanner:
    """
    Downloads Indian equity OHLCV data from Yahoo Finance, with an
    optional on-disk cache (config.settings.DATA_CACHE_ENABLED). Caching
    means repeated runs during a research session don't re-hit the
    network for every symbol, and results stay reproducible within the
    cache window instead of silently changing if prices get re-fetched
    mid-session.

    Indian ticker aliases and cache naming are handled centrally so
    historical NIFTY constituents continue to use the correct price series.
    """

    def __init__(self, market_config: MarketConfig = INDIA):
        self.market_config = market_config

    @staticmethod
    def _normalize_datetime_index(data):
        """Normalize daily timestamps to naive Indian exchange dates."""
        if data is None or data.empty:
            return data

        data = data.copy()
        index = pd.DatetimeIndex(pd.to_datetime(data.index))
        if index.tz is not None:
            index = index.tz_localize(None)
        elif (index.hour == 18).all() and (index.minute == 30).all():
            # Older versions converted India midnight +05:30 through UTC
            # before saving, leaving cached dates at 18:30 on the prior day.
            index += pd.Timedelta(hours=5, minutes=30)
        data.index = index.normalize()
        return data

    def _cache_path(self, symbol):
        os.makedirs(settings.DATA_CACHE_DIR, exist_ok=True)
        cache_key = self.market_config.cache_key(symbol)
        return os.path.join(
            settings.DATA_CACHE_DIR, f"{cache_key}_{DATA_PERIOD}.csv"
        )

    @staticmethod
    def _cache_metadata_path(path):
        return f"{path}.meta.json"

    def _load_cache_metadata(self, path, symbol):
        metadata_path = self._cache_metadata_path(path)
        try:
            with open(metadata_path, "r", encoding="utf-8") as source:
                metadata = json.load(source)
            with open(path, "rb") as source:
                digest = hashlib.sha256(source.read()).hexdigest()
            if (
                metadata.get("source") != "yahoo_finance"
                or metadata.get("auto_adjust") is not True
                or metadata.get("symbol") != self.market_config.to_yf_symbol(symbol)
                or metadata.get("period") != DATA_PERIOD
                or metadata.get("sha256") != digest
            ):
                return None
            return metadata
        except (OSError, ValueError, TypeError):
            # Legacy cache files have no adjustment provenance and must be
            # refreshed before they can be used for research.
            return None

    def _load_from_cache(self, symbol):
        if not settings.DATA_CACHE_ENABLED:
            return None

        path = self._cache_path(symbol)

        if not os.path.exists(path):
            return None

        age_hours = (time.time() - os.path.getmtime(path)) / 3600

        if age_hours > settings.DATA_CACHE_MAX_AGE_HOURS:
            return None

        metadata = self._load_cache_metadata(path, symbol)
        if metadata is None:
            return None

        try:
            data = pd.read_csv(path, index_col=0, parse_dates=True)
            data = self._normalize_datetime_index(data)
            if data.empty:
                return None
            return data, metadata
        except Exception:
            # A corrupt/partial cache file should never break a scan -
            # just fall through and re-download.
            return None

    def _save_to_cache(self, symbol, data):
        if not settings.DATA_CACHE_ENABLED or data is None or data.empty:
            return

        try:
            path = self._cache_path(symbol)
            data.to_csv(path)
            with open(path, "rb") as source:
                digest = hashlib.sha256(source.read()).hexdigest()
            metadata = {
                "source": "yahoo_finance",
                "symbol": self.market_config.to_yf_symbol(symbol),
                "period": DATA_PERIOD,
                "auto_adjust": True,
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "sha256": digest,
            }
            with open(self._cache_metadata_path(path), "w", encoding="utf-8") as target:
                json.dump(metadata, target, indent=2, sort_keys=True)
        except Exception:
            # Caching is a pure optimization; never fail the scan
            # because a cache write failed (e.g. read-only filesystem).
            pass

    # ---- Fundamentals (P/E, market cap, EPS, margins, D/E) ----
    #
    # Opt-in via config.settings.FETCH_FUNDAMENTALS (default False - see
    # that setting's comment for why). Cached separately from OHLCV data
    # since Ticker.info is slower/less reliable and changes much less
    # often than price history.

    FUNDAMENTALS_FIELDS = {
        "pe_ratio": "trailingPE",
        "forward_pe": "forwardPE",
        "market_cap": "marketCap",
        "eps": "trailingEps",
        "profit_margin": "profitMargins",
        "debt_to_equity": "debtToEquity",
        "free_cashflow": "freeCashflow",
    }

    def _fundamentals_cache_path(self, symbol):
        os.makedirs(settings.DATA_CACHE_DIR, exist_ok=True)
        cache_key = self.market_config.cache_key(symbol)
        return os.path.join(
            settings.DATA_CACHE_DIR, f"{cache_key}_fundamentals.json"
        )

    def _load_fundamentals_from_cache(self, symbol):
        path = self._fundamentals_cache_path(symbol)

        if not os.path.exists(path):
            return None

        age_hours = (time.time() - os.path.getmtime(path)) / 3600
        if age_hours > settings.FUNDAMENTALS_CACHE_MAX_AGE_HOURS:
            return None

        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            # A corrupt/partial cache file should never break a scan.
            return None

    def _save_fundamentals_to_cache(self, symbol, fundamentals):
        try:
            with open(self._fundamentals_cache_path(symbol), "w") as f:
                json.dump(fundamentals, f)
        except Exception:
            # Caching is a pure optimization; never fail the scan
            # because a cache write failed (e.g. read-only filesystem).
            pass

    def get_fundamentals(self, symbol):
        """
        Returns a dict of curated fundamentals fields (see
        FUNDAMENTALS_FIELDS), each value None if yfinance didn't have
        it for this ticker. Returns {} (not None, not a raised
        exception) on any failure - a missing/failed fundamentals pull
        must never crash a scan or block price-based scoring, since
        coverage varies a lot by ticker (see config/settings.py).
        """
        cached = self._load_fundamentals_from_cache(symbol)
        if cached is not None:
            return cached

        try:
            source_symbol = price_data_symbol(symbol)
            yf_symbol = self.market_config.to_yf_symbol(source_symbol)
            info = yf.Ticker(yf_symbol).info or {}
            fundamentals = {
                key: info.get(yf_key)
                for key, yf_key in self.FUNDAMENTALS_FIELDS.items()
            }
        except Exception:
            fundamentals = {}

        self._save_fundamentals_to_cache(symbol, fundamentals)
        return fundamentals

    def get_stock(self, symbol):
        source_symbol = price_data_symbol(symbol)
        cached = self._load_from_cache(source_symbol)

        if cached is not None:
            data, provenance = cached
            stock = Stock(symbol, data)
        else:
            yf_symbol = self.market_config.to_yf_symbol(source_symbol)
            ticker = yf.Ticker(yf_symbol)
            data = ticker.history(period=DATA_PERIOD, auto_adjust=True)
            data = self._normalize_datetime_index(data)
            self._save_to_cache(source_symbol, data)
            stock = Stock(symbol, data)
            provenance = self._load_cache_metadata(
                self._cache_path(source_symbol), source_symbol
            ) or {
                "source": "yahoo_finance",
                "symbol": yf_symbol,
                "period": DATA_PERIOD,
                "auto_adjust": True,
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "sha256": None,
            }

        stock.price_data_provenance = provenance

        if settings.FETCH_FUNDAMENTALS:
            stock.fundamentals = self.get_fundamentals(symbol)

        return stock

    def get_index_data(self):
        """
        Downloads the NIFTY 50 benchmark index.
        A failure here (rate limit, network issue, bad symbol) must not
        crash the whole scan - it degrades to an empty index series,
        which MarketRegimeDetector and Market.benchmark_return already
        handle safely (regime falls back to SIDEWAYS, benchmark
        comparisons are simply skipped).
        """
        index_symbol = self.market_config.index_symbol

        cached = self._load_from_cache(index_symbol)

        if cached is not None:
            data, provenance = cached
            self.index_data_provenance = provenance
            return data

        try:
            index = yf.Ticker(index_symbol)
            data = index.history(period=DATA_PERIOD, auto_adjust=True)
            data = self._normalize_datetime_index(data)
        except Exception:
            print(f"\nWarning: couldn't download index data for {index_symbol}; "
                  "market regime/benchmark comparisons will be limited.")
            # Keep the same shape (a "Close" column) as real OHLCV data,
            # just empty - downstream regime detection and benchmark
            # comparisons already treat an empty-but-shaped series as
            # "not enough history yet" rather than crashing on a
            # missing column.
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        self._save_to_cache(index_symbol, data)
        self.index_data_provenance = self._load_cache_metadata(
            self._cache_path(index_symbol), index_symbol
        ) or {
            "source": "yahoo_finance",
            "symbol": index_symbol,
            "period": DATA_PERIOD,
            "auto_adjust": True,
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": None,
        }

        return data

    def get_total_return_index_data(self):
        """Load NIFTY 50 TRI history from NSE Indices' historical-data service."""
        path = os.path.join(settings.DATA_CACHE_DIR, f"NIFTY50_TRI_{DATA_PERIOD}.csv")
        metadata_path = f"{path}.meta.json"
        if settings.DATA_CACHE_ENABLED:
            try:
                with open(metadata_path, encoding="utf-8") as source:
                    metadata = json.load(source)
                with open(path, "rb") as source:
                    digest = hashlib.sha256(source.read()).hexdigest()
                age_hours = (time.time() - os.path.getmtime(path)) / 3600
                if (
                    metadata.get("source") == "nse_indices_tri"
                    and metadata.get("sha256") == digest
                    and age_hours <= settings.DATA_CACHE_MAX_AGE_HOURS
                ):
                    data = pd.read_csv(path, index_col=0, parse_dates=True)
                    if not data.empty and "Close" in data:
                        self.total_return_index_provenance = metadata
                        return self._normalize_datetime_index(data)
            except (OSError, ValueError, TypeError):
                pass

        end_date = pd.Timestamp.now().normalize()
        start_date = end_date - pd.DateOffset(years=5)
        tls_context = ssl.create_default_context(cafile=certifi.where())
        cookies = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(cookies),
            urllib.request.HTTPSHandler(context=tls_context),
        )
        # The site's ASP.NET endpoint expects a session established by the
        # historical-data page before it accepts the JSON request.
        opener.open(
            urllib.request.Request(
                "https://www.niftyindices.com/reports/historical-data",
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/131.0.0.0 Safari/537.36"
                    )
                },
            ), timeout=30,
        ).close()
        rows = []
        chunk_start = start_date
        headers = {
            "Content-Type": "application/json; charset=UTF-8",
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "Origin": "https://www.niftyindices.com",
            "X-Requested-With": "XMLHttpRequest",
            "Referer": "https://www.niftyindices.com/reports/historical-data",
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
        }
        while chunk_start <= end_date:
            # The public report form enforces a maximum one-year date span.
            chunk_end = min(chunk_start + pd.Timedelta(days=364), end_date)
            request_data = json.dumps({
                "cinfo": (
                    "{'name':'NIFTY 50','startDate':'"
                    + chunk_start.strftime("%d-%b-%Y")
                    + "','endDate':'" + chunk_end.strftime("%d-%b-%Y")
                    + "','indexName':'NIFTY 50'}"
                )
            }).encode("utf-8")
            request = urllib.request.Request(
                "https://www.niftyindices.com/Backpage.aspx/getTotalReturnIndexString",
                data=request_data, headers=headers, method="POST",
            )
            with opener.open(request, timeout=30) as response:
                response_url = response.geturl()
                response_status = response.status
                raw_response = response.read().decode("utf-8-sig", errors="replace")
            try:
                payload = json.loads(raw_response)
            except json.JSONDecodeError as error:
                raise RuntimeError(
                    "NSE Indices TRI endpoint returned a non-JSON response: "
                    + f"HTTP {response_status} at {response_url}; "
                    + repr(raw_response[:400])
                ) from error
            chunk_rows = payload.get("d", payload) if isinstance(payload, dict) else payload
            if isinstance(chunk_rows, str):
                chunk_rows = json.loads(chunk_rows)
            if isinstance(chunk_rows, dict):
                chunk_rows = chunk_rows.get("data", chunk_rows.get("Data", []))
            if not isinstance(chunk_rows, list):
                raise RuntimeError("NSE Indices returned an invalid NIFTY 50 TRI response")
            rows.extend(chunk_rows)
            chunk_start = chunk_end + pd.Timedelta(days=1)
        if not rows:
            raise RuntimeError("NSE Indices returned no NIFTY 50 TRI observations")

        frame = pd.DataFrame(rows)
        date_column = next((c for c in ("Date", "date", "HistoricalDate") if c in frame), None)
        value_column = next((c for c in (
            "TotalReturnsIndex", "Total Return Index", "TRI_Value", "TRI", "Close"
        ) if c in frame), None)
        if date_column is None or value_column is None:
            raise RuntimeError(f"Unexpected NIFTY TRI response columns: {list(frame.columns)}")
        frame[date_column] = pd.to_datetime(frame[date_column], dayfirst=True, errors="coerce")
        frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")
        frame = frame.dropna(subset=[date_column, value_column])
        frame = frame.set_index(date_column).sort_index()
        frame.index = pd.DatetimeIndex(frame.index).normalize()
        frame = frame.loc[~frame.index.duplicated(keep="last"), [value_column]]
        frame.columns = ["Close"]
        if frame.empty or not (frame["Close"] > 0).all():
            raise RuntimeError("NSE Indices returned invalid NIFTY 50 TRI values")

        if settings.DATA_CACHE_ENABLED:
            os.makedirs(settings.DATA_CACHE_DIR, exist_ok=True)
            frame.to_csv(path)
            with open(path, "rb") as source:
                digest = hashlib.sha256(source.read()).hexdigest()
            metadata = {
                "source": "nse_indices_tri",
                "index": "NIFTY 50",
                "period": DATA_PERIOD,
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "sha256": digest,
            }
            with open(metadata_path, "w", encoding="utf-8") as target:
                json.dump(metadata, target, indent=2, sort_keys=True)
        else:
            metadata = {
                "source": "nse_indices_tri", "index": "NIFTY 50",
                "period": DATA_PERIOD, "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "sha256": "downloaded_uncached",
            }
        self.total_return_index_provenance = metadata
        return frame

    def scan_market(self, stocks, progress_callback=None):

        stock_dict = {}

        successful = 0
        failed = 0
        failed_symbols = []
        total = len(stocks)

        print(f"\nScanning {total} {self.market_config.name} stocks...\n")

        progress = None if progress_callback else tqdm(
            stocks, total=total, unit="stock",
            desc=f"{self.market_config.flag} {self.market_config.name}",
        )

        for index, symbol in enumerate(progress if progress is not None else stocks, start=1):
            if progress is not None:
                progress.set_postfix_str(symbol)

            try:
                stock = self.get_stock(symbol)

                if stock.data.empty:
                    failed += 1
                    failed_symbols.append(symbol)
                    if progress_callback:
                        progress_callback(index, total, successful, failed)
                    continue

                if len(stock.data) < 30:
                    failed += 1
                    failed_symbols.append(symbol)
                    if progress_callback:
                        progress_callback(index, total, successful, failed)
                    continue

                stock_dict[symbol] = stock
                successful += 1

            except Exception:
                # One bad ticker (delisted, rate-limited, invalid,
                # temporary API failure, ...) must never crash the
                # whole scan - skip it and keep going.
                failed += 1
                failed_symbols.append(symbol)
            if progress_callback:
                progress_callback(index, total, successful, failed)

        if progress is not None:
            progress.close()
        print()
        print("=" * 50)
        print("SCAN COMPLETE")
        print(f"Market          : {self.market_config.flag} {self.market_config.name}")
        print(f"Stocks Analyzed : {successful}")
        print(f"Failed          : {failed}")
        if failed_symbols:
            shown = ", ".join(failed_symbols[:15])
            more = f" (+{len(failed_symbols) - 15} more)" if len(failed_symbols) > 15 else ""
            print(f"Skipped         : {shown}{more}")
        print("=" * 50)

        index_data = self.get_index_data()

        total_return_index_data = self.get_total_return_index_data()
        market = Market(
            stock_dict, index_data, market_config=self.market_config,
            total_return_index_data=total_return_index_data,
        )
        market.index_data_provenance = getattr(self, "index_data_provenance", None)
        market.total_return_index_provenance = getattr(
            self, "total_return_index_provenance", None
        )
        market.failed_symbols = failed_symbols
        market.requested_symbols = list(stocks)
        return market
