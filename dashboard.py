"""Local Streamlit dashboard for the latest QuantBot scan export."""

from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import DEFAULT_HOLDING_PERIOD
from config.markets import INDIA
from recommendations import decide


PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / "data_cache"
NUMERIC_COLUMNS = ["Rank", "Close", "SMA", "EMA", "RSI", "MACD", "Signal", "Histogram", "Upper Band", "Middle Band", "Lower Band", "Volume Ratio", "Score", "Normalized Score"]


def market_files():
    """Path to the consolidated QuantBot research export."""
    analysis = PROJECT_ROOT / "quantbot_analysis.csv"
    legacy_analysis = PROJECT_ROOT / "kanditrades_analysis.csv"
    if not analysis.exists() and legacy_analysis.exists():
        analysis = legacy_analysis
    return {"analysis": analysis}


@st.cache_data
def load_results(path: str, modified_time: float) -> pd.DataFrame:
    """Load a fresh copy whenever main.py rewrites the CSV."""
    del modified_time
    data = pd.read_csv(path)
    data = data.loc[data["Dataset"] == "scan"].drop(columns="Dataset")
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


@st.cache_data
def weekly_moves(cache_dir: str, index_cache_key: str) -> pd.DataFrame:
    """Calculate five-trading-day moves from the scan's local price cache."""
    records = []
    for file in Path(cache_dir).glob("*_5y.csv"):
        symbol = file.name.removesuffix("_5y.csv")
        if symbol == index_cache_key:
            continue
        try:
            prices = pd.read_csv(file)
            if "Close" not in prices or len(prices) < 6:
                continue
            close = pd.to_numeric(prices["Close"], errors="coerce").dropna()
            if len(close) >= 6:
                records.append({"Stock": symbol, "Weekly move": (close.iloc[-1] / close.iloc[-6] - 1) * 100})
        except (OSError, ValueError, pd.errors.ParserError):
            continue
    return pd.DataFrame(records)


@st.cache_data
def price_history(symbol: str) -> pd.DataFrame:
    path = CACHE_DIR / f"{symbol}_5y.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        data = pd.read_csv(path, index_col=0, parse_dates=True)
        return data[["Close"]].tail(90).dropna() if "Close" in data else pd.DataFrame()
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame()


def holding_plan(action: str) -> str:
    return {"Buy": f"Up to {DEFAULT_HOLDING_PERIOD} trading days", "Watch": "Wait for a stronger signal", "Sell / Exit": "Exit or avoid a new long position"}.get(action, "Wait for more price history")


def set_view(view: str) -> None:
    st.session_state.view = view


def day_trade_plan(row: pd.Series) -> pd.Series:
    """Conservative intraday reference levels from price range and momentum."""
    close = row["Close"]
    width = abs(row["Upper Band"] - row["Lower Band"])
    risk = max(width * 0.18, close * 0.008) if pd.notna(width) else close * 0.01
    bullish = row["MACD"] > row["Signal"] and row["Close"] >= row["EMA"]
    entry = close if bullish else row["EMA"]
    return pd.Series({
        "Side": "BUY" if bullish else "SELL / AVOID",
        "Entry": entry,
        "Target": entry + risk * 1.6 if bullish else entry - risk * 1.6,
        "Stop loss": entry - risk if bullish else entry + risk,
        "Take profit": entry + risk * 1.6 if bullish else entry - risk * 1.6,
        "Risk / reward": "1 : 1.6",
    })


def long_term_plan(row: pd.Series) -> pd.Series:
    """Swing/investment levels based on trend and Bollinger support/resistance."""
    close = row["Close"]
    support = row["Lower Band"] if pd.notna(row["Lower Band"]) else close * 0.94
    resistance = row["Upper Band"] if pd.notna(row["Upper Band"]) else close * 1.10
    bullish = row["Close"] > row["SMA"] and row["MACD"] > row["Signal"]
    entry = min(close, row["EMA"]) if bullish and pd.notna(row["EMA"]) else close
    return pd.Series({"Investment action": "ACCUMULATE" if bullish else "WATCH", "Entry zone": entry, "Target": max(resistance, close * 1.06), "Stop loss": min(support, close * 0.93), "Horizon": "2–12 weeks"})


def movers_tape(moves: pd.DataFrame) -> None:
    if moves.empty:
        st.caption("Weekly movers will appear after the local price cache is refreshed.")
        return
    cards = []
    for _, item in pd.concat([moves.nlargest(5, "Weekly move"), moves.nsmallest(5, "Weekly move")]).iterrows():
        tone = "up" if item["Weekly move"] >= 0 else "down"
        sign = "+" if item["Weekly move"] >= 0 else ""
        cards.append(f'<span class="ticker-card {tone}">{item["Stock"]} <b>{sign}{item["Weekly move"]:.2f}%</b></span>')
    st.markdown('<div class="ticker-wrap"><div class="ticker-track">' + "&nbsp;".join(cards * 2) + "</div></div>", unsafe_allow_html=True)
    left, right = st.columns(2)
    left.caption("↑ Week’s top performers")
    right.caption("↓ Week’s worst performers")


def stock_explorer(results: pd.DataFrame, key: str, currency_symbol: str) -> None:
    st.subheader(f"All {len(results)} stocks")
    search = st.text_input("Search a company or symbol", key=f"search_{key}")
    visible = results if not search else results[results["Stock"].str.contains(search, case=False, na=False)]
    columns = ["Rank", "Stock", "Action", "Close", "Normalized Score", "Grade", "RSI", "Volume Ratio"]
    st.dataframe(visible[columns].sort_values(["Normalized Score", "Stock"], ascending=[False, True]), use_container_width=True, hide_index=True, column_config={"Close": st.column_config.NumberColumn(f"Last close ({currency_symbol})", format=f"{currency_symbol}%.2f"), "Normalized Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"), "Volume Ratio": st.column_config.NumberColumn("Volume ratio", format="%.2f×")})


def stock_chart(results: pd.DataFrame, key: str) -> None:
    symbol = st.selectbox("Inspect price history", results["Stock"].sort_values(), key=f"symbol_{key}")
    history = price_history(symbol)
    if history.empty:
        st.info("No cached price history is available for this stock yet. Run `python3 main.py` to refresh it.")
    else:
        st.line_chart(history, height=260)


def home_view(results: pd.DataFrame, moves: pd.DataFrame, currency_symbol: str) -> None:
    st.markdown("## Market pulse")
    movers_tape(moves)
    st.markdown("### Choose your approach")
    left, right = st.columns(2)
    with left:
        st.markdown("#### ⚡ Day trade")
        st.caption("Top five liquid momentum setups with entry, target, take-profit and stop-loss levels.")
        st.button("Open day-trade scanner →", use_container_width=True, on_click=set_view, args=("day",))
    with right:
        st.markdown("#### 🌱 Long investment")
        st.caption("Trend-led accumulation candidates with a practical entry zone, target and risk level.")
        st.button("Open long-investment scanner →", use_container_width=True, on_click=set_view, args=("long",))
    summary = results["Action"].value_counts()
    a, b, c, d = st.columns(4)
    a.metric("Stocks scanned", len(results))
    b.metric("Buy candidates", int(summary.get("Buy", 0)))
    c.metric("Watch list", int(summary.get("Watch", 0)))
    d.metric("Sell / exit", int(summary.get("Sell / Exit", 0)))
    stock_explorer(results, "home", currency_symbol)
    stock_chart(results, "home")


def scanner_view(results: pd.DataFrame, kind: str, currency_symbol: str) -> None:
    st.button("← Back to home", on_click=set_view, args=("home",))
    st.markdown("## Day-trade scanner" if kind == "day" else "## Long-investment scanner")
    if kind == "day":
        scored = results.dropna(subset=["Close", "EMA", "MACD", "Signal", "Normalized Score"]).copy()
        scored = pd.concat([scored, scored.apply(day_trade_plan, axis=1)], axis=1)
        scored["Setup score"] = scored["Normalized Score"] + (scored["Volume Ratio"].fillna(0).clip(upper=3) * 5)
        top = scored.sort_values("Setup score", ascending=False).head(5)
        st.caption("Five highest-ranked momentum setups. Levels are model-derived reference points, not live execution prices.")
        columns = ["Stock", "Side", "Close", "Entry", "Target", "Take profit", "Stop loss", "Risk / reward", "RSI", "Volume Ratio"]
    else:
        scored = results.dropna(subset=["Close", "SMA", "MACD", "Signal", "Normalized Score"]).copy()
        scored = pd.concat([scored, scored.apply(long_term_plan, axis=1)], axis=1)
        scored["Setup score"] = scored["Normalized Score"] + (scored["Close"] > scored["SMA"]).astype(int) * 10
        top = scored.sort_values("Setup score", ascending=False).head(5)
        st.caption("Five highest-ranked trend setups. Spread entries over time and define your risk before buying.")
        columns = ["Stock", "Investment action", "Close", "Entry zone", "Target", "Stop loss", "Horizon", "RSI", "Normalized Score"]
    price_columns = ["Close", "Entry", "Entry zone", "Target", "Take profit", "Stop loss"]
    st.dataframe(top[columns], use_container_width=True, hide_index=True, column_config={col: st.column_config.NumberColumn(f"{col} ({currency_symbol})", format=f"{currency_symbol}%.2f") for col in price_columns if col in columns})
    stock_chart(results, kind)
    stock_explorer(results, kind, currency_symbol)


def research_section(analysis_file: Path) -> None:
    if not analysis_file.exists():
        st.divider()
        st.info(
            "No strategy research results yet. Run `python3 main.py` to "
            "generate the complete Indian market research run."
        )
        return
    st.divider()
    st.header("Strategy research results")
    st.caption("Out-of-sample results from rolling walk-forward testing. Backtested / historical - not a guarantee of future returns.")
    analysis = pd.read_csv(analysis_file)
    summary = analysis.loc[analysis["Dataset"] == "strategy_summary"].drop(columns="Dataset")
    if summary.empty:
        st.info("No strategy research results were included in this run.")
        return
    st.dataframe(summary.sort_values("Return %", ascending=False), use_container_width=True, hide_index=True)
    chosen = st.selectbox("Strategy to inspect", summary["Strategy"].tolist(), key="strategy")
    row = summary.loc[summary["Strategy"] == chosen].iloc[0]
    metrics = st.columns(5)
    metrics[0].metric("Return", f"{row['Return %']:.2f}%")
    metrics[1].metric("CAGR", f"{row['CAGR %']:.2f}%")
    metrics[2].metric("Sharpe", f"{row['Sharpe']:.2f}")
    metrics[3].metric("Max drawdown", f"{row['Max Drawdown %']:.2f}%")
    excess_column = "Mean Excess Return vs Benchmark (Common Folds) %"
    if excess_column in row.index and pd.notna(row[excess_column]):
        metrics[4].metric(
            f"Mean excess vs {market_config.index_label}",
            f"{row[excess_column]:+.2f}%",
            help=f"Average strategy return minus {market_config.index_label} buy-and-hold return over the same out-of-sample folds shared by all strategies.",
        )
    else:
        metrics[4].metric("Mean excess vs benchmark", "N/A")
    equity = analysis.loc[
        (analysis["Dataset"] == "equity_curve")
        & (analysis["Strategy"] == chosen)
    ].drop(columns="Dataset").copy()
    if not equity.empty:
        equity["Date"] = pd.to_datetime(equity["Date"])
        st.line_chart(equity.set_index("Date")[[c for c in ["Equity", "Benchmark Equity"] if c in equity]])


st.set_page_config(page_title="QuantBot Dashboard", page_icon="📈", layout="wide")
# Auto-refresh the browser tab periodically so results published by a
# fresh `python main.py` run show up without
# the user needing to manually hit refresh. This is a lightweight
# browser-level reload (not a Python polling loop), so it costs nothing
# CPU-wise between refreshes.
st.markdown('<meta http-equiv="refresh" content="45">', unsafe_allow_html=True)
st.markdown("""<style>
.block-container { max-width: 1350px; padding-top: 1.3rem; }
.ticker-wrap { overflow: hidden; white-space: nowrap; border: 1px solid #28364e; border-radius: 12px; background: #101926; padding: .65rem 0; }
.ticker-track { display: inline-block; animation: scroll-left 35s linear infinite; }
.ticker-card { display: inline-block; padding: .25rem 1rem; margin: 0 .3rem; border-radius: 18px; font-size: .9rem; }
.ticker-card.up { background: #123d32; color: #a7f3d0; } .ticker-card.down { background: #4a1d2a; color: #fecdd3; }
@keyframes scroll-left { from { transform: translateX(0); } to { transform: translateX(-50%); } }
</style>""", unsafe_allow_html=True)
st.title("QuantBot Dashboard")

if "view" not in st.session_state:
    st.session_state.view = "home"
header_left, = st.columns([3])
market_config = INDIA
files = market_files()
ANALYSIS_FILE = files["analysis"]
RESULTS_FILE = ANALYSIS_FILE

with header_left:
    st.caption(
        f"{market_config.flag} {market_config.name} scanner ({market_config.exchange_label}) "
        "• Local data • Refresh with `python3 main.py`"
    )

if not RESULTS_FILE.exists():
    st.error(
        f"No scan results found for {market_config.name} yet. Run `python3 main.py` "
        "to generate the scan and complete research, then refresh this page."
    )
    st.stop()

results = load_results(str(RESULTS_FILE), RESULTS_FILE.stat().st_mtime)
decisions = results.apply(decide, axis=1, result_type="expand")
decisions.columns = ["Action", "Signal rationale"]
results = pd.concat([results, decisions], axis=1)
results["Holding plan"] = results["Action"].map(holding_plan)
moves = weekly_moves(str(CACHE_DIR), market_config.cache_key(market_config.index_symbol))

if st.session_state.view == "home":
    home_view(results, moves, market_config.currency_symbol)
elif st.session_state.view == "day":
    scanner_view(results, "day", market_config.currency_symbol)
else:
    scanner_view(results, "long", market_config.currency_symbol)
research_section(ANALYSIS_FILE)
st.divider()
st.caption("For research and education only. Price levels are calculated from delayed daily data and are not investment advice. Check live price, liquidity, news, and position sizing before acting.")
