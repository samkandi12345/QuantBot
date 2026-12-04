SMA_PERIOD = 5
EMA_PERIOD = 5
RSI_PERIOD = 14

MACD_SHORT_PERIOD = 12
MACD_LONG_PERIOD = 26
MACD_SIGNAL_PERIOD = 9

BOLLINGER_PERIOD = 20
BOLLINGER_STD_DEV = 2

VOLUME_PERIOD = 20

# Data Download Setting
DATA_PERIOD = "5y"
MAX_SCORE = 100

BUY_THRESHOLD = 70
POSITION_SIZE = 0.10
DEFAULT_HOLDING_PERIOD = 10

# Risk Management
STOP_LOSS = 5        # Percent
TAKE_PROFIT = 10     # Percent

MAX_OPEN_POSITIONS = 5

STT_RATE = 0.001
STAMP_DUTY_RATE = 0.00015
# User reports zero brokerage on their bank-broker plan. Statutory levies
# and depository charges remain modeled; adjust if the account tariff differs.
BROKERAGE_RATE = 0.0
DP_CHARGE_FLAT = 20.0  # Assumption; replace with the bank's actual sell-side DP tariff.
EXCHANGE_CHARGE_RATE = 0.0000297  # 0.00297% of turnover (NSE cash-equity rate used here).
SEBI_TURNOVER_RATE = 0.000001  # ₹10 per crore of turnover.
GST_RATE = 0.18

MIN_TRADES_FOR_SELECTION = 30

# Relative Strength (stock vs NIFTY 50 index)
RS_PERIOD = 20

# Market Regime Filter
# When enabled, no NEW positions are opened on a day the market is in a
# BEAR regime (as of that day, computed causally - see utils/market_regime.py).
# Existing open positions still exit normally via their own SL/TP/time rules.
REGIME_FILTER_ENABLED = True

# Parameter-selection robustness (used by Optimizer)
# A parameter combo is only trusted if it isn't a lonely spike surrounded
# by losers - we blend each combo's own score with the average score of
# its immediate neighbors in the grid before ranking.
NEIGHBOR_STABILITY_WEIGHT = 0.5

MAX_DAILY_TRADES = 3

# ==========================
# ATR SETTINGS
# ==========================

ATR_PERIOD = 14

# Stop Loss = ATR × multiplier
ATR_STOP_MULTIPLIER = 2.0

# Take Profit = ATR × multiplier
ATR_TARGET_MULTIPLIER = 3.0

# Toggle between fixed % exits and ATR exits
USE_ATR_EXITS = True

# Daily candles cannot tell us which level was reached first when both the
# stop and target fall inside the day's range.  Keep the conservative default
# explicit rather than silently relying on the order of `if` statements.
# Valid values: "stop_loss", "take_profit".
INTRADAY_EXIT_PRIORITY = "stop_loss"

# ==========================
# FUNDAMENTALS (P/E, market cap, EPS, margins, debt/equity)
# ==========================
#
# yfinance exposes these via Ticker.info, but the fields are not wired
# into scoring by default.
# Off by default: Ticker.info is a separate, slower, less reliable network
# call than the OHLCV history pull, and field availability varies a lot
# by ticker (especially outside large-caps) - so this must degrade to "no
# effect" per-stock, not crash or silently skew a scan. Turn on with
# FETCH_FUNDAMENTALS = True once you've validated coverage for your
# universe. WeightedStrategy.max_score only includes FUNDAMENTALS_WEIGHT
# when this is True, so leaving it off is 100% behavior-identical to
# before this was added.
FETCH_FUNDAMENTALS = False

# Fundamentals move much slower than price data - cache them separately
# and far longer than the 24h OHLCV cache to avoid hammering
# Ticker.info on every run.
FUNDAMENTALS_CACHE_MAX_AGE_HOURS = 24 * 7  # 1 week

# How much weight fundamentals get in WeightedStrategy, same scale as
# the existing SMA_WEIGHT/RSI_WEIGHT/etc factors (see strategies/weights.py).
FUNDAMENTALS_WEIGHT = 10

# Thresholds used to turn raw fundamentals into score points. These are
# starting points, not validated targets; tune them for the Indian
# universe before relying on the score.
PE_RATIO_GOOD_MAX = 25       # P/E at or below this scores full points
PE_RATIO_ACCEPTABLE_MAX = 40  # P/E at or below this scores partial points
PROFIT_MARGIN_GOOD_MIN = 0.15  # 15%+ net margin scores full points
PROFIT_MARGIN_ACCEPTABLE_MIN = 0.05  # 5%+ scores partial points

# ==========================
# EXECUTION / PERFORMANCE SETTINGS
# ==========================

# Cache downloaded OHLCV data to disk so repeated runs (dashboard
# refreshes, repeated backtests during the same research session) don't
# re-hit Yahoo Finance for every symbol, and so results are reproducible
# within the cache window (same underlying data on every re-run, not a
# moving target that changes mid-research-session).
DATA_CACHE_ENABLED = True
DATA_CACHE_DIR = "data_cache"
DATA_CACHE_MAX_AGE_HOURS = 24

# Fee/slippage stress cases in the consolidated research export. Slippage is
# applied per side; these are scenarios, not claims about a specific broker.
COST_SENSITIVITY_MULTIPLIERS = (0.0, 0.5, 1.0, 1.5, 2.0)
SLIPPAGE_SENSITIVITY_BPS_PER_SIDE = (0, 5, 10, 20)

# Parameter combinations are evaluated in parallel, while strategies and
# walk-forward folds remain sequential. This is a hard cap for this app.
MAX_WORKER_PROCESSES = 4
