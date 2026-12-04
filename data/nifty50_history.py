"""Point-in-time NIFTY 50 membership for strategy research.

Membership changes are effective on the dates published by NSE Indices.
The seed roster is the pre-September-2024 roster, reconstructed by reversing
the documented March 2024, September 2024, March 2025 and September 2025
reconstitutions from the project's prior roster. This history is deliberately
bounded: research signals before 2023-09-01 are excluded rather than silently
treated as today's constituents.
"""

from datetime import date, timedelta

HISTORY_START = date(2023, 9, 1)

# NSE Indices effective dates (close of preceding session):
# 2023-09-07: JIOFIN was temporarily removed after consecutive price-band
# sessions; it re-entered in the March 2025 semi-annual review.
# 2024-03-28: UPL -> SHRIRAMFIN
# 2024-09-30: DIVISLAB, LTIM -> BEL, TRENT
# 2025-03-28: BPCL, BRITANNIA -> JIOFIN, ZOMATO
# 2025-09-30: HEROMOTOCO, INDUSINDBK -> INDIGO, MAXHEALTH
# 2026-09-30: WIPRO -> BSE (effective at the September 29, 2026 close).
CHANGES = (
    (date(2023, 9, 7), ("JIOFIN",), ()),
    (date(2024, 3, 28), ("UPL",), ("SHRIRAMFIN",)),
    (date(2024, 9, 30), ("DIVISLAB", "LTIM"), ("BEL", "TRENT")),
    (date(2025, 3, 28), ("BPCL", "BRITANNIA"), ("JIOFIN", "ZOMATO")),
    (date(2025, 9, 30), ("HEROMOTOCO", "INDUSINDBK"), ("INDIGO", "MAXHEALTH")),
    (date(2026, 9, 30), ("WIPRO",), ("BSE",)),
)

# Identity aliases for membership checks and the currently supported Yahoo
# Finance price symbols. Yahoo changed these symbols; historical membership
# keeps the original NSE identity while data is loaded under the live symbol.
SYMBOL_ALIASES = {
    "ETERNAL": "ZOMATO",
    "ZOMATO": "ZOMATO",
    "TMPV": "TATAMOTORS",
    "TATAMOTORS": "TATAMOTORS",
    "LTM": "LTIM",
    "LTIM": "LTIM",
}
PRICE_DATA_SYMBOLS = {
    "ZOMATO": "ETERNAL",
    "TATAMOTORS": "TMPV",
    "LTIM": "LTM",
}

# Yahoo adjusts the pre-demerger TMPV history to the post-demerger PV share,
# but an old Tata Motors holder also received the CV share. Do not score any
# trade/label whose holding window crosses this corporate-action adjustment.
CORPORATE_ACTION_WINDOWS = {
    "TATAMOTORS": (date(2025, 10, 13), date(2025, 10, 15)),
}


def canonical_symbol(symbol: str) -> str:
    return SYMBOL_ALIASES.get(symbol, symbol)


def price_data_symbol(symbol: str) -> str:
    """Map legacy constituent identity to a currently served price ticker."""
    return PRICE_DATA_SYMBOLS.get(canonical_symbol(symbol), symbol)


def membership_as_of(symbol: str, when) -> bool:
    """Return membership only inside the supported, documented history."""
    if hasattr(when, "date"):
        when = when.date()
    if not isinstance(when, date) or when < HISTORY_START:
        return False

    from data.nifty50 import NIFTY50

    members = {canonical_symbol(item) for item in NIFTY50}
    # NIFTY50 is the current scan roster. Walk changes backwards to reconstruct
    # the seed roster; then replay only events known by the requested date.
    for effective, removed, added in reversed(CHANGES):
        members.difference_update(added)
        members.update(removed)
    for effective, removed, added in CHANGES:
        if effective <= when:
            members.difference_update(removed)
            members.update(added)

    canonical = canonical_symbol(symbol)
    return canonical in members


def valid_price_window(symbol: str, start, end) -> bool:
    """Reject trade/label windows that cross a major price-series break."""
    if hasattr(start, "date"):
        start = start.date()
    if hasattr(end, "date"):
        end = end.date()
    if start is None or end is None or end < start:
        return False

    window = CORPORATE_ACTION_WINDOWS.get(canonical_symbol(symbol))
    if window is None:
        return True
    action_start, action_end = window
    return end < action_start or start > action_end


def membership_overlaps(symbol: str, dates) -> bool:
    """Whether a constituent was eligible on any benchmark trading date."""
    return any(membership_as_of(symbol, trading_date) for trading_date in dates)


def validate_research_coverage(market, symbols, history_start=HISTORY_START):
    """Return explicit gaps for any constituent with in-window membership."""
    index_data = market.index_data
    if index_data is None or index_data.empty or "Close" not in index_data:
        return ["benchmark index history is unavailable"]

    calendar = [d for d in index_data.index if d.date() >= history_start]
    if not calendar:
        return ["benchmark history does not overlap supported membership dates"]

    gaps = []
    for symbol in sorted(set(symbols)):
        active_dates = [d for d in calendar if membership_as_of(symbol, d)]
        if not active_dates:
            continue
        stock = market.stocks.get(symbol)
        if stock is None:
            stock = next(
                (item for item in market.stocks.values()
                 if price_data_symbol(item.symbol) == price_data_symbol(symbol)),
                None,
            )
        if stock is None or stock.data is None or stock.data.empty:
            gaps.append(f"{symbol}: no price history during NIFTY 50 membership")
            continue
        data_start = stock.data.index.min()
        data_end = stock.data.index.max()
        active_start = active_dates[0]
        active_end = active_dates[-1]
        if data_start.date() > active_start.date() + timedelta(days=5):
            gaps.append(f"{symbol}: history begins after membership ({data_start.date()})")
        if data_end < active_end - timedelta(days=5):
            gaps.append(f"{symbol}: history ends before research window ({data_end.date()})")
    return gaps


def research_universe(current_symbols):
    """Union of current constituents and all documented entrants/exits."""
    symbols = set(current_symbols)
    for _effective, removed, added in CHANGES:
        symbols.update(removed)
        symbols.update(added)
    # Resolve all old and current names to one live price series per company.
    return sorted({price_data_symbol(symbol) for symbol in symbols})
