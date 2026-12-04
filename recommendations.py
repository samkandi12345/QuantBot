"""Transparent, long-only dashboard decisions derived from scan indicators."""

import math

from config.settings import BUY_THRESHOLD


def _is_number(value):
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def decide(row):
    """Return a dashboard action and plain-language rationale for one stock."""
    required = [
        row.get("Close"), row.get("SMA"), row.get("EMA"), row.get("RSI"),
        row.get("MACD"), row.get("Signal"), row.get("Normalized Score"),
    ]
    if not all(_is_number(value) for value in required):
        return "Insufficient data", "Missing price or indicator data"

    close = row["Close"]
    sma = row["SMA"]
    ema = row["EMA"]
    rsi = row["RSI"]
    macd = row["MACD"]
    signal = row["Signal"]
    normalized_score = row["Normalized Score"]
    upper_band = row.get("Upper Band")

    below_trend = close < sma and close < ema
    bearish_momentum = macd < signal
    overbought = rsi >= 75 and _is_number(upper_band) and close >= upper_band

    if (below_trend and bearish_momentum) or overbought:
        if overbought:
            return "Sell / Exit", "Overbought at or above the upper Bollinger band"
        return "Sell / Exit", "Below both moving averages with bearish MACD"

    bullish_trend = close > sma and close > ema
    bullish_momentum = macd > signal
    healthy_rsi = 45 <= rsi <= 70
    volume_ratio = row.get("Volume Ratio")
    confirmed_volume = _is_number(volume_ratio) and volume_ratio >= 1

    if (
        normalized_score >= BUY_THRESHOLD
        and bullish_trend
        and bullish_momentum
        and healthy_rsi
        and confirmed_volume
    ):
        return "Buy", "Score, trend, momentum, and volume are aligned"

    return "Watch", "Wait for a confirmed buy setup or a clear exit signal"
