from strategies.strategy import Strategy
from config.settings import *


class TrendStrategy(Strategy):

    @property
    def max_score(self):
        return 100

    def score(self, stock, market):

        stock.reasons.clear()
        score = 0

        close = stock.data["Close"].iloc[-1]

        sma = stock.get_indicator(
            f"SMA_{SMA_PERIOD}"
        ).iloc[-1]

        ema = stock.get_indicator(
            f"EMA_{EMA_PERIOD}"
        ).iloc[-1]

        rsi = stock.get_indicator(
            f"RSI_{RSI_PERIOD}"
        ).iloc[-1]

        macd_data = stock.get_indicator(
            f"MACD_{MACD_SHORT_PERIOD}_{MACD_LONG_PERIOD}_{MACD_SIGNAL_PERIOD}"
        )

        macd = macd_data["macd"].iloc[-1]
        signal = macd_data["signal"].iloc[-1]

        # Trend confirmation
        if close > sma:
            score += 25
            stock.reasons.append("Above SMA")

        if close > ema:
            score += 25
            stock.reasons.append("Above EMA")

        if macd > signal:
            score += 30
            stock.reasons.append("Bullish MACD")

        if 50 <= rsi <= 70:
            score += 20
            stock.reasons.append("Healthy RSI")

        stock.score = score

        return self.finalize(stock)