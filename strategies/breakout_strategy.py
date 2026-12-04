from strategies.strategy import Strategy
from config.settings import *


class BreakoutStrategy(Strategy):

    @property
    def max_score(self):
        return 100

    def score(self, stock, market):

        stock.reasons.clear()
        score = 0

        close = stock.data["Close"]

        # 20-day breakout
        if len(close) >= 20 and close.iloc[-1] >= close.iloc[-20:].max():
            score += 50
            stock.reasons.append("20-day closing high")

        # Volume confirmation
        vol = stock.get_indicator(f"VOLUME_{VOLUME_PERIOD}")

        if vol["ratio"].iloc[-1] >= 1.5:
            score += 30
            stock.reasons.append("Strong volume")

        # MACD confirmation
        macd_data = stock.get_indicator(
            f"MACD_{MACD_SHORT_PERIOD}_{MACD_LONG_PERIOD}_{MACD_SIGNAL_PERIOD}"
        )

        if macd_data["macd"].iloc[-1] > macd_data["signal"].iloc[-1]:
            score += 20
            stock.reasons.append("Bullish MACD")

        stock.score = score

        return self.finalize(stock)