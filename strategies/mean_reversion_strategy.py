from strategies.strategy import Strategy
from config.settings import *


class MeanReversionStrategy(Strategy):

    @property
    def max_score(self):
        return 100

    def score(self, stock, market):

        stock.reasons.clear()
        score = 0

        close = stock.data["Close"].iloc[-1]
        rsi = stock.get_indicator(f"RSI_{RSI_PERIOD}").iloc[-1]

        bb = stock.get_indicator(
            f"BOLLINGER_{BOLLINGER_PERIOD}_{BOLLINGER_STD_DEV}"
        )

        lower = bb["lower"].iloc[-1]

        vol = stock.get_indicator(f"VOLUME_{VOLUME_PERIOD}")
        ratio = vol["ratio"].iloc[-1]

        if close <= lower:
            score += 50
            stock.reasons.append("Below lower Bollinger band")

        if rsi < 30:
            score += 35
            stock.reasons.append("RSI oversold")

        if ratio > 1:
            score += 15
            stock.reasons.append("Above-average volume")

        stock.score = min(score, self.max_score)

        return self.finalize(stock)