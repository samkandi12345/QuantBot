class MACD:

    def calculate(self, stock, short_period, long_period, signal_period):

        close = stock.data["Close"]

        short_ema = close.ewm(span=short_period, adjust=False).mean()
        long_ema = close.ewm(span=long_period, adjust=False).mean()

        macd = short_ema - long_ema
        signal = macd.ewm(span=signal_period, adjust=False).mean()
        histogram = macd - signal

        stock.add_indicator(
            f"MACD_{short_period}_{long_period}_{signal_period}",
            {
                "macd": macd,
                "signal": signal,
                "histogram": histogram
            }
        )

        return {
            "macd": macd,
            "signal": signal,
            "histogram": histogram
        }