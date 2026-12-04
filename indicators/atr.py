class ATR:

    def calculate(self, stock, period=14):

        data = stock.data

        high = data["High"]
        low = data["Low"]
        close = data["Close"]

        prev_close = close.shift(1)

        tr = (
            (high - low)
            .combine((high - prev_close).abs(), max)
            .combine((low - prev_close).abs(), max)
        )

        atr = tr.rolling(window=period).mean()

        stock.add_indicator(f"ATR_{period}", atr)

        return atr