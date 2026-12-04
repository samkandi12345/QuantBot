class RSI:

    def calculate(self, stock, period=14):

        delta = stock.data["Close"].diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()

        rs = avg_gain / avg_loss

        rsi = 100 - (100 / (1 + rs))

        rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50)

        stock.add_indicator(f"RSI_{period}", rsi)

        return rsi