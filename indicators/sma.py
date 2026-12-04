class SMA:

    def calculate(self, stock, period):

        sma = stock.data["Close"].rolling(window=period).mean()

        stock.add_indicator(f"SMA_{period}", sma)

        return sma