class EMA:

    def calculate(self, stock, period):

        ema = stock.data["Close"].ewm(span=period, adjust=False).mean()

        stock.add_indicator(f"EMA_{period}", ema)

        return ema