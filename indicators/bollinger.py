class BollingerBands:

    def calculate(self, stock, period, std_dev):

        close = stock.data["Close"]

        sma = close.rolling(window=period).mean()
        std = close.rolling(window=period).std()

        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)

        stock.add_indicator(
            f"BOLLINGER_{period}_{std_dev}",
            {
                "upper": upper_band,
                "middle": sma,
                "lower": lower_band
            }
        )

        return {
            "upper": upper_band,
            "middle": sma,
            "lower": lower_band
        }