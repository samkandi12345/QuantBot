class Volume:

    def calculate(self, stock, period=20):

        volume = stock.data["Volume"]

        avg_volume = volume.rolling(window=period).mean()

        volume_ratio = volume / avg_volume

        stock.add_indicator(
            f"VOLUME_{period}",
            {
                "volume": volume,
                "avg_volume": avg_volume,
                "ratio": volume_ratio
            }
        )

        return {
            "volume": volume,
            "avg_volume": avg_volume,
            "ratio": volume_ratio
        }