import csv
from config.settings import *
from config.markets import INDIA

class CSVExporter:

    def export(self, stocks, filename="kanditrades_results.csv", market_config=INDIA):

        with open(filename, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "Rank",
                "Stock",
                "Close",
                "SMA",
                "EMA",
                "RSI",
                "MACD",
                "Signal",
                "Histogram",
                "Upper Band",
                "Middle Band",
                "Lower Band",
                "Volume Ratio",
                "Score",
                "Normalized Score",
                "Grade",
                "Market",
                "Currency"
            ])

            rank = 1

            for stock in stocks:

                macd = stock.get_indicator(
                    f"MACD_{MACD_SHORT_PERIOD}_{MACD_LONG_PERIOD}_{MACD_SIGNAL_PERIOD}"
                )
                bollinger = stock.get_indicator(
                    f"BOLLINGER_{BOLLINGER_PERIOD}_{BOLLINGER_STD_DEV}"
                )
                volume = stock.get_indicator(
                    f"VOLUME_{VOLUME_PERIOD}"
                )

                writer.writerow([
                    rank,
                    stock.symbol,
                    round(stock.data["Close"].iloc[-1], 2),
                    round(stock.get_indicator(f"SMA_{SMA_PERIOD}").iloc[-1], 2),
                    round(stock.get_indicator(f"EMA_{EMA_PERIOD}").iloc[-1], 2),
                    round(stock.get_indicator(f"RSI_{RSI_PERIOD}").iloc[-1], 2),
                    round(macd["macd"].iloc[-1], 2),
                    round(macd["signal"].iloc[-1], 2),
                    round(macd["histogram"].iloc[-1], 2),
                    round(bollinger["upper"].iloc[-1], 2),
                    round(bollinger["middle"].iloc[-1], 2),
                    round(bollinger["lower"].iloc[-1], 2),
                    round(volume["ratio"].iloc[-1], 2),
                    stock.score,
                    stock.normalized_score,
                    stock.grade,
                    market_config.code,
                    market_config.currency_symbol
                ])

                rank += 1

        print(f"\nResults exported to {filename}")