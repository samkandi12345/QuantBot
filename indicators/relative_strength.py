import pandas as pd


def calculate_relative_strength(stock_data, index_data, period=20):
    """
    Relative Strength (RS) versus the market index.

    RS > 1.0  -> Stock outperforming the index
    RS < 1.0  -> Stock underperforming the index
    """

    stock_return = (
        stock_data["Close"] /
        stock_data["Close"].shift(period)
    ) - 1

    index_return = (
        index_data["Close"] /
        index_data["Close"].shift(period)
    ) - 1

    rs = (1 + stock_return) / (1 + index_return)

    return pd.DataFrame({
        "relative_strength": rs
    })