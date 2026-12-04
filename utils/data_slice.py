import pandas as pd


class DataSlice:

    @staticmethod
    def until(data: pd.DataFrame, index: int):

        return data.iloc[:index + 1].copy()