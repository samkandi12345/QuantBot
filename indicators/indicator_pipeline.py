from indicators.sma import SMA
from indicators.ema import EMA
from indicators.rsi import RSI
from indicators.macd import MACD
from indicators.bollinger import BollingerBands
from indicators.volume import Volume
from indicators.atr import ATR
from indicators.relative_strength import calculate_relative_strength

from config.settings import *


class IndicatorPipeline:

    def __init__(self):

        self.sma = SMA()
        self.ema = EMA()
        self.rsi = RSI()
        self.macd = MACD()
        self.bollinger = BollingerBands()
        self.volume = Volume()
        self.atr = ATR()

    def calculate(self, stock, index_data=None):

        self.sma.calculate(
            stock,
            SMA_PERIOD
        )

        self.ema.calculate(
            stock,
            EMA_PERIOD
        )

        self.rsi.calculate(
            stock,
            RSI_PERIOD
        )

        self.macd.calculate(
            stock,
            MACD_SHORT_PERIOD,
            MACD_LONG_PERIOD,
            MACD_SIGNAL_PERIOD
        )

        self.bollinger.calculate(
            stock,
            BOLLINGER_PERIOD,
            BOLLINGER_STD_DEV
        )

        self.volume.calculate(
            stock,
            VOLUME_PERIOD
        )

        self.atr.calculate(
            stock,
            ATR_PERIOD
        )

        if index_data is not None and len(index_data) > 0:
            self._calculate_relative_strength(stock, index_data)

        return stock

    def _calculate_relative_strength(self, stock, index_data):

        aligned_index = index_data.reindex(
            stock.data.index,
            method="ffill"
        )

        rs = calculate_relative_strength(
            stock.data,
            aligned_index,
            period=RS_PERIOD
        )

        stock.add_indicator(
            "RELATIVE_STRENGTH",
            rs
        )