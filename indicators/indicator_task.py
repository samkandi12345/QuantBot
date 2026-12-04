class IndicatorTask:

    def __init__(self, indicator, *args):

        self.indicator = indicator
        self.args = args

    def calculate(self, stock):

        self.indicator.calculate(
            stock,
            *self.args
        )