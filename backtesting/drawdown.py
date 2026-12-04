class Drawdown:

    def calculate(self, equity_history):

        if not equity_history:
            return {
                "maximum_drawdown": 0
            }

        peak = equity_history[0]
        maximum_drawdown = 0

        for value in equity_history:

            if value > peak:
                peak = value

            drawdown = ((peak - value) / peak) * 100

            if drawdown > maximum_drawdown:
                maximum_drawdown = drawdown

        return {
            "maximum_drawdown": round(maximum_drawdown, 2)
        }

    @staticmethod
    def series(equity_history):
        """
        Full underwater (peak-to-current) drawdown % at every point in
        the equity curve, not just the single maximum - for plotting a
        drawdown chart. Purely additive; `calculate()` above is
        unchanged and still returns the same scalar summary it always
        did.
        """

        if not equity_history:
            return []

        peak = equity_history[0]
        result = []

        for value in equity_history:

            if value > peak:
                peak = value

            result.append(-((peak - value) / peak) * 100 if peak else 0.0)

        return result