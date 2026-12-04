from backtesting.drawdown import Drawdown
from backtesting.risk_metrics import RiskMetrics


class Report:

    def __init__(
        self,
        metadata,
        trades,
        statistics,
        analytics,
        portfolio
    ):

        self.metadata = metadata
        self.trades = trades
        self.statistics = statistics
        self.analytics = analytics
        self.portfolio = portfolio

        # Every report now carries its own drawdown figure - previously
        # this was computed by a separate, unwired PerformanceReport class
        # that nothing actually called.
        self.drawdown = Drawdown().calculate(portfolio.history)

    @property
    def max_drawdown(self):
        return self.drawdown["maximum_drawdown"]

    @property
    def _date_span(self):
        if not self.trades:
            return None, None
        return (
            min(t.buy_date for t in self.trades),
            max(t.sell_date for t in self.trades),
        )

    @property
    def _evaluation_span(self):
        start = self.metadata.get("evaluation_start")
        end = self.metadata.get("evaluation_end")
        if start is not None and end is not None:
            return start, end
        return self._date_span

    @property
    def cagr(self):
        start, end = self._evaluation_span
        return RiskMetrics.cagr(self.portfolio.total_return(), start, end)

    @property
    def sharpe_ratio(self):
        start, end = self._evaluation_span
        return RiskMetrics.sharpe_ratio(self.trades, start, end)
