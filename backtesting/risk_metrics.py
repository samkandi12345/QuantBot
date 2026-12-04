import math


class RiskMetrics:
    """
    CAGR and Sharpe ratio for a closed-trade backtest.

    The portfolio here is only marked-to-market when a trade settles
    (no daily valuation of open positions), so there is no daily equity
    curve to compute a conventional daily-return Sharpe ratio from.
    Sharpe is therefore computed on the distribution of individual trade
    returns and annualized by the OBSERVED trade frequency over the
    backtest window, not by assuming 252 trading days. This is a
    trade-level Sharpe, not a daily-return Sharpe - useful for comparing
    parameter combinations and strategies against each other
    consistently, but not directly comparable to a daily-return Sharpe
    from a different kind of system.
    """

    @staticmethod
    def cagr(total_return_percent, start_date, end_date):
        """
        Annualized return, given the total (start-to-end) return in
        percent and the calendar span it was earned over.
        """

        if start_date is None or end_date is None:
            return 0.0

        days = (end_date - start_date).days

        if days <= 0:
            return 0.0

        growth = 1 + (total_return_percent / 100)

        if growth <= 0:
            # Total wipeout / negative equity: CAGR is not meaningfully
            # defined (would require a complex/undefined root). Report
            # -100% rather than raising.
            return -100.0

        years = days / 365.25

        return (growth ** (1 / years) - 1) * 100

    @staticmethod
    def sharpe_ratio(trades, start_date, end_date, risk_free_rate=0.0):
        """
        Trade-level Sharpe: mean excess trade return / stdev of trade
        returns, annualized by the observed number of trades per year
        over [start_date, end_date]. Returns 0 if there are fewer than
        2 trades (stdev undefined) or no time span to annualize over.
        """

        if not trades or len(trades) < 2:
            return 0.0

        if start_date is None or end_date is None:
            return 0.0

        days = (end_date - start_date).days

        if days <= 0:
            return 0.0

        returns = [getattr(t, "net_return_percent", t.return_percent) for t in trades]

        mean_return = sum(returns) / len(returns)

        variance = sum((r - mean_return) ** 2 for r in returns) / (len(returns) - 1)
        stdev = math.sqrt(variance)

        if stdev == 0:
            return 0.0

        trades_per_year = len(trades) / (days / 365.25)

        # Annualized excess return / annualized stdev, assuming trade
        # returns are roughly independent (no strong serial correlation
        # from persistently overlapping positions in the same name).
        annualized_return = mean_return * trades_per_year
        annualized_stdev = stdev * math.sqrt(trades_per_year)

        return (annualized_return - risk_free_rate) / annualized_stdev
