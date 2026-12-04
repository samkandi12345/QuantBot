class OptimizationResult:

    def __init__(
        self,
        stop_loss,
        take_profit,
        buy_threshold,
        holding_period,
        total_return,
        win_rate,
        profit_factor,
        expectancy,
        trade_count,
        max_drawdown=0,
        exit_mode="percent"
    ):

        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.buy_threshold = buy_threshold
        self.holding_period = holding_period

        self.total_return = total_return
        self.win_rate = win_rate
        self.profit_factor = profit_factor
        self.expectancy = expectancy
        self.trade_count = trade_count
        self.max_drawdown = max_drawdown
        self.exit_mode = exit_mode

        # Calmar-like ratio: return earned per unit of pain endured.
        # A combo that returns 40% with a 45% drawdown is not better than
        # one that returns 20% with a 5% drawdown, even though raw return
        # says so. +1 in the denominator avoids blowing up near-zero DD.
        self.risk_adjusted_score = total_return / (max_drawdown + 1)

        # Filled in later by the Optimizer once all combos are known, by
        # blending this score with its grid neighbors' scores. Starts
        # equal to its own score so it's always a valid sort key.
        self.stability_score = self.risk_adjusted_score
