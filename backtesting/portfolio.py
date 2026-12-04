import config.settings as settings


class Portfolio:

    def __init__(self, starting_capital=100000):

        self.starting_capital = starting_capital
        self.current_capital = starting_capital

        self.history = [starting_capital]
        # Parallel to `history`: the date each equity point was reached.
        # The first entry (starting capital) has no date yet - it's
        # implicitly "before the first trade". Purely additive; nothing
        # existing reads or depends on this list.
        self.history_dates = [None]

        self.gross_capital = starting_capital
        self.total_costs = 0
        self.cash = starting_capital
        self.open_positions = []

    def open_position(self, trade):
        """Reserve capital at entry without crediting its future outcome."""
        invested_amount = self.cash * settings.POSITION_SIZE

        if invested_amount <= 0:
            return False

        self.cash -= invested_amount
        self.open_positions.append({
            "trade": trade,
            "invested_amount": invested_amount,
        })
        trade.invested_amount = invested_amount
        self._refresh_current_capital()
        return True

    def settle_positions_before(self, date):
        """Settle positions closed before a new trading day's open."""
        self._settle(lambda trade: trade.sell_date < date)

    def settle_all_positions(self):
        self._settle(lambda trade: True)

    def _settle(self, should_settle):
        remaining = []
        settled = []

        for position in self.open_positions:
            trade = position["trade"]

            if not should_settle(trade):
                remaining.append(position)
                continue

            settled.append(position)

        self.open_positions = remaining

        for position in sorted(settled, key=lambda p: p["trade"].sell_date):
            trade = position["trade"]
            invested_amount = position["invested_amount"]
            gross_profit = invested_amount * (trade.return_percent / 100)
            exit_amount = invested_amount + gross_profit
            costs = self.calculate_costs(invested_amount, exit_amount)
            trade.cost_amount = costs
            trade.net_return_percent = (gross_profit - costs) / invested_amount * 100

            self.cash += exit_amount - costs
            self.gross_capital += gross_profit
            self.total_costs += costs
            self._refresh_current_capital()
            self.history.append(self.current_capital)
            self.history_dates.append(trade.sell_date)

        self._refresh_current_capital()

    def _refresh_current_capital(self):
        # Open positions are carried at cost until their exit is known to the
        # simulated clock. This prevents future P&L funding earlier entries.
        invested = sum(p["invested_amount"] for p in self.open_positions)
        self.current_capital = self.cash + invested

    def mark_to_market_history(self, trades):
        """Replace settlement-only history with daily liquidation-value equity."""
        dates = sorted({
            date for trade in trades for date in getattr(trade, "mark_prices", {})
        } | {trade.buy_date for trade in trades} | {trade.sell_date for trade in trades})
        if not dates:
            return

        history = [self.starting_capital]
        history_dates = [None]
        for date in dates:
            equity = self.starting_capital
            for trade in trades:
                invested = getattr(trade, "invested_amount", 0.0)
                if trade.buy_date > date:
                    continue
                equity -= invested
                if trade.sell_date <= date:
                    gross_exit = invested * (1 + trade.return_percent / 100)
                    costs = getattr(trade, "cost_amount", None)
                    if costs is None:
                        costs = self.calculate_costs(invested, gross_exit)
                    equity += gross_exit - costs
                else:
                    marks = getattr(trade, "mark_prices", {})
                    mark_dates = [mark_date for mark_date in marks if mark_date <= date]
                    if mark_dates:
                        close = marks[max(mark_dates)]
                        gross_value = invested * close / trade.buy_price
                        equity += gross_value - self.calculate_costs(invested, gross_value)
                    else:
                        equity += invested
            history.append(equity)
            history_dates.append(date)

        self.history = history
        self.history_dates = history_dates

    def apply_trade(self, trade):

        # Retained for callers outside Backtester. New backtests use the
        # reserve/settle lifecycle above so overlapping trades cannot use
        # unrealized future proceeds.
        invested_amount = self.current_capital * settings.POSITION_SIZE

        gross_profit = invested_amount * (trade.return_percent / 100)
        exit_amount = invested_amount + gross_profit

        costs = self.calculate_costs(invested_amount, exit_amount)

        net_profit = gross_profit - costs
        trade.cost_amount = costs
        trade.net_return_percent = net_profit / invested_amount * 100

        self.current_capital += net_profit
        self.gross_capital += gross_profit
        self.total_costs += costs

        self.history.append(self.current_capital)
        self.history_dates.append(trade.sell_date)

    def calculate_costs(self, buy_value, sell_value):

        stt = (buy_value * settings.STT_RATE) + (sell_value * settings.STT_RATE)
        stamp_duty = buy_value * settings.STAMP_DUTY_RATE
        brokerage = (buy_value * settings.BROKERAGE_RATE) + (sell_value * settings.BROKERAGE_RATE)
        exchange_charges = (buy_value + sell_value) * settings.EXCHANGE_CHARGE_RATE
        sebi_fee = (buy_value + sell_value) * settings.SEBI_TURNOVER_RATE
        gst = (brokerage + exchange_charges + sebi_fee) * settings.GST_RATE
        dp_charge = settings.DP_CHARGE_FLAT

        return stt + stamp_duty + brokerage + exchange_charges + sebi_fee + gst + dp_charge

    def profit(self):

        return self.current_capital - self.starting_capital

    def total_return(self):

        return (
            (self.current_capital - self.starting_capital)
            / self.starting_capital
        ) * 100

    def gross_total_return(self):

        return (
            (self.gross_capital - self.starting_capital)
            / self.starting_capital
        ) * 100
