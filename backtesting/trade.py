class Trade:

    def __init__(
        self,
        symbol,
        buy_date,
        sell_date,
        buy_price,
        sell_price,
        return_percent,
        exit_reason="TIME_EXIT",
        holding_days=0,
        mark_prices=None,
    ):

        self.symbol = symbol

        self.buy_date = buy_date
        self.sell_date = sell_date

        self.buy_price = buy_price
        self.sell_price = sell_price

        self.return_percent = return_percent

        self.exit_reason = exit_reason
        self.holding_days = holding_days
        # Daily closes from entry through exit, used to value open positions
        # in the account equity curve instead of carrying them at cost.
        self.mark_prices = mark_prices or {}
