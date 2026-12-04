from config.settings import MAX_OPEN_POSITIONS


class TradeManager:
    """
    Tracks which positions are currently open, across ALL stocks,
    using real calendar dates. This is what lets MAX_OPEN_POSITIONS
    and single-symbol locking work correctly when trades from
    different stocks are being evaluated in true chronological order.
    """

    def __init__(self):

        # symbol -> exit_date (the date this position frees up)
        self.active_positions = {}

    def release_closed_positions(self, current_date):
        """
        Frees up any position whose trade has already closed
        by the given date.
        """

        closed = [
            symbol
            for symbol, exit_date in self.active_positions.items()
            if exit_date <= current_date
        ]

        for symbol in closed:
            del self.active_positions[symbol]

    def can_trade(self, symbol):

        # Already holding this stock?
        if symbol in self.active_positions:
            return False

        # Portfolio full? (checked across ALL stocks, not just one)
        if len(self.active_positions) >= MAX_OPEN_POSITIONS:
            return False

        return True

    def register_trade(self, symbol, exit_date):
        self.active_positions[symbol] = exit_date