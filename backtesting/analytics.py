class Analytics:

    def calculate(self, trades):

        if not trades:
            return {}

        total_profit = 0
        total_loss = 0

        winning_trades = []
        losing_trades = []

        for trade in trades:
            result = getattr(trade, "net_return_percent", trade.return_percent)

            if result > 0:
                winning_trades.append(trade)
                total_profit += result

            else:
                losing_trades.append(trade)
                total_loss += abs(result)

        average_win = 0
        average_loss = 0

        if winning_trades:
            average_win = total_profit / len(winning_trades)

        if losing_trades:
            average_loss = total_loss / len(losing_trades)

        profit_factor = (
            total_profit / total_loss
            if total_loss
            else (float("inf") if total_profit else 0.0)
        )

        total_trades = len(trades)

        win_rate = len(winning_trades) / total_trades
        loss_rate = len(losing_trades) / total_trades

        expectancy = (
            (win_rate * average_win)
            -
            (loss_rate * average_loss)
        )

        return {
            "average_win": round(average_win, 2),
            "average_loss": round(average_loss, 2),
            "profit_factor": round(profit_factor, 2),
            "expectancy": round(expectancy, 2)
        }
