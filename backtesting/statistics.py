class Statistics:

    def calculate(self, trades):

        if not trades:

            return {
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate": 0,
                "average_return": 0,
                "best_trade": 0,
                "worst_trade": 0,
                "sum_of_trade_returns": 0
            }

        total_trades = len(trades)

        winning_trades = 0
        losing_trades = 0

        sum_of_trade_returns = 0

        first_return = getattr(
            trades[0], "net_return_percent", trades[0].return_percent
        )
        best_trade = first_return
        worst_trade = first_return

        for trade in trades:
            result = getattr(trade, "net_return_percent", trade.return_percent)
            sum_of_trade_returns += result

            if result > 0:
                winning_trades += 1
            else:
                losing_trades += 1

            if result > best_trade:
                best_trade = result

            if result < worst_trade:
                worst_trade = result

        average_return = sum_of_trade_returns / total_trades

        win_rate = (winning_trades / total_trades) * 100

        return {

            "total_trades": total_trades,

            "winning_trades": winning_trades,

            "losing_trades": losing_trades,

            "win_rate": round(win_rate, 2),

            "average_return": round(average_return, 2),

            "best_trade": round(best_trade, 2),

            "worst_trade": round(worst_trade, 2),

            "sum_of_trade_returns": round(sum_of_trade_returns, 2)

        }
