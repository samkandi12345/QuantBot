class PerformanceReport:

    def display(
        self,
        stats,
        analysis,
        drawdown,
        portfolio,
        stocks_tested,
        holding_period,
        position_size,
        buy_threshold
    ):

        print("\n" + "=" * 50)
        print("BACKTEST RESULTS")
        print("=" * 50)

        print(f"Stocks Tested      : {stocks_tested}")
        print(f"Holding Period     : {holding_period} Days")
        print(f"Position Size      : {position_size * 100:.0f}%")
        print(f"Buy Threshold      : {buy_threshold}")

        print()

        print(f"Total Trades       : {stats['total_trades']}")
        print(f"Winning Trades     : {stats['winning_trades']}")
        print(f"Losing Trades      : {stats['losing_trades']}")

        print(f"Win Rate           : {stats['win_rate']}%")
        print(f"Average Return     : {stats['average_return']}%")

        print(f"Best Trade         : {stats['best_trade']}%")
        print(f"Worst Trade        : {stats['worst_trade']}%")

        print(f"Total Return       : {stats['total_return']}%")

        print()

        print("Performance Analytics")
        print("-" * 25)

        print(f"Average Win        : {analysis['average_win']}%")
        print(f"Average Loss       : {analysis['average_loss']}%")
        print(f"Profit Factor      : {analysis['profit_factor']}")
        print(f"Expectancy         : {analysis['expectancy']}%")

        print(f"Maximum Drawdown   : {drawdown['maximum_drawdown']}%")

        print()

        print(f"Starting Capital   : ₹{portfolio.starting_capital:,.2f}")
        print(f"Ending Capital     : ₹{portfolio.current_capital:,.2f}")
        print(f"Net Profit         : ₹{portfolio.profit():,.2f}")
        print(f"Portfolio Return   : {portfolio.total_return():.2f}%")

        print("=" * 50)