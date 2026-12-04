class ReportPrinter:

    def print(self, report, market=None):

        metadata = report.metadata
        stats = report.statistics
        analytics = report.analytics
        portfolio = report.portfolio

        currency_symbol = "₹"
        index_label = "NIFTY"
        if market is not None and getattr(market, "market_config", None) is not None:
            currency_symbol = market.market_config.currency_symbol
            index_label = market.market_config.index_label

        print("\n" + "=" * 50)
        print("BACKTEST RESULTS")
        print("=" * 50)

        print(f"Stocks Tested      : {metadata['stocks_tested']}")
        print(f"Holding Period     : {metadata['holding_period']} Days")
        print(f"Position Size      : {metadata['position_size']:.0f}%")
        print(f"Buy Threshold      : {metadata['buy_threshold']}")

        if "folds" in metadata:
            print(f"Rolling Folds      : {metadata['folds']} (out-of-sample, combined)")

        print()

        print(f"Total Trades       : {stats['total_trades']}")
        print(f"Winning Trades     : {stats['winning_trades']}")
        print(f"Losing Trades      : {stats['losing_trades']}")

        print(f"Win Rate           : {stats['win_rate']}%")
        print(f"Average Net Return : {stats['average_return']}%")

        print(f"Best Trade         : {stats['best_trade']}%")
        print(f"Worst Trade        : {stats['worst_trade']}%")

        print(f"Sum of Trade Returns (diagnostic only) : {stats['sum_of_trade_returns']}%")

        print()
        print("Performance Analytics")
        print("-" * 25)

        print(f"Average Win        : {analytics.get('average_win', 0)}%")
        print(f"Average Loss       : {analytics.get('average_loss', 0)}%")
        print(f"Profit Factor      : {analytics.get('profit_factor', 0)}")
        print(f"Expectancy         : {analytics.get('expectancy', 0)}%")
        print(f"Maximum Drawdown   : {report.max_drawdown}%")
        print(f"CAGR (annualized)  : {report.cagr:.2f}%")
        print(f"Sharpe (trade-level, annualized) : {report.sharpe_ratio:.2f}")

        print()
        print(f"Starting Capital   : {currency_symbol}{portfolio.starting_capital:,.2f}")
        print(f"Ending Capital     : {currency_symbol}{portfolio.current_capital:,.2f}")
        print(f"Net Profit         : {currency_symbol}{portfolio.profit():,.2f}")
        print(f"Modeled Charges    : {currency_symbol}{portfolio.total_costs:,.2f}")
        print(f"ACTUAL PORTFOLIO RETURN : {portfolio.total_return():.2f}%")

        if market is not None and report.trades:
            start, end = report._evaluation_span
            bench = market.benchmark_return(start, end)
            if bench is not None:
                print(f"{index_label} TRI RETURN : {bench:.2f}% (same window, dividends reinvested)")
                print(f"Strategy vs Benchmark   : {portfolio.total_return() - bench:+.2f} pts")

        trades = report.trades

        if trades:

            worst = sorted(
                trades,
                key=lambda t: getattr(t, "net_return_percent", t.return_percent),
            )[:5]

            print()
            print("Worst 5 Individual Trades")
            print("-" * 25)

            for t in worst:
                print(
                    f"{t.symbol:<12} {t.buy_date.date()} -> {t.sell_date.date()} "
                    f"| gross {t.return_percent:>7.2f}% "
                    f"net {getattr(t, 'net_return_percent', t.return_percent):>7.2f}% "
                    f"| {t.holding_days} bars | {t.exit_reason} "
                    f"| Buy: {t.buy_price:.2f} Sell: {t.sell_price:.2f}"
                )

        print("=" * 50)
        if market is not None:
            print("NOTE: Indian strategy signals use dated NIFTY 50")
            print("membership from 2023-09 onward; earlier dates are excluded.")
            print("Required constituent price coverage passed validation.")
            print("Known Tata Motors demerger-crossing trades/labels are excluded;")
            print("other corporate-action data adjustments may still need review.")
        print("=" * 50)
