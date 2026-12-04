from backtesting.trade import Trade
from config import settings


class Simulator:

    def simulate_trade(self, stock, signal_index, holding_period):
        """
        Signal generated on today's close.
        Entry happens on the NEXT day's open.
        """

        data = stock.data

        def marks_through(exit_index):
            return {
                date: float(close)
                for date, close in zip(
                    data.index[entry_index:exit_index + 1],
                    data["Close"].iloc[entry_index:exit_index + 1],
                )
            }

        entry_index = signal_index + 1

        if entry_index >= len(data):
            return None

        buy_price = data["Open"].iloc[entry_index]
        buy_date = data.index[entry_index]

        # ---------------------------------------------------
        # ATR EXITS
        # ---------------------------------------------------

        if settings.USE_ATR_EXITS:

            atr = stock.get_indicator(
                f"ATR_{settings.ATR_PERIOD}"
            ).iloc[signal_index]

            # Fallback if ATR isn't available yet
            if atr != atr or atr <= 0:
                atr = buy_price * 0.05

            stop_loss_price = (
                buy_price
                - atr * settings.ATR_STOP_MULTIPLIER
            )

            take_profit_price = (
                buy_price
                + atr * settings.ATR_TARGET_MULTIPLIER
            )

        else:

            stop_loss_price = buy_price * (
                1 - settings.STOP_LOSS / 100
            )

            take_profit_price = buy_price * (
                1 + settings.TAKE_PROFIT / 100
            )

        # ---------------------------------------------------

        exit_bound = min(
            entry_index + holding_period,
            len(data)
        )

        for i in range(entry_index, exit_bound):

            low = data["Low"].iloc[i]
            high = data["High"].iloc[i]
            open_price = data["Open"].iloc[i]
            date = data.index[i]

            hit_stop = low <= stop_loss_price
            hit_target = high >= take_profit_price

            # With daily OHLC data, a candle can touch both levels without
            # revealing their order. Resolve that ambiguity explicitly.
            if hit_stop and (
                not hit_target
                or settings.INTRADAY_EXIT_PRIORITY == "stop_loss"
            ):
                # A stop-market order cannot fill at its trigger after a
                # gap through that level; use the worse opening price.
                stop_fill_price = min(open_price, stop_loss_price)

                return Trade(
                    stock.symbol,
                    buy_date,
                    date,
                    buy_price,
                    stop_fill_price,
                    (
                        (stop_fill_price - buy_price)
                        / buy_price
                    ) * 100,
                    exit_reason="STOP_LOSS",
                    holding_days=i - entry_index + 1,
                    mark_prices=marks_through(i),
                )

            if hit_target:

                return Trade(
                    stock.symbol,
                    buy_date,
                    date,
                    buy_price,
                    take_profit_price,
                    (
                        (take_profit_price - buy_price)
                        / buy_price
                    ) * 100,
                    exit_reason="TAKE_PROFIT",
                    holding_days=i - entry_index + 1,
                    mark_prices=marks_through(i),
                )

        last_index = exit_bound - 1

        sell_price = data["Close"].iloc[last_index]
        sell_date = data.index[last_index]

        return Trade(
            stock.symbol,
            buy_date,
            sell_date,
            buy_price,
            sell_price,
            (
                (sell_price - buy_price)
                / buy_price
            ) * 100,
            exit_reason="TIME_EXIT",
            holding_days=last_index - entry_index + 1,
            mark_prices=marks_through(last_index),
        )
