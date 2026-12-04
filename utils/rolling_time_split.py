from copy import deepcopy


class RollingTimeSplit:

    @staticmethod
    def generate_folds(
        stocks,
        n_folds=4,
        initial_train_ratio=0.4,
        start_date=None,
    ):
        """Split on a chosen evaluation calendar, keeping full stock history.

        When ``start_date`` is supplied, it controls only where fold
        boundaries are placed. Each train/test stock slice still retains all
        earlier bars so rolling indicators have their historical warm-up.
        """

        all_dates = []

        for stock in stocks:
            all_dates.extend(stock.data.index.tolist())

        all_dates = sorted(set(all_dates))
        if start_date is not None:
            all_dates = [
                date for date in all_dates
                if (date.date() if hasattr(date, "date") else date) >= start_date
            ]

        total = len(all_dates)
        initial_train_end = int(total * initial_train_ratio)

        remaining = total - initial_train_end
        test_block_size = remaining // n_folds

        if test_block_size < 1:
            return []

        folds = []

        for i in range(n_folds):

            test_start_idx = initial_train_end + i * test_block_size

            if i < n_folds - 1:
                test_end_idx = initial_train_end + (i + 1) * test_block_size
            else:
                test_end_idx = total

            if test_start_idx >= total:
                break

            train_end_date = all_dates[test_start_idx - 1]
            test_start_date = all_dates[test_start_idx]
            test_end_date = all_dates[test_end_idx - 1]

            train_set = []
            test_set = []

            for stock in stocks:

                train_stock = deepcopy(stock)
                test_stock = deepcopy(stock)

                train_stock.set_data(
                    stock.data[stock.data.index <= train_end_date]
                )

                # Retain all data leading into the test window. Indicators
                # and causal scoring then have their real historical context;
                # Backtester.start_date prevents pre-window signals/trades.
                test_stock.set_data(
                    stock.data[stock.data.index <= test_end_date]
                )

                if len(train_stock.data) > 0:
                    train_set.append(train_stock)

                if len(test_stock.data) > 0:
                    test_set.append(test_stock)

            folds.append({
                "fold": i + 1,
                "train_end": train_end_date,
                "train_set": train_set,
                "test_set": test_set,
                "test_start": test_start_date,
                "test_end": test_end_date
            })

        return folds
