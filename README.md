# KandiTrades

India-only market research and stock scanning. Running `main.py` in VS Code
or with `python main.py` scans the NIFTY 50 research universe, evaluates
available strategies across four walk-forward folds, exports the results, and
asks whether you want to open the local dashboard.

> **Research and education only.** This project is not investment advice or a
> recommendation to buy, sell, or hold any security. It is provided without
> warranty; verify data and results independently before making decisions.

The project is distributed under the [MIT License](LICENSE). The license
covers this repository's code, not third-party data, model weights, or other
materials, which retain their respective terms.

Strategies and folds run in sequence. The 81 parameter combinations within
each fold are evaluated in a process pool capped at four workers. Numerical
libraries are limited to one thread per worker to prevent nested thread
pools from increasing CPU use. There are no quick, partial, scan-only,
market, strategy, or worker-count run options.

## Run

In VS Code, open `main.py` and click the play button labeled **Run Python
File** at the top right. It starts the complete run in the integrated
terminal; there are no launch configurations to choose. Before research,
the program checks the ML model and trains it if its files are missing or
outdated. A training failure stops the run instead of silently omitting ML.
The same run is available from a terminal:

```bash
python main.py
```

The only command option is the standard help screen:

```bash
python main.py --help
```

After research, answer `y` or `n` in the terminal. The default is `n`.

## Research flow

1. Load or download cached daily prices for current and historical NIFTY 50
   constituents.
2. Calculate indicators and export current NIFTY 50 scanner scores.
3. For each strategy, generate four rolling train/test folds. Each fold
   uses the supported point-in-time NIFTY 50 membership calendar (from
   2023-09-01 onward) to set its boundaries. Older price history remains
   available to warm up indicators, while parameter selection and evaluation
   use only eligible dates.
4. Combine scan results, every parameter combination, folds, strategy
   summaries, trades, and diagnostics into `kanditrades_analysis.csv`.
   Folds without qualifying parameters are counted as cash periods and
   labeled in the fold results. Each run is archived with a manifest and audit.
5. Ask whether to start the India-only Streamlit dashboard.

The strategies are Weighted, Trend, Breakout, Mean Reversion, and ML Signal.
ML signals are eligible only from the trained model's safe-use cutoff; earlier
dates use technical scoring. Training metrics do not establish profitability.

## India data handling

- `data/nifty50.py` contains the current 50-symbol scan universe.
- `data/nifty50_history.py` records dated membership and Yahoo symbol aliases
  for historical research. Supported membership history begins on
  2023-09-01; the run fails closed when required price coverage is missing.
- New Yahoo downloads explicitly use adjusted OHLCV. A cache is used only if
  its sidecar records `auto_adjust=True` and a matching SHA-256 digest; older
  cache files are refreshed before research.
- NIFTY 50 TRI history is retrieved from an unofficial, undocumented
  `niftyindices.com` endpoint that may change or stop working without notice.
  NSE's [website terms](https://www.nseindia.com/static/nse-terms-of-use)
  restrict automated collection and reuse; NSE Indices describes index data
  as a paid subscription service. Confirm that your use is permitted and
  obtain any needed permission. This project grants no rights to that data.
- Research excludes trades and ML labels crossing the known Tata Motors
  demerger window. The run audit verifies price-adjustment provenance for
  every stock and the benchmark.
- Transaction costs are modeled in net returns. Brokerage is set to zero;
  configured statutory charges and the ₹20 depository charge are included.
  The CSV also stress-tests fees and 0/5/10/20 bps of slippage per side while
  replaying the same concurrent portfolio.

Backtested results describe historical data and do not guarantee future
performance. Review the audit warnings and trade diagnostics before relying
on a result.
