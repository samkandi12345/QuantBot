# ML signal model

## One-button run

Open the `KandiTrades` folder in VS Code, open `main.py`, then click **Run
Python File** (the play button at the top right). The same entry point runs
the complete India research pipeline. It checks the India model first and
trains it automatically if the saved model is missing or uses an unsupported
older format. A valid saved model is reused. Training uses NIFTY 50 history
and caps XGBoost at four threads.

If the model cannot be trained, the run stops with an error instead of
silently producing results that omit ML. On a first run, model training can
take time while data is prepared. Keep the VS Code terminal open. After the
research completes, the existing dashboard prompt accepts `n` to finish
without opening the dashboard.

## What the ML metrics mean

Training labels use the configured next-open entry, stop/target,
holding-period exit, and modeled costs. F1, ROC AUC, precision, and recall
measure classification on the held-out chronological test set; they do not
establish that the strategy is profitable. The model is eligible only from
its recorded safe-use cutoff; earlier dates use technical scoring. Compare ML
with the technical strategies on the same out-of-sample folds, after costs,
including cash periods. No training score guarantees future profits.

The consolidated CSV and run audit are saved under `outputs/research_runs/`.
`demo_ml_signal.py` is a separate development demo and should not be compared
with the complete walk-forward run.
