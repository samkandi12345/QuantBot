# KandiTrades — run reference

Open `main.py` in VS Code and click **Run Python File**, or use:

```bash
python main.py
```

This always runs the complete India research pipeline: all strategies, four
walk-forward folds per strategy, and every parameter combination per fold.
The combination sweep uses at most four worker processes. The terminal shows
only the active progress bar, then asks `Open the dashboard? [y/N]:` after a
successful run. Press Enter or type `n` to leave the dashboard closed; type
`y` to open it in your browser.

The run writes scan and research data to the single file
`kanditrades_analysis.csv`. Detailed execution messages are saved under
`logs/`. Each research run also keeps an archive and audit under
`outputs/research_runs/`.
