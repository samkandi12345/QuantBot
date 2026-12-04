# Run steps

Use the standard India-only run:

```bash
python main.py
```

It scans NIFTY 50 research constituents, runs every strategy and all four
walk-forward folds in sequence, uses at most four worker processes for each
fold's parameter sweep, and writes all scan and research tables to
`kanditrades_analysis.csv`. After completion, answer the terminal's Y/N
question to open the dashboard; it stays closed by default.

See [ML_GUIDE.md](ML_GUIDE.md) to train the optional ML model.
