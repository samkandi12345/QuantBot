# Quick start

1. Install dependencies from `requirements.txt` in the project's Python
   environment.
2. Open the project folder in VS Code, open `main.py`, and click the play
   button labeled **Run Python File** at the top right. You do not need to
   choose a launch configuration. You can also run `python main.py` in the
   project directory.
3. The program checks the ML model first. If it is missing or outdated, it
   trains an India model before research; this first training can take a while.
   If training fails, the run stops clearly instead of pretending ML was used.
4. Wait for the complete India research run to finish. It scans the NIFTY 50
   research universe, evaluates all strategies and combinations across four
   folds, and writes `kanditrades_analysis.csv`. The terminal then asks if
   you want to open the dashboard; press Enter or type `n` to keep it closed.

The run has no quick, partial, scan-only, market, strategy, or worker-count
presets. Parameter combinations within each fold use at most four worker
processes. Strategies and folds run sequentially.

For model training, see [ML_GUIDE.md](ML_GUIDE.md). For run details, see
[COMMANDS.md](COMMANDS.md).
