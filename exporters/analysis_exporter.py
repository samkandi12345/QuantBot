"""Combine the run's tabular outputs into one analysis-ready CSV."""

import csv
from pathlib import Path


EXPORTS = {
    "scan": "kanditrades_results.csv",
    "strategy_summary": "kanditrades_strategy_summary.csv",
    "equity_curve": "kanditrades_equity_curve.csv",
    "fold_results": "kanditrades_fold_results.csv",
    "parameter_combinations": "kanditrades_parameter_robustness.csv",
    "trades": "kanditrades_trade_diagnostics.csv",
    "exit_diagnostics": "kanditrades_exit_diagnostics.csv",
    "cost_sensitivity": "kanditrades_cost_sensitivity.csv",
}


def consolidate_analysis_csv(output_path="kanditrades_analysis.csv"):
    """Merge scan and research tables, tagging each row with its dataset."""
    output_path = Path(output_path)
    sources = [(dataset, output_path.parent / name) for dataset, name in EXPORTS.items()]
    datasets = []
    columns = []

    for dataset, path in sources:
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            headers = reader.fieldnames or []
            columns.extend(column for column in headers if column not in columns)
            datasets.append((dataset, headers, list(reader)))

    if not datasets:
        raise FileNotFoundError("No scan or research CSV exports were created.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=["Dataset", *columns])
        writer.writeheader()
        for dataset, _headers, rows in datasets:
            for row in rows:
                writer.writerow({"Dataset": dataset, **row})

    for _dataset, path in sources:
        if path.exists() and path.resolve() != output_path.resolve():
            path.unlink()

    return output_path
