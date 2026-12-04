#!/usr/bin/env python3
"""
Quick demo: Load existing backtest data and train ML model.

This script validates the ML pipeline by:
1. Loading NIFTY 50 data
2. Running the weighted strategy
3. Generating trade history
4. Training the ML model
5. Comparing predictions on sample trades
"""

import sys
from pathlib import Path

import pandas as pd

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import config.settings as settings
from data.nifty50 import NIFTY50
from scanner.stock_scanner import StockScanner
from indicators.indicator_pipeline import IndicatorPipeline
from strategies.weighted_strategy import WeightedStrategy
from backtesting.backtester import Backtester
from ml_signal_generator import MLSignalDataset, MLSignalModel, FeatureEngineer


def quick_demo():
    """Quick demo of ML signal generation."""
    
    print("=" * 70)
    print("ML SIGNAL GENERATOR - QUICK DEMO")
    print("=" * 70)
    
    # 1. Load data
    print("\n[1/5] Loading NIFTY 50 data...")
    symbols = NIFTY50[:10]  # Use first 10 for speed
    print(f"  Symbols: {', '.join(symbols)}")
    
    # 2. Scan
    print("\n[2/5] Downloading and preparing data...")
    scanner = StockScanner()
    market = scanner.scan_market(symbols)
    print(f"  Scanned {len(market.stocks)} stocks successfully")
    
    # 3. Generate candidates
    print("\n[3/5] Generating training data from WeightedStrategy...")
    strategy = WeightedStrategy()
    backtester = Backtester(strategy=strategy, market=market)
    
    dataset_builder = MLSignalDataset(backtester, strategy)
    X, y, sample_dates = dataset_builder.build_dataset(
        list(market.stocks.values()),
        win_threshold_pct=2.0,
        verbose=True
    )
    
    if len(X) == 0:
        print("  ERROR: No data generated. Check data download.")
        return
    
    # 4. Train model
    print("\n[4/5] Training XGBoost model...")
    model = MLSignalModel()
    metrics = model.train(X, y, sample_dates=sample_dates, verbose=True)
    
    # 5. Show feature importance
    print("\n[5/5] Top Features (Most Predictive):")
    print()
    importance = model.feature_importance(top_n=10)
    for idx, row in importance.iterrows():
        pct = row["importance"] * 100
        bar = "█" * int(pct / 1.5)
        print(f"  {row['feature']:28} {bar:40} {pct:5.1f}%")
    
    # Demo: Make a prediction on a sample
    print("\n" + "=" * 70)
    print("SAMPLE PREDICTION")
    print("=" * 70)
    
    safe_test_dates = pd.to_datetime(sample_dates) >= pd.Timestamp(
        metrics["safe_after_date"]
    )
    sample_index = safe_test_dates[safe_test_dates].index[-1]
    sample_features = X.loc[sample_index].to_dict()
    sample_true_label = y.loc[sample_index]
    sample_date = sample_dates.loc[sample_index]

    pred_prob = model.predict_signal_quality(sample_features, as_of_date=sample_date)
    pred_label = 1 if pred_prob > 0.5 else 0
    
    print(f"\nSample stock signal:")
    print(f"  Actual outcome: {'WIN ✓' if sample_true_label else 'LOSS ✗'}")
    print(f"  Model prediction: {pred_prob:.1%} probability of win")
    print(f"  Predicted outcome: {'WIN ✓' if pred_label else 'LOSS ✗'}")
    print(f"  Confidence: {abs(pred_prob - 0.5) * 100:.1f}%")
    
    # Show top contributing features for this sample
    print(f"\nTop features for this sample:")
    top_features = importance.head(5)
    for idx, row in top_features.iterrows():
        feature = row["feature"]
        value = sample_features.get(feature, "N/A")
        print(f"  {feature:28} = {value:10.2f}")
    
    print("\n" + "=" * 70)
    print("✓ DEMO COMPLETE")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Train full model: python train_ml_model.py")
    print("  2. Test the model with the complete India run: python main.py")
    print("  3. Read guide: cat ML_GUIDE.md")
    print("=" * 70)


if __name__ == "__main__":
    quick_demo()
