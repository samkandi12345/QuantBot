"""
Training script to build and train the ML signal model.

This script:
1. Loads historical NIFTY 50 stock data
2. Generates trade candidates using your existing weighted strategy
3. Labels trades as winners/losers based on forward returns
4. Trains XGBoost to predict winning signals
5. Evaluates model performance
6. Saves model for production use
"""

import argparse
from pathlib import Path

import config.settings as settings
from config.markets import INDIA
from data.nifty50 import NIFTY50
from scanner.stock_scanner import StockScanner
from strategies.weighted_strategy import WeightedStrategy
from backtesting.backtester import Backtester
from ml_signal_generator import MLSignalDataset, MLSignalModel


def train_ml_model(
    win_threshold_pct: float = 2.0,
    model_path: str = None,
    verbose: bool = True
):
    """
    Train ML signal model on historical backtesting data.

    Args:
        win_threshold_pct: Minimum return % to label as winning trade
        model_path: Path to save trained model. Defaults to
            ``models/ml_signal_model.pkl``.
        verbose: Print progress
    """

    market_config = INDIA
    model_path = model_path or "models/ml_signal_model.pkl"

    if verbose:
        print("=" * 60)
        print(f"ML SIGNAL MODEL TRAINING - {market_config.flag} {market_config.name}")
        print("=" * 60)

    # ==================== LOAD DATA ====================

    if verbose:
        print(f"\n[1/5] Loading NIFTY 50 symbols...")

    symbols = NIFTY50

    if verbose:
        print(f"  Found {len(symbols)} symbols")

    # ==================== SCAN & PREPARE STOCKS ====================

    if verbose:
        print(f"\n[2/5] Scanning and preparing stock data...")
        print(f"  History: {settings.DATA_PERIOD}")
        print("  Downloading data and preparing indicators...")

    scanner = StockScanner(market_config=market_config)
    market = scanner.scan_market(symbols)
    
    if verbose:
        print(f"  Successfully scanned {len(market.stocks)} stocks")
    
    # ==================== GENERATE DATASET ====================
    
    if verbose:
        print(f"\n[3/5] Generating training dataset...")
        print(f"  Strategy: WeightedStrategy (baseline signals)")
        print(f"  Win threshold: {win_threshold_pct}%")
        print(f"  Using technical scores >= {settings.BUY_THRESHOLD}")
    
    strategy = WeightedStrategy()
    backtester = Backtester(strategy=strategy, market=market)
    
    dataset_builder = MLSignalDataset(backtester, strategy)
    X, y, sample_dates = dataset_builder.build_dataset(
        list(market.stocks.values()),
        win_threshold_pct=win_threshold_pct,
        verbose=verbose
    )
    
    if len(X) == 0:
        if verbose:
            print("  ERROR: No training data generated!")
            print("  Check that:")
            print("    1. Stock data was downloaded successfully")
            print("    2. Indicators are being computed")
            print("    3. There are enough high-quality signals")
        return None
    
    # ==================== TRAIN MODEL ====================
    
    if verbose:
        print(f"\n[4/5] Training XGBoost model...")
        print(f"  Total samples: {len(X)}")
        print(f"  Features: {len(X.columns)}")
        print("  Split: chronological fit/validation/test with a 30-day purge")
    
    model = MLSignalModel(model_path=model_path)
    metrics = model.train(X, y, sample_dates=sample_dates, verbose=verbose)
    
    # ==================== FEATURE IMPORTANCE ====================
    
    if verbose:
        print(f"\n[5/5] Top 15 Most Important Features:")
        print()
        importance = model.feature_importance(top_n=15)
        for idx, row in importance.iterrows():
            pct = row["importance"] * 100
            bar = "█" * int(pct / 2)
            print(f"  {row['feature']:30} {bar:40} {pct:5.1f}%")
    
    # ==================== SAVE MODEL ====================
    
    if verbose:
        print(f"\n[6/6] Saving model to disk...")
    
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save()
    
    if verbose:
        print(f"  ✓ Model saved to: {model_path}")
        print(f"  ✓ Scaler saved to: {model_path.replace('.pkl', '_scaler.pkl')}")
        print(f"  ✓ Config saved to: {model_path.replace('.pkl', '_config.json')}")
    
    # ==================== SUMMARY ====================
    
    if verbose:
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"\nModel Performance:")
        print(f"  F1 Score:  {metrics['f1_score']:.4f}")
        print(f"  ROC AUC:   {metrics['roc_auc']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"\nNext steps:")
        print(f"  1. Test the model in backtesting:")
        print("     Add or update the India-trained model, then run python main.py")
        print(f"  2. Compare with WeightedStrategy results")
        print(f"  3. If good, integrate into production scanning")
        print("=" * 60)
    
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train ML signal model on historical NIFTY 50 data"
    )
    parser.add_argument(
        "--win-threshold",
        type=float,
        default=2.0,
        help="Minimum return %% to label trade as win (default: 2.0)"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to save trained India model (default: models/ml_signal_model.pkl)"
    )

    args = parser.parse_args()

    train_ml_model(
        win_threshold_pct=args.win_threshold,
        model_path=args.model_path,
        verbose=True
    )
