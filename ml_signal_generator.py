"""
ML-based signal generation using XGBoost/LightGBM.
Learns from historical trades to predict winning buy signals.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, f1_score
)
import xgboost as xgb
import joblib
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional

import config.settings as settings
from backtesting.simulator import Simulator


class FeatureEngineer:
    """Extracts ML features from stock data and indicators."""
    
    @staticmethod
    def engineer_features(
        stock,
        buy_index: int,
        technical_score: float = None
    ) -> Dict:
        """
        Extract features at a specific buy point.
        
        Args:
            stock: Stock object with data and indicators
            buy_index: Index in stock.data where we evaluate buy signal
            technical_score: Score from weighted strategy (optional)
        
        Returns:
            Dictionary of feature values
        """
        data = stock.data.iloc[:buy_index + 1].copy()
        close = data["Close"].iloc[-1]
        
        features = {}
        
        # ==================== PRICE MOMENTUM ====================
        
        # Recent price change (1, 3, 5 days)
        features["price_change_1d_pct"] = (
            (close - data["Close"].iloc[-2]) / data["Close"].iloc[-2] * 100
        ) if len(data) >= 2 else 0
        
        features["price_change_3d_pct"] = (
            (close - data["Close"].iloc[-3]) / data["Close"].iloc[-3] * 100
        ) if len(data) >= 3 else 0
        
        features["price_change_5d_pct"] = (
            (close - data["Close"].iloc[-5]) / data["Close"].iloc[-5] * 100
        ) if len(data) >= 5 else 0
        
        features["price_change_10d_pct"] = (
            (close - data["Close"].iloc[-10]) / data["Close"].iloc[-10] * 100
        ) if len(data) >= 10 else 0
        
        # ==================== MOVING AVERAGES ====================
        
        sma = stock.get_indicator(f"SMA_{settings.SMA_PERIOD}").iloc[buy_index]
        ema = stock.get_indicator(f"EMA_{settings.EMA_PERIOD}").iloc[buy_index]
        
        features["close_above_sma_pct"] = ((close - sma) / sma * 100)
        features["close_above_ema_pct"] = ((close - ema) / ema * 100)
        features["sma_ema_gap_pct"] = ((sma - ema) / ema * 100)
        features["close_above_both"] = float(close > sma and close > ema)
        
        # ==================== RSI ====================
        
        rsi = stock.get_indicator(f"RSI_{settings.RSI_PERIOD}").iloc[buy_index]
        features["rsi"] = rsi
        features["rsi_oversold"] = float(rsi < 30)
        features["rsi_overbought"] = float(rsi > 70)
        features["rsi_neutral"] = float(30 <= rsi <= 70)
        
        # ==================== MACD ====================
        
        macd_data = stock.get_indicator(
            f"MACD_{settings.MACD_SHORT_PERIOD}_{settings.MACD_LONG_PERIOD}_{settings.MACD_SIGNAL_PERIOD}"
        )
        macd = macd_data["macd"].iloc[buy_index]
        signal = macd_data["signal"].iloc[buy_index]
        
        features["macd"] = macd
        features["macd_signal"] = signal
        features["macd_histogram"] = (macd - signal)
        features["macd_bullish"] = float(macd > signal)
        features["macd_positive"] = float(macd > 0)
        
        # ==================== BOLLINGER BANDS ====================
        
        bb = stock.get_indicator(
            f"BOLLINGER_{settings.BOLLINGER_PERIOD}_{settings.BOLLINGER_STD_DEV}"
        )
        upper = bb["upper"].iloc[buy_index]
        middle = bb["middle"].iloc[buy_index]
        lower = bb["lower"].iloc[buy_index]
        
        bb_width = upper - lower
        features["bb_width"] = bb_width
        features["bb_position"] = (
            (close - lower) / bb_width if bb_width != 0 else 0.5
        )
        features["close_at_lower_band"] = float(close <= lower)
        features["close_below_middle"] = float(close < middle)
        
        # ==================== VOLUME ====================
        
        volume = stock.get_indicator(f"VOLUME_{settings.VOLUME_PERIOD}")
        ratio = volume["ratio"].iloc[buy_index]
        
        features["volume_ratio"] = ratio
        features["volume_surge"] = float(ratio >= 2.0)
        features["volume_strong"] = float(ratio >= 1.5)
        features["volume_above_avg"] = float(ratio >= 1.0)
        
        # Volume momentum
        current_vol = data["Volume"].iloc[-1]
        avg_vol_20 = data["Volume"].tail(20).mean()
        features["volume_trend_20"] = (current_vol - avg_vol_20) / avg_vol_20 if avg_vol_20 > 0 else 0
        
        # ==================== VOLATILITY (ATR) ====================
        
        atr_data = stock.get_indicator(f"ATR_{settings.ATR_PERIOD}")
        if atr_data is not None:
            atr = atr_data.iloc[buy_index]
            features["atr"] = atr
            features["atr_pct_of_close"] = (atr / close * 100) if close > 0 else 0
        else:
            features["atr"] = 0
            features["atr_pct_of_close"] = 0
        
        # ==================== RELATIVE STRENGTH ====================
        
        rs_data = stock.get_indicator("RELATIVE_STRENGTH")
        if rs_data is not None and len(rs_data) > buy_index:
            rs = rs_data["relative_strength"].iloc[buy_index]
            if rs == rs:  # Check for NaN
                features["relative_strength"] = rs
                features["rs_outperforming"] = float(rs >= 1.0)
                features["rs_strongly_outperforming"] = float(rs >= 1.1)
            else:
                features["relative_strength"] = 1.0
                features["rs_outperforming"] = 0.0
                features["rs_strongly_outperforming"] = 0.0
        else:
            features["relative_strength"] = 1.0
            features["rs_outperforming"] = 0.0
            features["rs_strongly_outperforming"] = 0.0
        
        # ==================== TECHNICAL SCORE ====================
        
        if technical_score is not None:
            features["technical_score"] = technical_score
        
        # ==================== VOLATILITY & RISK ====================
        
        # Recent volatility (std dev of returns)
        returns = data["Close"].pct_change().tail(10)
        features["volatility_10d"] = returns.std() * 100 if len(returns) > 1 else 0
        
        # High-Low range relative to close
        hl_range = (data["High"].iloc[-1] - data["Low"].iloc[-1]) / close * 100
        features["hl_range_pct"] = hl_range
        
        return features


class MLSignalDataset:
    """Builds training dataset from backtesting trade history."""
    
    def __init__(self, backtester, strategy):
        self.backtester = backtester
        self.strategy = strategy
        
    def build_dataset(
        self,
        ranked_stocks,
        win_threshold_pct: float = 2.0,
        verbose: bool = False
    ) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """
        Build ML training dataset from stock data.
        
        Labels:
            1 = Winning trade (return > win_threshold_pct)
            0 = Losing/neutral trade (return <= win_threshold_pct)
        
        Args:
            ranked_stocks: List of Stock objects
            win_threshold_pct: Minimum return % to label as win
            verbose: Print progress
        
        Returns:
            (features_df, labels_series)
        """
        X = []
        y = []
        sample_dates = []
        from data.nifty50_history import membership_as_of, valid_price_window
        
        for stock in ranked_stocks:
            if verbose:
                print(f"Processing {stock.symbol}...")
            
            data = stock.data
            
            if len(data) <= 30 + 30:  # Need enough history
                continue
            
            # Prepare indicators once
            from backtesting.evaluator import Evaluator
            evaluator = Evaluator(strategy=self.strategy, market=self.backtester.market)
            evaluator.prepare(stock)
            
            # Generate potential buy points
            holding_period = settings.DEFAULT_HOLDING_PERIOD
            for buy_index in range(30, len(data) - holding_period, 2):

                sample_date = data.index[buy_index]
                if (
                    self.backtester.market is not None
                    and not membership_as_of(stock.symbol, sample_date)
                ):
                    continue
                
                historical_stock = evaluator.evaluate(stock, buy_index)
                technical_score = historical_stock.normalized_score
                
                # Only use high-confidence signals from original strategy
                if technical_score < settings.BUY_THRESHOLD:
                    continue
                
                # Get features at this point
                features = FeatureEngineer.engineer_features(
                    stock, buy_index, technical_score
                )
                
                # Label the same next-open entry and stop/target/time exit
                # rules that the production backtester uses.
                trade = Simulator().simulate_trade(
                    stock, buy_index, holding_period
                )
                if trade is None:
                    continue
                if (
                    self.backtester.market is not None
                    and not valid_price_window(
                        stock.symbol, trade.buy_date, trade.sell_date
                    )
                ):
                    continue

                return_pct = trade.return_percent
                from backtesting.portfolio import Portfolio
                sample_notional = 100000 * settings.POSITION_SIZE
                costs = Portfolio().calculate_costs(
                    sample_notional,
                    sample_notional * (1 + return_pct / 100),
                )
                return_pct -= costs / sample_notional * 100
                
                label = 1 if return_pct > win_threshold_pct else 0
                
                X.append(features)
                y.append(label)
                sample_dates.append(sample_date)
        
        if verbose:
            print(f"Total samples: {len(X)}")
            print(f"Winning trades: {sum(y)} ({sum(y)/len(y)*100:.1f}%)")
            print(f"Losing trades: {len(y) - sum(y)} ({(1-sum(y)/len(y))*100:.1f}%)")
        
        X_df = pd.DataFrame(X)
        y_series = pd.Series(y, name="label")
        
        return X_df, y_series, pd.Series(sample_dates, name="signal_date")


class MLSignalModel:
    """XGBoost model for predicting buy signal quality."""
    
    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.training_protocol = "chronological_purged_causal_v2"
        self.safe_after_date = None
        self.model_path = model_path or "models/ml_signal_model.pkl"
        self.scaler_path = model_path.replace(".pkl", "_scaler.pkl") if model_path else "models/ml_signal_scaler.pkl"
        
    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        random_state: int = 42,
        sample_dates: Optional[pd.Series] = None,
        verbose: bool = True
    ) -> Dict:
        """
        Train XGBoost model on feature/label pairs.
        
        Args:
            X: Feature DataFrame
            y: Label Series (0/1)
            test_size: Train/test split ratio
            random_state: Reproducibility seed
            verbose: Print metrics
        
        Returns:
            Dictionary of training metrics
        """
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Keep the most recent period untouched. Purge the 20 calendar
        # days before the test boundary because forward labels overlap it.
        if sample_dates is None or len(sample_dates) != len(X):
            raise ValueError("Chronological sample_dates are required for leakage-safe training")
        dates = pd.to_datetime(sample_dates).reset_index(drop=True)
        ordered = dates.sort_values(kind="stable").index
        X = X.iloc[ordered].reset_index(drop=True)
        y = y.iloc[ordered].reset_index(drop=True)
        dates = dates.iloc[ordered].reset_index(drop=True)
        unique_dates = dates.drop_duplicates().sort_values().reset_index(drop=True)
        if len(unique_dates) < 3:
            raise ValueError("Need at least three distinct signal dates for a chronological split")
        test_boundary = unique_dates.iloc[max(1, int(len(unique_dates) * (1 - test_size)))]
        # The artifact is eligible for inference only from the untouched
        # test boundary onward. This keeps a pretrained model from leaking
        # validation-period information into earlier walk-forward folds.
        self.safe_after_date = pd.Timestamp(test_boundary)
        train_dates = unique_dates[unique_dates < (test_boundary - pd.Timedelta(days=30))]
        if len(train_dates) < 3:
            raise ValueError("Not enough history after purging overlapping forward labels")
        validation_boundary = train_dates.iloc[max(1, int(len(train_dates) * 0.85))]
        test_mask = dates >= test_boundary
        validation_mask = (dates >= validation_boundary) & (dates < (test_boundary - pd.Timedelta(days=30)))
        fit_mask = dates < (validation_boundary - pd.Timedelta(days=30))
        X_fit, y_fit = X.loc[fit_mask], y.loc[fit_mask]
        X_validation, y_validation = X.loc[validation_mask], y.loc[validation_mask]
        X_test, y_test = X.loc[test_mask], y.loc[test_mask]
        if (X_fit.empty or X_validation.empty or X_test.empty
                or y_fit.nunique() < 2 or y_validation.nunique() < 2
                or y_test.nunique() < 2):
            raise ValueError("Purged chronological split produced an unusable fit, validation, or test sample")
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_fit)
        X_validation_scaled = self.scaler.transform(X_validation)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train XGBoost
        # NOTE: modern xgboost (2.x/3.x) moved `early_stopping_rounds` from
        # .fit() to the constructor, and dropped `use_label_encoder`
        # entirely (it now errors if passed) - this is what was causing
        # the version error. Constructor args below are compatible with
        # xgboost>=2.0 (tested against the 3.4 series).
        self.model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=4,
            eval_metric='logloss',
            early_stopping_rounds=20,
            verbosity=0
        )
        
        self.model.fit(
            X_train_scaled, y_fit,
            eval_set=[(X_validation_scaled, y_validation)],
            verbose=False
        )
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        metrics = {
            "train_size": len(X_fit),
            "validation_size": len(X_validation),
            "test_size": len(X_test),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_pred_proba),
            "precision": (y_pred & y_test).sum() / y_pred.sum() if y_pred.sum() > 0 else 0,
            "recall": (y_pred & y_test).sum() / y_test.sum() if y_test.sum() > 0 else 0,
            "safe_after_date": self.safe_after_date.date().isoformat(),
        }
        
        if verbose:
            print("\n=== ML Signal Model Performance ===")
            print(f"Train samples: {metrics['train_size']}")
            print(f"Test samples: {metrics['test_size']}")
            print(f"F1 Score: {metrics['f1_score']:.4f}")
            print(f"ROC AUC: {metrics['roc_auc']:.4f}")
            print(f"Precision: {metrics['precision']:.4f}")
            print(f"Recall: {metrics['recall']:.4f}")
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred))
        
        return metrics
    
    def predict_signal_quality(self, features: Dict, as_of_date=None) -> float:
        """
        Predict win probability for a set of features (0.0 to 1.0).
        
        Args:
            features: Dictionary of feature values
        
        Returns:
            Probability of winning trade (0-1)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        if self.safe_after_date is None or as_of_date is None:
            raise ValueError("A model cutoff and prediction date are required for safe inference")
        if pd.Timestamp(as_of_date) < self.safe_after_date:
            raise ValueError(
                f"Model is only valid from {self.safe_after_date.date()} onward"
            )
        
        # Convert features to DataFrame with correct column order
        X = pd.DataFrame([features])[self.feature_names]
        X_scaled = self.scaler.transform(X)
        
        proba = self.model.predict_proba(X_scaled)[0, 1]
        return proba
    
    def save(self):
        """Save model and scaler to disk."""
        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        
        # Save feature names
        config = {
            "feature_names": self.feature_names,
            "training_protocol": self.training_protocol,
            "safe_after_date": self.safe_after_date.date().isoformat(),
        }
        config_path = self.model_path.replace(".pkl", "_config.json")
        with open(config_path, "w") as f:
            json.dump(config, f)
    
    def load(self):
        """Load model and scaler from disk."""
        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        
        # Load feature names
        config_path = self.model_path.replace(".pkl", "_config.json")
        with open(config_path, "r") as f:
            config = json.load(f)
            if config.get("training_protocol") != self.training_protocol:
                raise ValueError(
                    "Saved model predates cutoff-safe training; retrain before use"
                )
            safe_after_date = config.get("safe_after_date")
            if not safe_after_date:
                raise ValueError("Saved model has no safe inference cutoff; retrain before use")
            self.safe_after_date = pd.Timestamp(safe_after_date)
            self.feature_names = config["feature_names"]
    
    def feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get top N most important features."""
        if self.model is None:
            raise ValueError("Model not trained.")
        
        importance = pd.DataFrame({
            "feature": self.feature_names,
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)
        
        return importance.head(top_n)


if __name__ == "__main__":
    print("ML Signal Generator module loaded.")
    print("Usage: Import and use FeatureEngineer, MLSignalDataset, MLSignalModel")
