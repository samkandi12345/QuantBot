"""
ML-enhanced trading strategy that uses XGBoost predictions
alongside weighted technical indicators.
"""

from strategies.strategy import Strategy
from strategies.weights import *
from config.settings import *
from ml_signal_generator import FeatureEngineer, MLSignalModel


class MLSignalStrategy(Strategy):
    """
    Hybrid strategy: Technical score + ML probability.
    
    Score = Technical Score + (ML Probability × ML_Weight)
    
    This allows the model to learn non-linear patterns that 
    the weighted strategy might miss.
    """
    
    def __init__(self, ml_model_path: str = None):
        """
        Args:
            ml_model_path: Optional path to an India-trained signal model.
                Defaults to ``models/ml_signal_model.pkl``.
        """
        if ml_model_path is None:
            ml_model_path = "models/ml_signal_model.pkl"

        self.ml_model = MLSignalModel(model_path=ml_model_path)
        self.fallback_reason = None
        try:
            self.ml_model.load()
            self.ml_ready = True
        except FileNotFoundError:
            self.fallback_reason = f"model files not found at {ml_model_path}"
            print(f"ML strategy unavailable: {self.fallback_reason}")
            self.ml_ready = False
        except ValueError as exc:
            self.fallback_reason = str(exc)
            print(f"ML strategy unavailable: {self.fallback_reason}")
            self.ml_ready = False

        self._scoring_date = None
        self._include_ml_boost = None
    
    @property
    def description(self):
        return (
            "Hybrid ML + Technical strategy. "
            "Combines weighted technical indicators with ML probability "
            "predictions for stronger buy signals."
        )
    
    @property
    def max_score(self):
        # Base technical max + ML boost
        base_max = (
            SMA_WEIGHT + EMA_WEIGHT + RSI_WEIGHT + MACD_WEIGHT +
            BOLLINGER_WEIGHT + VOLUME_WEIGHT + RS_WEIGHT +
            TREND_CONFIRMATION_BONUS + MOMENTUM_CONFIRMATION_BONUS +
            VOLUME_CONFIRMATION_BONUS + 5
        )

        # BUG FIX: this used to add ml_weight to the denominator
        # unconditionally, even when no model is loaded (self.ml_ready
        # is False) and score() never adds the corresponding ml_boost
        # points. That silently deflated every normalized score by
        # ~15% whenever running technical-only (no model found), making the fallback
        # trigger the buy threshold far less often than plain
        # WeightedStrategy on identical technical signals. Only widen
        # the denominator when there's actually an ML boost to earn.
        include_ml_boost = self.ml_ready
        if self._include_ml_boost is not None:
            include_ml_boost = self._include_ml_boost
        if not include_ml_boost:
            return base_max

        # ML weight adds up to 30 points (30% of base)
        ml_weight = 30

        return base_max + ml_weight
    
    def score(self, stock, market):
        """
        Calculate hybrid score: technical + ML predictions.
        """
        score = 0
        stock.reasons.clear()
        self._scoring_date = stock.data.index[-1]
        safe_after_date = self.ml_model.safe_after_date
        self._include_ml_boost = bool(
            self.ml_ready
            and safe_after_date is not None
            and self._scoring_date >= safe_after_date
        )
        
        close = stock.data["Close"].iloc[-1]
        
        # ==================== TECHNICAL SCORE ====================
        
        sma = stock.get_indicator(f"SMA_{SMA_PERIOD}").iloc[-1]
        ema = stock.get_indicator(f"EMA_{EMA_PERIOD}").iloc[-1]
        rsi = stock.get_indicator(f"RSI_{RSI_PERIOD}").iloc[-1]
        
        macd_data = stock.get_indicator(
            f"MACD_{MACD_SHORT_PERIOD}_{MACD_LONG_PERIOD}_{MACD_SIGNAL_PERIOD}"
        )
        macd = macd_data["macd"].iloc[-1]
        signal = macd_data["signal"].iloc[-1]
        
        # SMA
        sma_gap = ((close - sma) / sma) * 100
        if sma_gap > 1.5:
            pts = SMA_WEIGHT
        elif sma_gap > 0.75:
            pts = int(SMA_WEIGHT * 0.75)
        elif sma_gap > 0.25:
            pts = int(SMA_WEIGHT * 0.5)
        elif sma_gap > 0:
            pts = int(SMA_WEIGHT * 0.25)
        else:
            pts = 0
        score += pts
        stock.reasons.append(f"SMA trend (+{pts})")
        
        # EMA
        ema_gap = ((close - ema) / ema) * 100
        if ema_gap > 1.5:
            pts = EMA_WEIGHT
        elif ema_gap > 0.75:
            pts = int(EMA_WEIGHT * 0.75)
        elif ema_gap > 0.25:
            pts = int(EMA_WEIGHT * 0.5)
        elif ema_gap > 0:
            pts = int(EMA_WEIGHT * 0.25)
        else:
            pts = 0
        score += pts
        stock.reasons.append(f"EMA trend (+{pts})")
        
        # RSI
        if rsi < 30:
            score += RSI_WEIGHT
            stock.reasons.append(f"RSI oversold (+{RSI_WEIGHT})")
        elif 30 <= rsi < 40:
            points = int(RSI_WEIGHT * 0.60)
            score += points
            stock.reasons.append(f"RSI weak zone (+{points})")
        elif 40 <= rsi <= 55:
            points = int(RSI_WEIGHT * 0.25)
            score += points
            stock.reasons.append(f"RSI neutral (+{points})")
        elif 55 < rsi <= 70:
            points = int(RSI_WEIGHT * 0.10)
            score += points
            stock.reasons.append(f"RSI slightly high (+{points})")
        else:
            score -= OVERBOUGHT_RSI_PENALTY
            stock.reasons.append(f"RSI overbought (-{OVERBOUGHT_RSI_PENALTY})")
        
        # MACD
        if macd > signal:
            score += MACD_WEIGHT
            stock.reasons.append(f"MACD bullish (+{MACD_WEIGHT})")
            if macd > 0:
                score += 5
                stock.reasons.append("MACD above zero (+5)")
        else:
            stock.reasons.append("MACD bearish (+0)")
        
        # Bollinger
        bb = stock.get_indicator(
            f"BOLLINGER_{BOLLINGER_PERIOD}_{BOLLINGER_STD_DEV}"
        )
        upper = bb["upper"].iloc[-1]
        middle = bb["middle"].iloc[-1]
        lower = bb["lower"].iloc[-1]
        
        if close <= lower:
            score += BOLLINGER_WEIGHT
            stock.reasons.append(f"Bollinger oversold (+{BOLLINGER_WEIGHT})")
        elif close >= upper:
            stock.reasons.append("Bollinger overextended (+0)")
        elif close < middle:
            points = int(BOLLINGER_WEIGHT * 0.75)
            score += points
            stock.reasons.append(f"Below middle band (+{points})")
        else:
            points = int(BOLLINGER_WEIGHT * 0.40)
            score += points
            stock.reasons.append(f"Above middle band (+{points})")
        
        # Volume
        volume = stock.get_indicator(f"VOLUME_{VOLUME_PERIOD}")
        ratio = volume["ratio"].iloc[-1]
        
        if ratio >= 2:
            score += VOLUME_WEIGHT
            stock.reasons.append(f"Volume surge (+{VOLUME_WEIGHT})")
        elif ratio >= 1.5:
            points = int(VOLUME_WEIGHT * 0.70)
            score += points
            stock.reasons.append(f"Strong volume (+{points})")
        elif ratio >= 1:
            points = int(VOLUME_WEIGHT * 0.40)
            score += points
            stock.reasons.append(f"Above average volume (+{points})")
        else:
            stock.reasons.append("Low volume (+0)")
        
        # Relative Strength
        rs_data = stock.get_indicator("RELATIVE_STRENGTH")
        if rs_data is not None and len(rs_data) > 0:
            rs = rs_data["relative_strength"].iloc[-1]
            if rs == rs:
                if rs >= 1.10:
                    score += RS_WEIGHT
                    stock.reasons.append(f"Strongly outperforming index (+{RS_WEIGHT})")
                elif rs >= 1.0:
                    points = int(RS_WEIGHT * 0.50)
                    score += points
                    stock.reasons.append(f"Outperforming index (+{points})")
                else:
                    score -= WEAK_RS_PENALTY
                    stock.reasons.append(f"Underperforming index (-{WEAK_RS_PENALTY})")
        
        # Confirmation bonuses
        if close > sma and close > ema:
            score += TREND_CONFIRMATION_BONUS
            stock.reasons.append(f"Trend confirmed (+{TREND_CONFIRMATION_BONUS})")
        
        if macd > signal and 40 <= rsi <= 60:
            score += MOMENTUM_CONFIRMATION_BONUS
            stock.reasons.append(f"Momentum confirmed (+{MOMENTUM_CONFIRMATION_BONUS})")
        
        if ratio >= 1.5 and close > ema:
            score += VOLUME_CONFIRMATION_BONUS
            stock.reasons.append(f"Volume confirms trend (+{VOLUME_CONFIRMATION_BONUS})")
        
        technical_score = score
        
        # ==================== ML BOOST ====================
        
        if self._include_ml_boost:
            try:
                # Get current buy index (approximate - last index)
                buy_index = len(stock.data) - 1
                
                # Engineer features
                features = FeatureEngineer.engineer_features(
                    stock, buy_index, technical_score
                )
                
                # Get ML probability
                ml_prob = self.ml_model.predict_signal_quality(
                    features, as_of_date=self._scoring_date
                )
                
                # Convert probability to score boost (0-30 points)
                ml_boost = ml_prob * 30
                score += ml_boost
                
                stock.reasons.append(f"ML probability ({ml_prob:.2%}) (+{ml_boost:.1f})")
                
            except Exception:
                # If ML fails, just use technical score
                self._include_ml_boost = False
                stock.reasons.append(f"ML error, technical only")
        
        stock.score = score
        
        return self.finalize(stock)
