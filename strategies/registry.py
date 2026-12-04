from strategies.weighted_strategy import WeightedStrategy
from strategies.trend_strategy import TrendStrategy
from strategies.breakout_strategy import BreakoutStrategy
from strategies.mean_reversion_strategy import MeanReversionStrategy
from strategies.ml_signal_strategy import MLSignalStrategy


class StrategyRegistry:
    unavailable_strategies = {}

    @classmethod
    def all(cls):
        """
        Return strategies that can produce the strategy they advertise.
        An invalid or legacy ML artifact is reported as unavailable,
        rather than labeling technical-only fallback results as ML.
        """
        cls.unavailable_strategies = {}
        strategies = [
            WeightedStrategy(),
            TrendStrategy(),
            BreakoutStrategy(),
            MeanReversionStrategy(),
        ]
        ml_strategy = MLSignalStrategy()
        if ml_strategy.ml_ready:
            strategies.append(ml_strategy)
        else:
            cls.unavailable_strategies[ml_strategy.identifier] = (
                ml_strategy.fallback_reason or "model failed validation"
            )
        return strategies
