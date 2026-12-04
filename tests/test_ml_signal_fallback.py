"""Regression test for the MLSignalStrategy.max_score bug: when no
model is loaded (ml_ready=False), max_score used to still include the
30-point ML weight in the denominator even though score() never adds
the corresponding ml_boost. That silently deflated every normalized
score by ~15% in technical-only fallback mode, making the strategy
clear the buy threshold far less often than plain WeightedStrategy on
identical technical signals.
"""

from strategies.ml_signal_strategy import MLSignalStrategy
from strategies.weighted_strategy import WeightedStrategy


def test_fallback_max_score_matches_weighted_strategy(tmp_path):
    """With no model file, MLSignalStrategy's max_score must equal
    WeightedStrategy's max_score exactly - the fallback claims to be
    'the same technical scoring', so its denominator can't be wider."""
    missing_model_path = str(tmp_path / "does_not_exist.pkl")
    strategy = MLSignalStrategy(ml_model_path=missing_model_path)

    assert strategy.ml_ready is False
    assert strategy.max_score == WeightedStrategy().max_score


def test_max_score_still_includes_ml_weight_when_model_loaded(monkeypatch, tmp_path):
    """When a model IS loaded, the +30 ML weight belongs in the
    denominator, since score() can actually award those points."""
    strategy = MLSignalStrategy(ml_model_path=str(tmp_path / "does_not_exist.pkl"))
    # Simulate a successfully loaded model without needing a real
    # trained .pkl file (none available in this offline environment).
    strategy.ml_ready = True

    assert strategy.max_score == WeightedStrategy().max_score + 30
