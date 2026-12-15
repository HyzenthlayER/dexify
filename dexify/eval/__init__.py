"""Evaluation suite: SR@1.0 obj, SR@1.0 full, SPIDER metrics and rollout recording."""

from .evaluator import EvalResult, evaluate_policy

__all__ = ["EvalResult", "evaluate_policy"]
