import math

import pandas as pd

from src.evaluation.batches import build_yearly_batches
from src.evaluation.correlation import factor_correlation
from src.evaluation.ic_metrics import cross_sectional_ic_series
from src.factors.compiler import FactorCompiler
from src.factors.evaluator import FactorEvaluator
from src.operators.registry import build_operator_registry


def _safe_float(value):
    if value is None or pd.isna(value):
        return None
    return float(value)


class BatchFactorEvaluator:
    def __init__(self, operator_registry: dict | None = None):
        self.compiler = FactorCompiler(operator_registry or build_operator_registry())
        self.evaluator = FactorEvaluator(self.compiler)

    def evaluate_expression(self, expression, context: dict) -> pd.DataFrame:
        signal = self.evaluator.evaluate(expression, context)
        if isinstance(signal, pd.Series):
            return signal.to_frame()
        return signal

    def _failed_factor_result(self, expression, error: Exception) -> dict:
        return {
            "name": expression.name,
            "formula": expression.formula,
            "family": (expression.metadata or {}).get("family"),
            "source": (expression.metadata or {}).get("source"),
            "complexity_level": (expression.metadata or {}).get("complexity_level"),
            "rationale": (expression.metadata or {}).get("rationale"),
            "train_ic": None,
            "valid_ic": None,
            "test_ic": None,
            "max_corr": 0.0,
            "ic_series": pd.Series(dtype=float),
            "batch_results": [],
            "evaluation_error": {
                "error_type": type(error).__name__,
                "message": str(error),
            },
        }

    def evaluate_factor(self, expression, context: dict, library_signals: dict[str, pd.DataFrame] | None = None) -> dict:
        try:
            signal = self.evaluate_expression(expression, context)
        except Exception as error:
            return self._failed_factor_result(expression, error)

        future_returns = context["returns"].shift(-1)
        ic_series = cross_sectional_ic_series(signal, future_returns)
        batches = build_yearly_batches(ic_series.index)

        batch_results = []
        max_corr = 0.0
        library_signals = library_signals or {}

        for batch in batches:
            train_ic = ic_series.reindex(batch["train_dates"]).mean()
            valid_ic = ic_series.reindex(batch["valid_dates"]).mean()
            test_ic = ic_series.reindex(batch["test_dates"]).mean()
            batch_results.append(
                {
                    "batch_id": batch["batch_id"],
                    "train_ic": _safe_float(train_ic),
                    "valid_ic": _safe_float(valid_ic),
                    "test_ic": _safe_float(test_ic),
                }
            )

        if library_signals:
            valid_dates = batches[-1]["valid_dates"] if batches else signal.index
            candidate_valid = signal.reindex(valid_dates)
            correlations = [
                factor_correlation(candidate_valid, library_signal.reindex(valid_dates))
                for library_signal in library_signals.values()
            ]
            correlations = [abs(value) for value in correlations if value is not None and not math.isnan(value)]
            max_corr = max(correlations, default=0.0)

        latest = batch_results[-1] if batch_results else {"train_ic": None, "valid_ic": None, "test_ic": None}
        return {
            "name": expression.name,
            "formula": expression.formula,
            "family": (expression.metadata or {}).get("family"),
            "source": (expression.metadata or {}).get("source"),
            "complexity_level": (expression.metadata or {}).get("complexity_level"),
            "rationale": (expression.metadata or {}).get("rationale"),
            "train_ic": latest["train_ic"],
            "valid_ic": latest["valid_ic"],
            "test_ic": latest["test_ic"],
            "max_corr": float(max_corr),
            "ic_series": ic_series,
            "signal": signal,
            "batch_results": batch_results,
        }

    def evaluate_many(self, expressions, context: dict, library_signals: dict[str, pd.DataFrame] | None = None) -> list[dict]:
        results = []
        cached_library_signals = dict(library_signals or {})

        for expression in expressions:
            result = self.evaluate_factor(expression, context, cached_library_signals)
            results.append(result)
            cached_library_signals[expression.name] = result["signal"]
        return results
