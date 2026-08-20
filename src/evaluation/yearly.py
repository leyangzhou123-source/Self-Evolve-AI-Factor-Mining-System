from __future__ import annotations

import pandas as pd

from src.evaluation.correlation import factor_correlation
from src.evaluation.ic_metrics import cross_sectional_ic_series, icir
from src.factors.compiler import FactorCompiler
from src.factors.evaluator import FactorEvaluator
from src.operators.registry import build_operator_registry


def _safe_float(value):
    if value is None or pd.isna(value):
        return None
    return float(value)


class YearlyRollingFactorEvaluator:
    def __init__(
        self,
        admit_ic_threshold: float = 0.01,
        reject_abs_ic_threshold: float = 0.005,
        corr_threshold: float = 0.75,
        duplicate_corr_threshold: float | None = None,
        operator_registry: dict | None = None,
    ):
        self.admit_ic_threshold = admit_ic_threshold
        self.reject_abs_ic_threshold = reject_abs_ic_threshold
        self.corr_threshold = corr_threshold
        self.duplicate_corr_threshold = duplicate_corr_threshold if duplicate_corr_threshold is not None else corr_threshold
        self.compiler = FactorCompiler(operator_registry or build_operator_registry())
        self.factor_evaluator = FactorEvaluator(self.compiler)

    def evaluate_expression(self, expression, context: dict) -> pd.DataFrame:
        signal = self.factor_evaluator.evaluate(expression, context)
        if isinstance(signal, pd.Series):
            return signal.to_frame()
        return signal

    def evaluate_batch(
        self,
        expressions,
        context: dict,
        library_signals: dict[str, pd.DataFrame] | None = None,
        batch_id: str | int | None = None,
    ) -> tuple[list[dict], list[dict]]:
        library_signals = library_signals or {}
        evaluated = [
            self.evaluate_factor(expression, context, library_signals=library_signals, batch_id=batch_id)
            for expression in expressions
        ]
        self._apply_duplicate_choice(evaluated)

        approved = []
        for result in evaluated:
            self._apply_yearly_decision(result)
            if result.get("evaluation_decision", {}).get("status") == "admitted_core":
                approved.append(result)
        return evaluated, approved

    def evaluate_factor(
        self,
        expression,
        context: dict,
        library_signals: dict[str, pd.DataFrame] | None = None,
        batch_id: str | int | None = None,
    ) -> dict:
        try:
            signal = self.evaluate_expression(expression, context)
        except Exception as error:
            return self._failed_factor_result(expression, error, batch_id=batch_id)

        future_returns = context["returns"].shift(-1)
        ic_series = cross_sectional_ic_series(signal, future_returns)
        test_ic = _safe_float(ic_series.mean())
        test_icir = _safe_float(icir(ic_series.dropna()))
        test_abs_ic = abs(test_ic) if test_ic is not None else None
        test_abs_icir = abs(test_icir) if test_icir is not None else None
        comparison_signals = {
            name: library_signal
            for name, library_signal in (library_signals or {}).items()
            if name != expression.name
        }
        max_corr = self._max_library_corr(signal, comparison_signals)

        return {
            "name": expression.name,
            "formula": expression.formula,
            "family": (expression.metadata or {}).get("family"),
            "source": (expression.metadata or {}).get("source"),
            "complexity_level": (expression.metadata or {}).get("complexity_level"),
            "rationale": (expression.metadata or {}).get("rationale"),
            "train_ic": None,
            "valid_ic": test_ic,
            "test_ic": test_ic,
            "year_ic": test_ic,
            "test_abs_ic": test_abs_ic,
            "test_icir": test_icir,
            "test_abs_icir": test_abs_icir,
            "max_corr": float(max_corr),
            "ic_series": ic_series,
            "signal": signal,
            "batch_results": [
                {
                    "batch_id": batch_id,
                    "year_ic": test_ic,
                    "valid_ic": test_ic,
                    "test_ic": test_ic,
                    "test_abs_ic": test_abs_ic,
                    "test_icir": test_icir,
                    "test_abs_icir": test_abs_icir,
                }
            ],
            "yearly_performance": [
                {
                    "batch_id": batch_id,
                    "ic": test_ic,
                    "abs_ic": test_abs_ic,
                    "icir": test_icir,
                    "abs_icir": test_abs_icir,
                }
            ],
            "strategy_interaction": {
                "window": "forward_2y",
                "objective": "maximize_absolute_ic",
                "candidate_add": {"abs_ic": test_abs_ic, "abs_icir": test_abs_icir},
                "delta": {},
                "decision": {},
            },
        }

    def _failed_factor_result(self, expression, error: Exception, batch_id: str | int | None = None) -> dict:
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
            "year_ic": None,
            "test_abs_ic": None,
            "test_icir": None,
            "test_abs_icir": None,
            "max_corr": 0.0,
            "ic_series": pd.Series(dtype=float),
            "signal": pd.DataFrame(),
            "batch_results": [],
            "yearly_performance": [{"batch_id": batch_id, "ic": None, "abs_ic": None, "icir": None, "abs_icir": None}],
            "evaluation_error": {
                "error_type": type(error).__name__,
                "message": str(error),
            },
        }

    def _max_library_corr(self, signal: pd.DataFrame, library_signals: dict[str, pd.DataFrame]) -> float:
        correlations = []
        for library_signal in library_signals.values():
            corr = factor_correlation(signal, library_signal.reindex(signal.index))
            if corr is not None and not pd.isna(corr):
                correlations.append(abs(corr))
        return max(correlations, default=0.0)

    def _apply_duplicate_choice(self, evaluated: list[dict]) -> None:
        ranked = sorted(
            evaluated,
            key=lambda item: (
                item.get("test_abs_ic") if item.get("test_abs_ic") is not None else float("-inf"),
                item.get("test_abs_icir") if item.get("test_abs_icir") is not None else float("-inf"),
            ),
            reverse=True,
        )
        kept = []
        for result in ranked:
            if result.get("evaluation_error"):
                result["duplicate_check"] = {"status": "skipped", "reason": "evaluation_error"}
                continue
            duplicate_of = None
            max_batch_corr = 0.0
            for kept_result in kept:
                corr = factor_correlation(result["signal"], kept_result["signal"])
                if corr is None or pd.isna(corr):
                    continue
                abs_corr = abs(corr)
                max_batch_corr = max(max_batch_corr, abs_corr)
                if abs_corr >= self.duplicate_corr_threshold:
                    duplicate_of = kept_result["name"]
                    break
            result["duplicate_check"] = {
                "status": "duplicate" if duplicate_of else "unique",
                "duplicate_of": duplicate_of,
                "max_batch_corr": max_batch_corr,
                "duplicate_corr_threshold": self.duplicate_corr_threshold,
            }
            if duplicate_of is None:
                kept.append(result)

    def _apply_yearly_decision(self, result: dict) -> None:
        test_ic = result.get("test_ic")
        test_abs_ic = result.get("test_abs_ic")
        test_abs_icir = result.get("test_abs_icir")
        max_corr = result.get("max_corr")
        duplicate_check = result.get("duplicate_check") or {}
        core = test_abs_ic is not None and test_abs_ic > self.admit_ic_threshold
        watch = test_abs_ic is not None and test_abs_ic >= self.reject_abs_ic_threshold

        if core:
            status = "admitted_core"
            reason = "forward_2y_abs_ic_above_core_threshold"
        elif watch:
            status = "watchlist"
            reason = "forward_2y_abs_ic_between_reject_and_core_threshold"
        else:
            status = "rejected"
            reason = self._rejection_reason(result)

        result["status"] = status
        if status == "rejected":
            result["rejection_reason"] = reason
        result["evaluation_decision"] = {"status": status, "tier": status, "reason": reason}
        result["stage_results"] = self._stage_results(result, status, reason)
        result["robustness_oos"] = {
            "status": "yearly_test_only",
            "period_results": result.get("batch_results", []),
            "positive_valid_ratio": 1.0 if test_ic is not None and test_ic > 0 else 0.0,
            "oos_result": {
                "test_ic": test_ic,
                "test_abs_ic": test_abs_ic,
                "test_abs_icir": test_abs_icir,
                "oos_status": "pass" if test_abs_ic is not None and test_abs_ic >= self.reject_abs_ic_threshold else "fail",
            },
            "failure_modes": [] if status != "rejected" else [reason],
        }
        strategy = result.get("strategy_interaction")
        if isinstance(strategy, dict):
            strategy["decision"] = {
                "status": "ic_accepted" if status == "admitted_core" else status,
                "library_action": "eligible_for_admission" if status == "admitted_core" else status,
                "reason": reason,
            }

    def _rejection_reason(self, result: dict) -> str:
        if result.get("evaluation_error"):
            return "formula_evaluation_error"
        duplicate_check = result.get("duplicate_check") or {}
        if result.get("test_abs_ic") is None:
            return "missing_forward_2y_abs_ic"
        if result["test_abs_ic"] < self.reject_abs_ic_threshold:
            return "forward_2y_abs_ic_below_reject_threshold"
        return "below_core_abs_ic_threshold"

    def _stage_results(self, result: dict, status: str, reason: str) -> dict:
        test_ic = result.get("test_ic")
        test_abs_ic = result.get("test_abs_ic")
        test_abs_icir = result.get("test_abs_icir")
        max_corr = result.get("max_corr")
        duplicate_check = result.get("duplicate_check") or {}
        return {
            "stage_1_forward_2y_abs_ic_screening": {
                "status": "pass" if test_abs_ic is not None and test_abs_ic >= self.reject_abs_ic_threshold else "fail",
                "metrics": {
                    "test_ic": test_ic,
                    "test_abs_ic": test_abs_ic,
                    "test_abs_icir": test_abs_icir,
                    "reject_abs_ic_threshold": self.reject_abs_ic_threshold,
                    "core_abs_ic_threshold": self.admit_ic_threshold,
                },
                "decision": "continue" if test_abs_ic is not None and test_abs_ic >= self.reject_abs_ic_threshold else "reject",
            },
            "stage_2_correlation_check": {
                "status": "recorded",
                "metrics": {"max_corr": max_corr, "corr_threshold": self.corr_threshold},
                "decision": "record_only",
            },
            "stage_3_batch_deduplication": {
                "status": "recorded",
                "metrics": duplicate_check,
                "decision": "record_only",
            },
            "stage_4_forward_2y_lifecycle_decision": {
                "status": "pass" if status in {"admitted_core", "watchlist"} else "fail",
                "metrics": {"test_ic": test_ic, "test_abs_ic": test_abs_ic, "test_abs_icir": test_abs_icir},
                "decision": status,
                "reason": reason,
            },
        }
