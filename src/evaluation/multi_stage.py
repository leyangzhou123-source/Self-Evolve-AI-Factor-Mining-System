from __future__ import annotations

import math

import pandas as pd

from src.evaluation.correlation import factor_correlation
from src.evaluation.factor_evaluator import BatchFactorEvaluator


class MultiStageFactorEvaluator:
    def __init__(
        self,
        train_ic_threshold: float,
        valid_ic_threshold: float,
        corr_threshold: float,
        batch_corr_threshold: float | None = None,
        operator_registry: dict | None = None,
    ):
        self.train_ic_threshold = train_ic_threshold
        self.valid_ic_threshold = valid_ic_threshold
        self.corr_threshold = corr_threshold
        self.batch_corr_threshold = batch_corr_threshold if batch_corr_threshold is not None else corr_threshold
        self.factor_evaluator = BatchFactorEvaluator(operator_registry=operator_registry)

    def evaluate_batch(
        self,
        expressions,
        context: dict,
        library_signals: dict[str, pd.DataFrame] | None = None,
    ) -> tuple[list[dict], list[dict]]:
        library_signals = library_signals or {}
        evaluated = [
            self.factor_evaluator.evaluate_factor(expression, context, library_signals)
            for expression in expressions
        ]

        for result in evaluated:
            result["stage_results"] = {
                "stage_1_fast_ic_screening": self._stage_1_fast_ic(result),
            }
            result["stage_results"]["stage_2_correlation_check"] = self._stage_2_library_corr(result)

        self._apply_batch_dedup(evaluated)

        approved_for_library = []
        for result in evaluated:
            result["stage_results"]["stage_4_full_validation"] = self._stage_4_full_validation(result)
            result["robustness_oos"] = self._robustness_oos(result)
            result["evaluation_decision"] = self._evaluation_decision(result)
            if result["evaluation_decision"]["status"] == "admitted_core":
                approved_for_library.append(result)

        return evaluated, approved_for_library

    def _stage_1_fast_ic(self, result: dict) -> dict:
        train_ic = result.get("train_ic")
        valid_ic = result.get("valid_ic")
        passed = (
            train_ic is not None
            and valid_ic is not None
            and train_ic >= self.train_ic_threshold
            and valid_ic >= self.valid_ic_threshold
        )
        return {
            "status": "pass" if passed else "fail",
            "metrics": {
                "train_ic": train_ic,
                "valid_ic": valid_ic,
                "train_ic_threshold": self.train_ic_threshold,
                "valid_ic_threshold": self.valid_ic_threshold,
            },
            "decision": "continue" if passed else "reject",
        }

    def _stage_2_library_corr(self, result: dict) -> dict:
        if result["stage_results"]["stage_1_fast_ic_screening"]["status"] != "pass":
            return {
                "status": "skipped",
                "reason": "failed_fast_ic_screening",
                "decision": "skip",
            }

        max_corr = result.get("max_corr")
        passed = max_corr is not None and max_corr < self.corr_threshold
        return {
            "status": "pass" if passed else "fail",
            "metrics": {
                "max_corr": max_corr,
                "corr_threshold": self.corr_threshold,
            },
            "decision": "continue" if passed else "reject",
        }

    def _apply_batch_dedup(self, evaluated: list[dict]) -> None:
        candidates = [
            result
            for result in evaluated
            if result["stage_results"]["stage_2_correlation_check"]["status"] == "pass"
        ]
        candidates = sorted(
            candidates,
            key=lambda item: item.get("valid_ic") if item.get("valid_ic") is not None else float("-inf"),
            reverse=True,
        )
        kept = []

        for result in candidates:
            duplicate_of = None
            max_batch_corr = 0.0
            for kept_result in kept:
                corr = factor_correlation(result["signal"], kept_result["signal"])
                if corr is None or math.isnan(corr):
                    continue
                abs_corr = abs(corr)
                max_batch_corr = max(max_batch_corr, abs_corr)
                if abs_corr >= self.batch_corr_threshold:
                    duplicate_of = kept_result["name"]
                    break

            if duplicate_of is None:
                kept.append(result)
                result["stage_results"]["stage_3_batch_deduplication"] = {
                    "status": "pass",
                    "metrics": {
                        "max_batch_corr": max_batch_corr,
                        "batch_corr_threshold": self.batch_corr_threshold,
                        "duplicate_of": None,
                    },
                    "decision": "continue",
                }
            else:
                result["stage_results"]["stage_3_batch_deduplication"] = {
                    "status": "fail",
                    "metrics": {
                        "max_batch_corr": max_batch_corr,
                        "batch_corr_threshold": self.batch_corr_threshold,
                        "duplicate_of": duplicate_of,
                    },
                    "decision": "reject",
                }

        for result in evaluated:
            if "stage_3_batch_deduplication" not in result["stage_results"]:
                result["stage_results"]["stage_3_batch_deduplication"] = {
                    "status": "skipped",
                    "reason": "failed_prior_stage",
                    "decision": "skip",
                }

    def _stage_4_full_validation(self, result: dict) -> dict:
        if result["stage_results"]["stage_3_batch_deduplication"]["status"] != "pass":
            return {
                "status": "skipped",
                "reason": "failed_prior_stage",
                "decision": "skip",
            }

        batch_results = result.get("batch_results", [])
        valid_values = [
            item.get("valid_ic")
            for item in batch_results
            if item.get("valid_ic") is not None
        ]
        win_rate = None
        if valid_values:
            win_rate = sum(1 for value in valid_values if value > 0) / len(valid_values)

        return {
            "status": "pass",
            "metrics": {
                "train_ic": result.get("train_ic"),
                "valid_ic": result.get("valid_ic"),
                "test_ic": result.get("test_ic"),
                "validation_win_rate": win_rate,
            },
            "decision": "candidate_passed_full_validation",
        }

    def _robustness_oos(self, result: dict) -> dict:
        batch_results = result.get("batch_results", [])
        valid_values = [
            item.get("valid_ic")
            for item in batch_results
            if item.get("valid_ic") is not None
        ]
        positive_valid_ratio = None
        if valid_values:
            positive_valid_ratio = sum(1 for value in valid_values if value > 0) / len(valid_values)

        test_ic = result.get("test_ic")
        if test_ic is None:
            oos_status = "not_available"
        elif test_ic >= 0:
            oos_status = "pass"
        else:
            oos_status = "fail"

        robustness_status = "not_available"
        if positive_valid_ratio is not None:
            robustness_status = "pass" if positive_valid_ratio >= 0.5 else "fail"

        return {
            "status": robustness_status,
            "period_results": batch_results,
            "positive_valid_ratio": positive_valid_ratio,
            "oos_result": {
                "test_ic": test_ic,
                "oos_status": oos_status,
            },
            "failure_modes": self._failure_modes(result, robustness_status, oos_status),
        }

    def _evaluation_decision(self, result: dict) -> dict:
        full_validation = result["stage_results"]["stage_4_full_validation"]
        robustness = result.get("robustness_oos") or {}
        oos_result = robustness.get("oos_result") or {}

        if full_validation["status"] != "pass":
            return {
                "status": "rejected",
                "tier": "rejected",
                "reason": self._first_failed_stage(result),
            }

        if robustness.get("status") == "pass" and oos_result.get("oos_status") == "pass":
            return {
                "status": "admitted_core",
                "tier": "admitted_core",
                "reason": "passed_validation_robustness_and_oos",
            }

        return {
            "status": "watchlist",
            "tier": "watchlist",
            "reason": "passed_validation_but_failed_core_robustness_or_oos",
        }

    def _first_failed_stage(self, result: dict) -> str:
        for name, stage in result.get("stage_results", {}).items():
            if stage.get("status") == "fail":
                return name
        return "not_approved"

    def _failure_modes(self, result: dict, robustness_status: str, oos_status: str) -> list[str]:
        modes = []
        first_failed = self._first_failed_stage(result)
        if first_failed != "not_approved":
            modes.append(first_failed)
        if robustness_status == "fail":
            modes.append("weak_subperiod_robustness")
        if oos_status == "fail":
            modes.append("negative_oos_ic")
        return modes
