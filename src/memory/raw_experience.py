from __future__ import annotations

from datetime import datetime, timezone

from src.memory.baseline_memory import _extract_components, _extract_fields, _extract_operators, _infer_region_name
from src.memory.store import MemoryStore


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_generation_history(
    memory_dir,
    batch_id: str | int | None,
    generation_mode: str,
    candidates: list[dict],
    priors: dict | None = None,
    max_complexity: int | None = None,
) -> list[dict]:
    timestamp = utc_now()
    priors = priors or {}
    records = [
        {
            "generation_id": f"{timestamp[:10]}_batch_{batch_id}_{index:03d}",
            "run_id": f"{timestamp[:10]}_batch_{batch_id}",
            "updated_at_utc": timestamp,
            "batch_id": batch_id,
            "generation_mode": generation_mode,
            "candidate": {
                "name": item.get("name"),
                "formula": item.get("formula"),
                "family": item.get("family") or _infer_region_name(item.get("formula", "")),
                "source": item.get("source", generation_mode),
                "complexity_level": item.get("complexity_level"),
                "rationale": item.get("rationale"),
                "operators": _extract_operators(item.get("formula", "")),
                "fields": _extract_fields(item.get("formula", "")),
                "components": _extract_components(item.get("formula", "")),
            },
            "generation_context": {
                "max_complexity": max_complexity,
                "successful_patterns_seen": len(priors.get("successful_patterns", [])),
                "successful_components_seen": len(priors.get("successful_components", [])),
                "forbidden_regions_seen": len(priors.get("forbidden_regions", [])),
                "factor_library_seen": len(priors.get("factor_library", [])),
                "validation_trajectories_seen": len(priors.get("validation_trajectories", [])),
            },
        }
        for index, item in enumerate(candidates, start=1)
    ]
    MemoryStore(memory_dir).append_json("generation_history.json", records)
    return records


def build_validation_trajectories(
    candidate_logs: list[dict],
    config: dict | None = None,
    batch_id: str | int | None = None,
    library_updates_by_name: dict[str, dict] | None = None,
    ai_suggestions_by_name: dict[str, dict] | None = None,
) -> list[dict]:
    timestamp = utc_now()
    config = config or {}
    library_updates_by_name = library_updates_by_name or {}
    ai_suggestions_by_name = ai_suggestions_by_name or {}
    trajectories = []

    sorted_logs = sorted(candidate_logs, key=_strategy_priority_key, reverse=True)
    for index, item in enumerate(sorted_logs, start=1):
        train_ic = item.get("train_ic")
        valid_ic = item.get("valid_ic")
        test_ic = item.get("test_ic")
        year_ic = item.get("year_ic")
        max_corr = item.get("max_corr")
        rejection_reason = item.get("rejection_reason")
        library_update = library_updates_by_name.get(item["name"], {"action": "discarded", "reason": rejection_reason or "not_admitted"})

        stage_results = item.get("stage_results") or _fallback_stage_results(item, config)
        robustness_oos = item.get("robustness_oos") or _fallback_robustness_oos(item)
        is_core = item["status"] in {"admitted", "admitted_core", "conditional_core"}
        is_watchlist = item["status"] in {"watchlist", "regime_watchlist"}

        trajectories.append(
            {
                "trajectory_id": f"traj_{timestamp[:10]}_batch_{batch_id}_{index:03d}",
                "run_id": f"{timestamp[:10]}_batch_{batch_id}",
                "updated_at_utc": timestamp,
                "batch_id": batch_id,
                "candidate": {
                    "name": item["name"],
                    "formula": item["formula"],
                    "family": item.get("family") or _infer_region_name(item["formula"]),
                    "operators": item.get("operators") or _extract_operators(item["formula"]),
                    "fields": item.get("fields") or _extract_fields(item["formula"]),
                    "components": item.get("components") or _extract_components(item["formula"]),
                    "complexity_level": item.get("complexity_level"),
                    "source": item.get("source"),
                },
                "stage_results": stage_results,
                "robustness_oos": robustness_oos,
                "strategy_interaction": item.get("strategy_interaction"),
                "strategy_objective": _strategy_objective_summary(item),
                "yearly_objective": {
                    "objective": "maximize_forward_2y_absolute_ic",
                    "year_ic": year_ic if year_ic is not None else test_ic,
                    "test_abs_ic": item.get("test_abs_ic"),
                    "test_icir": item.get("test_icir"),
                    "test_abs_icir": item.get("test_abs_icir"),
                    "max_corr": max_corr,
                },
                "evaluation_error": item.get("evaluation_error"),
                "replacement_decision": library_update,
                "final_decision": {
                    "status": item["status"],
                    "library_action": library_update.get("action", "discarded"),
                    "forbidden_region_created": not is_core and not is_watchlist,
                    "successful_pattern_created": is_core,
                    "successful_components_created": is_core and bool(item.get("components")),
                },
                "deterministic_hint": item.get("hint"),
                "ai_suggestions": ai_suggestions_by_name.get(item["name"]),
            }
        )

    return trajectories


def _strategy_priority_key(item: dict) -> tuple:
    test_ic = item.get("test_ic")
    test_abs_ic = item.get("test_abs_ic")
    test_abs_icir = item.get("test_abs_icir")
    valid_ic = item.get("valid_ic")
    year_ic = item.get("year_ic")
    return (
        test_abs_ic if test_abs_ic is not None else (abs(test_ic) if test_ic is not None else float("-inf")),
        test_abs_icir if test_abs_icir is not None else float("-inf"),
        abs(year_ic) if year_ic is not None else float("-inf"),
        abs(valid_ic) if valid_ic is not None else float("-inf"),
    )


def _strategy_objective_summary(item: dict) -> dict:
    strategy = item.get("strategy_interaction") or {}
    candidate_add = strategy.get("candidate_add") if isinstance(strategy, dict) else {}
    delta = strategy.get("delta") if isinstance(strategy, dict) else {}
    decision = strategy.get("decision") if isinstance(strategy, dict) else {}
    return {
        "objective": strategy.get("objective") if isinstance(strategy, dict) else None,
        "candidate_abs_ic": candidate_add.get("abs_ic") if isinstance(candidate_add, dict) else None,
        "candidate_abs_icir": candidate_add.get("abs_icir") if isinstance(candidate_add, dict) else None,
        "decision_status": decision.get("status") if isinstance(decision, dict) else None,
        "decision_reason": decision.get("reason") if isinstance(decision, dict) else None,
    }


def append_replacement_history(memory_dir, batch_id: str | int | None, replacement_events: list[dict]) -> list[dict]:
    timestamp = utc_now()
    records = []
    for index, event in enumerate(replacement_events, start=1):
        old = event.get("old", {})
        new = event.get("new", {})
        records.append(
            {
                "replacement_id": f"replace_{timestamp[:10]}_batch_{batch_id}_{index:03d}",
                "run_id": f"{timestamp[:10]}_batch_{batch_id}",
                "updated_at_utc": timestamp,
                "batch_id": batch_id,
                "action": "replace",
                "old_factor": _factor_summary(old),
                "new_factor": _factor_summary(new),
                "reason": event.get("reason") or "candidate_valid_ic_improved_and_corr_not_worse",
            }
        )
    MemoryStore(memory_dir).append_json("replacement_history.json", records)
    return records


def _factor_summary(factor: dict) -> dict:
    return {
        "factor_id": factor.get("factor_id"),
        "name": factor.get("name"),
        "formula": factor.get("formula"),
        "valid_ic": factor.get("valid_ic"),
        "max_corr": factor.get("max_corr"),
    }


def _pass_fail(condition: bool) -> str:
    return "pass" if condition else "fail"


def _stage_status(previous_passed: bool, condition: bool) -> str:
    if not previous_passed:
        return "skipped"
    return _pass_fail(condition)


def _oos_status(item: dict) -> str:
    if item.get("test_ic") is None:
        return "not_available"
    return "pass" if item.get("test_ic") >= 0 else "fail"


def _fallback_stage_results(item: dict, config: dict) -> dict:
    train_ic = item.get("train_ic")
    valid_ic = item.get("valid_ic")
    max_corr = item.get("max_corr")
    stage_1_status = _pass_fail(
        train_ic is not None
        and valid_ic is not None
        and train_ic >= config.get("train_ic_threshold", 0.0)
        and valid_ic >= config.get("valid_ic_threshold", 0.0)
    )
    stage_2_status = _stage_status(stage_1_status == "pass", max_corr is not None and max_corr < config.get("corr_threshold", 1.0))
    stage_3_status = _stage_status(stage_2_status == "pass", True)
    stage_4_status = _stage_status(
        stage_3_status == "pass",
        item["status"] in {"admitted", "admitted_core", "conditional_core", "watchlist", "regime_watchlist"},
    )
    return {
        "stage_1_fast_ic_screening": {
            "status": stage_1_status,
            "metrics": {
                "train_ic": train_ic,
                "valid_ic": valid_ic,
                "train_ic_threshold": config.get("train_ic_threshold"),
                "valid_ic_threshold": config.get("valid_ic_threshold"),
            },
            "decision": "continue" if stage_1_status == "pass" else "reject",
        },
        "stage_2_correlation_check": {
            "status": stage_2_status,
            "metrics": {
                "max_corr": max_corr,
                "corr_threshold": config.get("corr_threshold"),
            },
            "decision": "continue" if stage_2_status == "pass" else "reject_or_skip",
        },
        "stage_3_batch_deduplication": {
            "status": stage_3_status,
            "metrics": {
                "duplicate_of": None,
                "max_batch_corr": None,
            },
            "decision": "continue" if stage_3_status == "pass" else "skip",
        },
        "stage_4_full_validation": {
            "status": stage_4_status,
            "metrics": {
                "train_ic": train_ic,
                "valid_ic": valid_ic,
                "test_ic": item.get("test_ic"),
            },
            "decision": "candidate_approved" if stage_4_status == "pass" else "reject_or_skip",
        },
    }


def _fallback_robustness_oos(item: dict) -> dict:
    rejection_reason = item.get("rejection_reason")
    return {
        "status": _oos_status(item),
        "batch_results": item.get("batch_results", []),
        "oos_result": {
            "test_ic": item.get("test_ic"),
            "oos_status": "available" if item.get("test_ic") is not None else "not_available",
        },
        "failure_modes": [rejection_reason] if rejection_reason else [],
    }
