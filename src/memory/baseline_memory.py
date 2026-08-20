from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
import re

from src.evaluation.correlation import factor_correlation


FIELD_NAMES = ["open", "high", "low", "close", "returns", "volume", "dollar_volume", "vwap", "amt"]
OPERATOR_PATTERN = re.compile(r"\b([A-Z][A-Za-z0-9_]*)\s*\(")


def build_candidate_logs(evaluated: list[dict], approved: list[dict]) -> list[dict]:
    approved_names = {factor["name"] for factor in approved}
    logs = []

    for candidate in evaluated:
        train_ic = candidate.get("train_ic")
        valid_ic = candidate.get("valid_ic")
        test_ic = candidate.get("test_ic")
        test_abs_ic = candidate.get("test_abs_ic")
        test_icir = candidate.get("test_icir")
        test_abs_icir = candidate.get("test_abs_icir")
        year_ic = candidate.get("year_ic")
        max_corr = candidate.get("max_corr")

        evaluation_status = (candidate.get("evaluation_decision") or {}).get("status")
        candidate_status = candidate.get("status")
        if candidate_status in {"conditional_core", "regime_watchlist", "rejected", "watchlist", "admitted_core"}:
            status = candidate_status
        elif candidate["name"] in approved_names:
            status = "admitted_core"
        elif evaluation_status in {"conditional_core", "regime_watchlist", "watchlist"}:
            status = evaluation_status
        else:
            status = "rejected"
        rejection_reason = candidate.get("rejection_reason")
        if status == "rejected":
            if rejection_reason:
                pass
            elif candidate.get("evaluation_error"):
                rejection_reason = "formula_evaluation_error"
            elif evaluation_status == "admitted_core":
                rejection_reason = "not_admitted_by_library_update"
            elif test_abs_ic is None or test_abs_ic < 0.005:
                rejection_reason = "forward_2y_abs_ic_below_reject_threshold"
            else:
                rejection_reason = "below_threshold"
        elif status in {"watchlist", "regime_watchlist", "conditional_core"}:
            rejection_reason = (candidate.get("evaluation_decision") or {}).get("reason") or "watchlist_not_core"

        logs.append(
            {
                "name": candidate["name"],
                "formula": candidate["formula"],
                "family": candidate.get("family") or _infer_region_name(candidate["formula"]),
                "source": candidate.get("source"),
                "complexity_level": candidate.get("complexity_level"),
                "rationale": candidate.get("rationale"),
                "operators": _extract_operators(candidate["formula"]),
                "fields": _extract_fields(candidate["formula"]),
                "components": _extract_components(candidate["formula"]),
                "train_ic": train_ic,
                "valid_ic": valid_ic,
                "test_ic": test_ic,
                "test_abs_ic": test_abs_ic,
                "test_icir": test_icir,
                "test_abs_icir": test_abs_icir,
                "year_ic": year_ic,
                "max_corr": max_corr,
                "status": status,
                "tier": status,
                "rejection_reason": rejection_reason,
                "stage_results": candidate.get("stage_results"),
                "robustness_oos": candidate.get("robustness_oos"),
                "strategy_interaction": candidate.get("strategy_interaction"),
                "evaluation_decision": candidate.get("evaluation_decision"),
                "evaluation_error": candidate.get("evaluation_error"),
                "hint": _trajectory_hint(
                    {
                        "name": candidate["name"],
                        "formula": candidate["formula"],
                        "status": status,
                        "rejection_reason": rejection_reason,
                        "max_corr": max_corr,
                        "valid_ic": valid_ic,
                        "year_ic": year_ic,
                    }
                ),
            }
        )

    return logs


def build_validation_trajectories(candidate_logs: list[dict], batch_id: str | int | None = None) -> list[dict]:
    updated_at = datetime.now(timezone.utc).isoformat()
    trajectories = []

    for item in candidate_logs:
        trajectories.append(
            {
                "run_id": f"{updated_at[:10]}_batch_{batch_id}" if batch_id is not None else updated_at[:10],
                "updated_at_utc": updated_at,
                "batch_id": batch_id,
                "name": item["name"],
                "formula": item["formula"],
                "status": item["status"],
                "rejection_reason": item.get("rejection_reason"),
                "metrics": {
                    "train_ic": item.get("train_ic"),
                    "valid_ic": item.get("valid_ic"),
                    "test_ic": item.get("test_ic"),
                    "max_corr": item.get("max_corr"),
                },
                "hint": _trajectory_hint(item),
            }
        )

    return trajectories


def build_compact_memory(candidate_logs: list[dict], library_records: list[dict], config: dict | None = None) -> dict[str, object]:
    admitted = [item for item in candidate_logs if item["status"] in {"admitted", "admitted_core", "conditional_core"}]
    watchlist = [item for item in candidate_logs if item["status"] in {"watchlist", "regime_watchlist"}]
    rejected = [item for item in candidate_logs if item["status"] == "rejected"]
    config = config or {}

    best_admitted = sorted(
        admitted,
        key=lambda item: _abs_ic_for_memory(item),
        reverse=True,
    )
    worst_rejected = sorted(
        rejected,
        key=lambda item: (
            _abs_ic_for_memory(item),
            -(item.get("max_corr") if item.get("max_corr") is not None else 999.0),
        ),
    )

    persistent_high_ic = _persistent_high_ic_records(library_records)
    successful_patterns = build_successful_patterns(_dedupe_by_formula(best_admitted + persistent_high_ic))

    weak_yearly = [
        item
        for item in candidate_logs
        if item.get("year_ic") is not None and item.get("year_ic") < 0
    ]
    persistent_low_ic = _persistent_low_ic_records(library_records)
    forbidden_source = _dedupe_by_formula(worst_rejected + weak_yearly + persistent_low_ic)
    forbidden_regions = build_forbidden_family_regions(forbidden_source)
    successful_components = build_successful_components(best_admitted)
    correlation_clusters = build_correlation_clusters(library_records, corr_threshold=config.get("corr_threshold") or 0.85)
    operator_stats = build_operator_stats(candidate_logs)
    family_stats = build_family_stats(candidate_logs)

    strategic_insights = []
    if best_admitted:
        top = best_admitted[0]
        strategic_insights.append(
            {
                "topic": "best_factor_family",
                "insight": f"Best current baseline is {top['name']} with validation IC {top['valid_ic']:.4f}.",
            }
        )

    momentum_hits = [item for item in admitted if "momentum" in item["name"]]
    if momentum_hits:
        strategic_insights.append(
            {
                "topic": "momentum_signal",
                "insight": f"Momentum family has {len(momentum_hits)} admitted factors and is currently the strongest simple theme.",
            }
        )

    crowded = sorted(
        admitted,
        key=lambda item: item.get("max_corr") if item.get("max_corr") is not None else float("-inf"),
        reverse=True,
    )
    if crowded:
        top_crowded = crowded[0]
        strategic_insights.append(
            {
                "topic": "crowding_risk",
                "insight": f"Most crowded admitted factor is {top_crowded['name']} with max correlation {top_crowded['max_corr']:.4f}.",
            }
        )

    admitted_core_count = sum(1 for item in candidate_logs if item.get("status") in {"admitted", "admitted_core"})
    conditional_core_count = sum(1 for item in candidate_logs if item.get("status") == "conditional_core")
    standard_watchlist_count = sum(1 for item in candidate_logs if item.get("status") == "watchlist")
    regime_watchlist_count = sum(1 for item in candidate_logs if item.get("status") == "regime_watchlist")

    mining_state = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_candidates": len(candidate_logs),
        "n_admitted": len(admitted),
        "n_admitted_core": admitted_core_count,
        "n_conditional_core": conditional_core_count,
        "n_watchlist": standard_watchlist_count,
        "n_regime_watchlist": regime_watchlist_count,
        "n_rejected": len(rejected),
        "library_size": len(library_records),
        "train_ic_threshold": config.get("train_ic_threshold"),
        "valid_ic_threshold": config.get("valid_ic_threshold"),
        "corr_threshold": config.get("corr_threshold"),
        "best_factor": best_admitted[0]["name"] if best_admitted else None,
        "current_complexity_level": _current_complexity_level(len(library_records), len(candidate_logs)),
        "top_operator": _top_stat_key(operator_stats),
        "top_family": _top_stat_key(family_stats),
        "writer": "deterministic",
    }

    return {
        "successful_patterns": successful_patterns,
        "successful_components": successful_components,
        "forbidden_regions": forbidden_regions,
        "correlation_clusters": correlation_clusters,
        "operator_stats": operator_stats,
        "family_stats": family_stats,
        "strategic_insights": strategic_insights,
        "mining_state": mining_state,
    }


def build_operator_stats(candidate_logs: list[dict]) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for item in candidate_logs:
        for operator in item.get("operators") or _extract_operators(item["formula"]):
            record = stats.setdefault(operator, _empty_stats_record("operator", operator))
            _accumulate_stats(record, item)
    return {key: _finalize_stats(record) for key, record in sorted(stats.items())}


def _abs_ic_for_memory(item: dict) -> float:
    if item.get("test_abs_ic") is not None:
        return item["test_abs_ic"]
    if item.get("test_ic") is not None:
        return abs(item["test_ic"])
    if item.get("year_ic") is not None:
        return abs(item["year_ic"])
    if item.get("valid_ic") is not None:
        return abs(item["valid_ic"])
    return float("-inf")


def build_family_stats(candidate_logs: list[dict]) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for item in candidate_logs:
        family = item.get("family") or _infer_region_name(item["formula"])
        record = stats.setdefault(family, _empty_stats_record("family", family))
        _accumulate_stats(record, item)
    return {key: _finalize_stats(record) for key, record in sorted(stats.items())}


def _empty_stats_record(kind: str, name: str) -> dict:
    return {
        kind: name,
        "n_used": 0,
        "n_admitted": 0,
        "n_watchlist": 0,
        "n_rejected": 0,
        "_valid_ic_values": [],
        "_train_ic_values": [],
        "_max_corr_values": [],
        "writer": "deterministic",
    }


def _accumulate_stats(record: dict, item: dict) -> None:
    record["n_used"] += 1
    if item.get("status") in {"admitted", "admitted_core", "conditional_core"}:
        record["n_admitted"] += 1
    elif item.get("status") in {"watchlist", "regime_watchlist"}:
        record["n_watchlist"] += 1
    else:
        record["n_rejected"] += 1
    if item.get("valid_ic") is not None:
        record["_valid_ic_values"].append(item["valid_ic"])
    if item.get("train_ic") is not None:
        record["_train_ic_values"].append(item["train_ic"])
    if item.get("max_corr") is not None:
        record["_max_corr_values"].append(item["max_corr"])


def _finalize_stats(record: dict) -> dict:
    n_used = record["n_used"]
    admission_rate = record["n_admitted"] / n_used if n_used else 0.0
    finalized = {
        key: value
        for key, value in record.items()
        if not key.startswith("_")
    }
    finalized.update(
        {
            "admission_rate": round(admission_rate, 6),
            "avg_train_ic": _mean_or_none(record["_train_ic_values"]),
            "avg_valid_ic": _mean_or_none(record["_valid_ic_values"]),
            "avg_max_corr": _mean_or_none(record["_max_corr_values"]),
            "status": _stats_status(admission_rate, _mean_or_none(record["_valid_ic_values"]), _mean_or_none(record["_max_corr_values"])),
        }
    )
    return finalized


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _stats_status(admission_rate: float, avg_valid_ic: float | None, avg_max_corr: float | None) -> str:
    if avg_max_corr is not None and avg_max_corr >= 0.85:
        return "crowded"
    if admission_rate >= 0.25 and avg_valid_ic is not None and avg_valid_ic > 0:
        return "promising"
    if avg_valid_ic is not None and avg_valid_ic <= 0:
        return "weak"
    return "watch"


def _top_stat_key(stats: dict[str, dict]) -> str | None:
    if not stats:
        return None
    return max(
        stats,
        key=lambda key: (
            stats[key].get("admission_rate", 0.0),
            stats[key].get("avg_valid_ic") if stats[key].get("avg_valid_ic") is not None else float("-inf"),
            stats[key].get("n_used", 0),
        ),
    )


def _current_complexity_level(library_size: int, n_candidates: int) -> int:
    if library_size == 0 and n_candidates == 0:
        return 1
    if library_size < 3:
        return 2
    if library_size < 10:
        return 3
    return 4


def _dedupe_by_formula(items: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for item in items:
        formula = item.get("formula")
        if not formula or formula in seen:
            continue
        seen.add(formula)
        out.append(item)
    return out


def _persistent_high_ic_records(library_records: list[dict]) -> list[dict]:
    records = []
    for item in library_records:
        yearly = [
            performance
            for performance in item.get("yearly_performance") or []
            if performance.get("ic") is not None and performance.get("ic") > 0.02
        ]
        if len(yearly) < 5:
            continue
        record = dict(item)
        avg_high_ic = sum(performance["ic"] for performance in yearly) / len(yearly)
        record["valid_ic"] = record.get("valid_ic") if record.get("valid_ic") is not None else avg_high_ic
        record["test_ic"] = record.get("test_ic") if record.get("test_ic") is not None else avg_high_ic
        record["year_ic"] = record.get("year_ic") if record.get("year_ic") is not None else avg_high_ic
        record["persistent_high_ic_years"] = len(yearly)
        record["pattern_evidence_tags"] = sorted(set(record.get("pattern_evidence_tags") or []) | {"persistent_high_ic_5y"})
        records.append(record)
    return records


def _persistent_low_ic_records(library_records: list[dict]) -> list[dict]:
    records = []
    for item in library_records:
        yearly = [
            performance
            for performance in item.get("yearly_performance") or []
            if performance.get("ic") is not None and performance.get("ic") < 0
        ]
        if len(yearly) < 5:
            continue
        record = dict(item)
        avg_low_ic = sum(performance["ic"] for performance in yearly) / len(yearly)
        record["valid_ic"] = record.get("valid_ic") if record.get("valid_ic") is not None else avg_low_ic
        record["test_ic"] = record.get("test_ic") if record.get("test_ic") is not None else avg_low_ic
        record["year_ic"] = record.get("year_ic") if record.get("year_ic") is not None else avg_low_ic
        record["persistent_low_ic_years"] = len(yearly)
        record["rejection_reason"] = record.get("rejection_reason") or "persistent_negative_year_ic_5y"
        record["forbidden_evidence_tags"] = sorted(set(record.get("forbidden_evidence_tags") or []) | {"persistent_negative_ic_5y"})
        records.append(record)
    return records


def build_successful_patterns(admitted: list[dict]) -> list[dict]:
    by_region: dict[str, list[dict]] = {}
    for item in admitted:
        region_name = _infer_region_name(item["formula"])
        by_region.setdefault(region_name, []).append(item)

    selected = []
    for region_name, items in sorted(by_region.items()):
        ranked = sorted(items, key=_success_pattern_rank_key, reverse=True)
        selected.extend(ranked[:3])

    selected = sorted(selected, key=_success_pattern_rank_key, reverse=True)[:15]
    patterns = []
    for index, item in enumerate(selected, start=1):
        region_name = _infer_region_name(item["formula"])
        operators = item.get("operators") or _extract_operators(item["formula"])
        fields = item.get("fields") or _extract_fields(item["formula"])
        oos_ic = _oos_ic(item)
        patterns.append(
            {
                "pattern_id": f"success_pattern_{region_name}_{index:03d}",
                "name": item["name"],
                "region": _region_signature(
                    region_name=region_name,
                    operators=operators,
                    fields=fields,
                    formula=item["formula"],
                    polarity="successful",
                ),
                "template": _formula_to_template(item["formula"]),
                "formula": item["formula"],
                "operators": operators,
                "fields": fields,
                "components": item.get("components") or _extract_components(item["formula"]),
                "success_basis": "forward_2y_absolute_ic_first",
                "evidence_tags": item.get("pattern_evidence_tags") or [],
                "confidence": _pattern_confidence(item),
                "evidence": {
                    "train_ic": round(item["train_ic"], 6) if item.get("train_ic") is not None else None,
                    "valid_ic": round(item["valid_ic"], 6) if item.get("valid_ic") is not None else None,
                    "oos_ic": round(oos_ic, 6) if oos_ic is not None else None,
                    "test_ic": round(item["test_ic"], 6) if item.get("test_ic") is not None else None,
                    "test_abs_ic": _round_or_none(item.get("test_abs_ic")),
                    "test_icir": _round_or_none(item.get("test_icir")),
                    "test_abs_icir": _round_or_none(item.get("test_abs_icir")),
                    "max_corr": round(item["max_corr"], 6) if item.get("max_corr") is not None else None,
                    "persistent_high_ic_years": item.get("persistent_high_ic_years"),
                },
                "mutation_hints": _mutation_hints(
                    region_name,
                    operators,
                    fields,
                ),
                "writer": "deterministic_fallback",
            }
        )
    return patterns


def _success_pattern_rank_key(item: dict) -> tuple:
    oos_ic = _oos_ic(item)
    year_ic = item.get("year_ic")
    valid_ic = item.get("valid_ic")
    train_ic = item.get("train_ic")
    abs_ic = item.get("test_abs_ic")
    if abs_ic is None and item.get("test_ic") is not None:
        abs_ic = abs(item.get("test_ic"))
    return (
        item.get("persistent_high_ic_years", 0),
        abs_ic if abs_ic is not None else float("-inf"),
        abs(oos_ic) if oos_ic is not None else float("-inf"),
        abs(year_ic) if year_ic is not None else float("-inf"),
        abs(valid_ic) if valid_ic is not None else float("-inf"),
        abs(train_ic) if train_ic is not None else float("-inf"),
        -(item.get("max_corr") if item.get("max_corr") is not None else 999.0),
    )


def _oos_ic(item: dict) -> float | None:
    robustness = item.get("robustness_oos") or {}
    oos_result = robustness.get("oos_result") if isinstance(robustness, dict) else None
    if isinstance(oos_result, dict) and oos_result.get("test_ic") is not None:
        return oos_result.get("test_ic")
    return item.get("test_ic")


def _pattern_confidence(item: dict) -> str:
    oos_ic = _oos_ic(item)
    if oos_ic is not None and abs(oos_ic) > 0.01:
        return "strong_abs_ic_confirmed"
    if item.get("test_abs_ic") is not None and item.get("test_abs_ic") > 0.01:
        return "forward_2y_abs_ic_confirmed"
    if item.get("valid_ic") is not None and abs(item.get("valid_ic")) > 0.005:
        return "validation_abs_ic_only"
    return "weak"


def build_correlation_clusters(library_records: list[dict], corr_threshold: float = 0.85) -> list[dict]:
    records = [item for item in library_records if item.get("status") in {"admitted", "admitted_core", "conditional_core"}]
    if not records:
        return []

    adjacency = {item["factor_id"]: set() for item in records if item.get("factor_id")}
    pair_corrs: dict[tuple[str, str], float] = {}

    for left_index, left in enumerate(records):
        for right in records[left_index + 1 :]:
            left_id = left.get("factor_id")
            right_id = right.get("factor_id")
            if not left_id or not right_id:
                continue
            corr = _record_correlation(left, right)
            if corr is None or math.isnan(corr):
                continue
            pair_corrs[(left_id, right_id)] = corr
            if abs(corr) >= corr_threshold:
                adjacency[left_id].add(right_id)
                adjacency[right_id].add(left_id)

    clusters = []
    seen = set()
    for factor_id in adjacency:
        if factor_id in seen:
            continue
        stack = [factor_id]
        members = []
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            members.append(current)
            stack.extend(adjacency[current] - seen)

        if len(members) < 2:
            continue

        member_records = [item for item in records if item.get("factor_id") in members]
        internal_corrs = [
            abs(value)
            for pair, value in pair_corrs.items()
            if pair[0] in members and pair[1] in members
        ]
        representative = max(
            member_records,
            key=lambda item: item.get("valid_ic") if item.get("valid_ic") is not None else float("-inf"),
        )
        family_counts = {}
        for item in member_records:
            family = item.get("family") or _infer_region_name(item.get("formula", ""))
            family_counts[family] = family_counts.get(family, 0) + 1
        cluster_name = max(family_counts, key=family_counts.get)
        clusters.append(
            {
                "cluster_id": f"cluster_{len(clusters) + 1:03d}",
                "cluster_name": cluster_name,
                "members": members,
                "representative_factor_id": representative.get("factor_id"),
                "representative_formula": representative.get("formula"),
                "avg_internal_corr": round(sum(internal_corrs) / len(internal_corrs), 6) if internal_corrs else None,
                "max_internal_corr": round(max(internal_corrs), 6) if internal_corrs else None,
                "status": "crowded",
                "avoid_hints": [
                    "avoid adding shallow variants inside this cluster",
                    "require a new field, interaction, or regime gate to enter this neighborhood",
                ],
                "desired_complements": _cluster_complements(cluster_name),
                "writer": "deterministic",
            }
        )
    return clusters


def _family_hint(name: str) -> str:
    if "momentum" in name:
        return "prefer medium_to_long_horizon_momentum"
    if "trend" in name:
        return "trend_strength_is_working"
    if "volatility" in name:
        return "volatility_needs_more_filtering"
    if "volume" in name:
        return "volume_signals_need_confirmation"
    return "generic_baseline"


def _trajectory_hint(item: dict) -> str:
    if item["status"] in {"admitted", "admitted_core", "conditional_core"}:
        return f"mutate_or_combine_successful_formula:{item['name']}"
    if item["status"] in {"watchlist", "regime_watchlist"}:
        return "watchlist_only; improve_oos_or_robustness_before_library_admission"
    if item.get("rejection_reason") == "high_correlation":
        return "avoid_close_neighbors; use interaction_or_regime_filter_to_differentiate"
    if item.get("rejection_reason") == "weak_validation_ic":
        return "avoid_raw_direction; try normalization_confirmation_or_opposite_sign"
    return "below_threshold; mutate_structure_before_retesting"


def build_successful_components(admitted: list[dict]) -> list[dict]:
    component_records: dict[str, dict] = {}

    for item in admitted:
        valid_ic = item.get("valid_ic")
        for component in item.get("components", []):
            operators = _extract_operators(component)
            record = component_records.setdefault(
                component,
                {
                    "component_id": f"component_{len(component_records) + 1:03d}",
                    "component": component,
                    "component_type": _component_type(component),
                    "operators": operators,
                    "fields": _extract_fields(component),
                    "parallel_operator_suggestions": _parallel_operator_suggestions(operators),
                    "worked_examples": [],
                    "evidence": {"n_admitted": 0, "avg_valid_ic": None},
                    "usage_hints": _component_usage_hints(component, operators),
                    "writer": "deterministic_fallback",
                },
            )
            record["worked_examples"].append(item["formula"])
            record["evidence"]["n_admitted"] += 1
            previous = record["evidence"]["avg_valid_ic"]
            if valid_ic is not None:
                count = record["evidence"]["n_admitted"]
                if previous is None:
                    record["evidence"]["avg_valid_ic"] = round(valid_ic, 6)
                else:
                    record["evidence"]["avg_valid_ic"] = round((previous * (count - 1) + valid_ic) / count, 6)

    return sorted(
        component_records.values(),
        key=lambda item: (
            item["evidence"]["n_admitted"],
            item["evidence"]["avg_valid_ic"] if item["evidence"]["avg_valid_ic"] is not None else float("-inf"),
        ),
        reverse=True,
    )[:12]


def _record_correlation(left: dict, right: dict) -> float | None:
    if "signal" in left and "signal" in right:
        return factor_correlation(left["signal"], right["signal"])
    left_family = left.get("family") or _infer_region_name(left.get("formula", ""))
    right_family = right.get("family") or _infer_region_name(right.get("formula", ""))
    if left_family == right_family:
        return max(left.get("max_corr") or 0.0, right.get("max_corr") or 0.0)
    return 0.0


def _cluster_complements(cluster_name: str) -> list[str]:
    complements = {
        "plain_return_rank": ["volume_relative", "range_position", "volatility_regime_switch"],
        "volume_relative": ["price_volume_interaction", "range_position", "amount_efficiency"],
        "price_momentum_reversal": ["volume_relative", "higher_moment_regime", "trend_regression_adaptive"],
        "price_volume_interaction": ["volatility_regime_switch", "amount_efficiency"],
        "volatility_regime_switch": ["range_position", "price_volume_interaction"],
    }
    return complements.get(cluster_name, ["orthogonal_field_interaction", "regime_filter", "sector_neutral_variant"])


def _formula_to_template(formula: str) -> str:
    template = formula
    for field in FIELD_NAMES:
        template = re.sub(rf"\b{field}\b", f"{{{field}_field}}", template)
    template = re.sub(r"\b(3|5|6|9|10|12|18|20|24|48|60|200|252)\b", "{window}", template)
    return template


def _region_signature(region_name: str, operators: list[str], fields: list[str], formula: str, polarity: str) -> dict:
    return {
        "region_id": f"{polarity}_{region_name}_{hashlib.sha1(_formula_to_template(formula).encode('utf-8')).hexdigest()[:8]}",
        "region_name": region_name,
        "region_type": polarity,
        "signature": {
            "fields": fields,
            "operators_required": operators[:3],
            "operators_observed": operators,
            "template": _formula_to_template(formula),
            "structure": _region_structure(region_name),
        },
    }


def _round_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        if math.isnan(value):
            return None
    except TypeError:
        pass
    return round(float(value), 6)


def _build_forbidden_region(item: dict) -> dict:
    operators = item.get("operators") or _extract_operators(item["formula"])
    fields = item.get("fields") or _extract_fields(item["formula"])
    region_name = _infer_region_name(item["formula"])
    reason = item.get("rejection_reason")
    if not reason and item.get("year_ic") is not None and item.get("year_ic") < 0:
        reason = "negative_year_ic_forbidden_threshold"
    region = _region_signature(
        region_name=region_name,
        operators=operators,
        fields=fields,
        formula=item["formula"],
        polarity="forbidden",
    )
    return {
        "region_id": region["region_id"],
        "region_name": region_name,
        "region": region,
        "status": "forbidden",
        "writer": "deterministic",
        "formula": item["formula"],
        "examples": [item["formula"]],
        "definition": region["signature"],
        "failure_mode": reason,
        "reason": reason,
        "evidence_tags": item.get("forbidden_evidence_tags") or [],
        "evidence": {
            "n_tested": 1,
            "n_admitted": 0,
            "valid_ic": _round_or_none(item.get("valid_ic")),
            "oos_ic": _round_or_none(_oos_ic(item)),
            "test_abs_ic": _round_or_none(item.get("test_abs_ic")),
            "test_icir": _round_or_none(item.get("test_icir")),
            "test_abs_icir": _round_or_none(item.get("test_abs_icir")),
            "year_ic": _round_or_none(item.get("year_ic")),
            "persistent_low_ic_years": item.get("persistent_low_ic_years"),
            "max_corr": _round_or_none(item.get("max_corr")),
        },
        "hint": _region_hint(item, region_name),
        "avoid_hints": _avoid_hints(item, region_name),
        "mutation_hints": _mutation_hints(region_name, operators, fields),
        "allowed_escape_routes": _allowed_escape_routes(region_name),
    }


def build_forbidden_family_regions(items: list[dict], max_examples_per_family: int = 1) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for item in items:
        formula = item.get("formula")
        if not isinstance(formula, str) or not formula:
            continue
        family = item.get("family") or _infer_region_name(formula)
        grouped.setdefault(family, []).append(item)

    regions = []
    for family, family_items in sorted(grouped.items()):
        unique_by_formula = {}
        for item in family_items:
            unique_by_formula.setdefault(item["formula"], item)
        unique_items = list(unique_by_formula.values())
        ranked = sorted(unique_items, key=_forbidden_family_rank_key)
        anchor = ranked[0]
        formulas = [_short_text(_formula_to_template(item["formula"]), 120) for item in ranked[:max_examples_per_family]]
        operators = sorted({operator for item in unique_items for operator in (item.get("operators") or _extract_operators(item["formula"]))})
        fields = sorted({field for item in unique_items for field in (item.get("fields") or _extract_fields(item["formula"]))})
        reasons = _count_values(item.get("rejection_reason") or _family_failure_reason(item) for item in unique_items)
        negative_count = sum(1 for item in unique_items if _signed_ic(item) is not None and _signed_ic(item) < 0)
        weak_count = sum(1 for item in unique_items if (item.get("test_abs_ic") is None or item.get("test_abs_ic") < 0.005))
        abs_ics = [item.get("test_abs_ic") for item in unique_items if item.get("test_abs_ic") is not None]
        signed_ics = [_signed_ic(item) for item in unique_items if _signed_ic(item) is not None]
        persistent_low_years = max((item.get("persistent_low_ic_years") or 0 for item in unique_items), default=0)
        failure_mode = max(reasons, key=reasons.get) if reasons else _family_failure_reason(anchor)
        region_id = f"forbidden_family_{family}"
        definition = {
            "fields": fields,
            "operators_observed": operators[:6],
            "structure": _region_structure(family),
        }
        top_reasons = dict(list(reasons.items())[:3])
        regions.append(
            {
                "region_id": region_id,
                "region_name": family,
                "family": family,
                "status": "forbidden",
                "writer": "deterministic_family_grouping",
                "definition": definition,
                "failure_mode": failure_mode,
                "reason": failure_mode,
                "evidence_tags": _family_evidence_tags(unique_items, negative_count, weak_count, persistent_low_years),
                "evidence": {
                    "n_tested": len(unique_items),
                    "n_rejected": sum(1 for item in unique_items if item.get("status") == "rejected"),
                    "n_negative_ic": negative_count,
                    "n_weak_abs_ic": weak_count,
                    "mean_test_abs_ic": _round_or_none(sum(abs_ics) / len(abs_ics)) if abs_ics else None,
                    "mean_signed_ic": _round_or_none(sum(signed_ics) / len(signed_ics)) if signed_ics else None,
                    "persistent_low_ic_years": persistent_low_years or None,
                    "top_failure_modes": top_reasons,
                },
                "examples": formulas,
                "example_count": len(unique_items),
                "hint": _family_region_hint(family, failure_mode, len(unique_items)),
                "avoid_hints": _family_avoid_hints(family, failure_mode)[:2],
                "mutation_hints": _mutation_hints(family, operators, fields)[:2],
                "allowed_escape_routes": [_short_text(route, 120) for route in _allowed_escape_routes(family)[:1]],
            }
        )

    return sorted(
        regions,
        key=lambda region: (
            region["evidence"]["n_rejected"],
            region["evidence"]["n_tested"],
            -(region["evidence"]["mean_test_abs_ic"] if region["evidence"]["mean_test_abs_ic"] is not None else 999.0),
        ),
        reverse=True,
    )


def _forbidden_family_rank_key(item: dict) -> tuple:
    abs_ic = item.get("test_abs_ic")
    signed_ic = _signed_ic(item)
    return (
        abs_ic if abs_ic is not None else float("inf"),
        signed_ic if signed_ic is not None else float("inf"),
        item.get("max_corr") if item.get("max_corr") is not None else 0.0,
    )


def _short_text(text: str, max_chars: int) -> str:
    normalized = " ".join(str(text).split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3] + "..."


def _signed_ic(item: dict) -> float | None:
    for key in ["year_ic", "test_ic", "valid_ic", "train_ic"]:
        value = item.get(key)
        if value is not None:
            return value
    return _oos_ic(item)


def _family_failure_reason(item: dict) -> str:
    if item.get("rejection_reason"):
        return item["rejection_reason"]
    signed_ic = _signed_ic(item)
    if signed_ic is not None and signed_ic < 0:
        return "negative_forward_ic_family"
    if item.get("test_abs_ic") is None or item.get("test_abs_ic") < 0.005:
        return "forward_2y_abs_ic_below_reject_threshold"
    return "weak_or_unstable_family"


def _count_values(values) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if not value:
            continue
        counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True))


def _family_evidence_tags(items: list[dict], negative_count: int, weak_count: int, persistent_low_years: int) -> list[str]:
    tags = set()
    if len(items) >= 3:
        tags.add("multiple_rejected_family_members")
    if negative_count:
        tags.add("negative_ic_observed")
    if weak_count:
        tags.add("weak_abs_ic_observed")
    if persistent_low_years >= 5:
        tags.add("persistent_negative_ic_5y")
    for item in items:
        tags.update(item.get("forbidden_evidence_tags") or [])
    return sorted(tags)


def _family_region_hint(family: str, failure_mode: str, n_tested: int) -> str:
    return f"forbidden_family:{family}; {n_tested} rejected or weak variants observed; avoid shallow variants unless structurally different"


def _family_avoid_hints(family: str, failure_mode: str) -> list[str]:
    hints = [
        f"avoid standalone {family} formulas when they only change windows, signs, or wrappers",
        "require a different economic component, orthogonal field confirmation, neutralization, or regime gate before retesting this family",
    ]
    if "negative" in failure_mode:
        hints.append("do not reuse the same direction without testing sign flip and confirmation")
    if family == "plain_return_rank":
        hints.append("avoid plain return rank without volume, range, volatility, or regime context")
    return hints


def _crowded_rejected_variant_regions(items: list[dict], min_variants: int = 3) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for item in items:
        formula = item.get("formula")
        if not isinstance(formula, str) or not formula:
            continue
        region_name = _infer_region_name(formula)
        template = _formula_to_template(formula)
        operators = item.get("operators") or _extract_operators(formula)
        fields = item.get("fields") or _extract_fields(formula)
        key = "|".join([region_name, template, ",".join(operators[:3]), ",".join(fields)])
        groups.setdefault(key, []).append(item)

    regions = []
    for values in groups.values():
        unique_formulas = []
        for item in values:
            formula = item.get("formula")
            if formula and formula not in unique_formulas:
                unique_formulas.append(formula)
        if len(unique_formulas) < min_variants:
            continue

        anchor = values[0]
        region = _build_forbidden_region(anchor)
        region["region_id"] = f"{region['region_id']}_crowded"
        region["failure_mode"] = "crowded_rejected_shallow_variants"
        region["reason"] = "many_rejected_formulas_are_shallow_variants"
        region["examples"] = unique_formulas[:10]
        region["evidence"]["n_tested"] = len(unique_formulas)
        region["evidence_tags"] = sorted(set(region.get("evidence_tags") or []) | {"many_rejected_shallow_variants"})
        region["hint"] = f"crowded_region:{region['region_name']}; avoid the whole shallow-variant neighborhood"
        region["avoid_hints"] = sorted(
            set(region.get("avoid_hints") or [])
            | {
                "avoid the whole region when only window length, sign, or shallow wrapper changes",
                "do not repair by parameter tweaks alone; require a different field, operator family, neutralization, or regime gate",
            }
        )
        regions.append(region)
    return regions


def _extract_operators(formula: str) -> list[str]:
    return sorted(set(OPERATOR_PATTERN.findall(formula)))


def _extract_fields(formula: str) -> list[str]:
    return [field for field in FIELD_NAMES if re.search(rf"\b{field}\b", formula)]


def _extract_components(formula: str) -> list[str]:
    components = []
    component_patterns = [
        r"Greater\(Std\(returns,\s*\d+\),\s*Mean\(Std\(returns,\s*\d+\),\s*\d+\)\)",
        r"Less\(Skew\(returns,\s*\d+\),\s*[-0-9.]+\)",
        r"Greater\(Kurt\(returns,\s*\d+\),\s*[-0-9.]+\)",
        r"Rsquare\(close,\s*\d+\)",
        r"Slope\(close,\s*\d+\)",
        r"Div\(Sub\(close,\s*low\),\s*Add\(Sub\(high,\s*low\),\s*[0-9.e-]+\)\)",
        r"Div\(Sub\(high,\s*close\),\s*Add\(Sub\(high,\s*low\),\s*[0-9.e-]+\)\)",
        r"Div\(volume,\s*Mean\(volume,\s*\d+\)\)",
        r"Div\(returns,\s*Add\(dollar_volume,\s*[0-9.e-]+\)\)",
        r"TsRank\([A-Za-z_]+,\s*\d+\)",
        r"Delta\([A-Za-z_]+,\s*\d+\)",
        r"Std\(returns,\s*\d+\)",
        r"Skew\(returns,\s*\d+\)",
        r"Kurt\(returns,\s*\d+\)",
    ]
    for pattern in component_patterns:
        for match in re.findall(pattern, formula):
            if match not in components:
                components.append(match)
    return components


def _infer_region_name(formula: str) -> str:
    lowered = formula.lower()
    if "ifelse" in lowered and "std(returns" in lowered:
        return "volatility_regime_switch"
    if "skew(" in lowered or "kurt(" in lowered:
        return "higher_moment_regime"
    if "rsquare(" in lowered or "slope(" in lowered or "resi(" in lowered:
        return "trend_regression_adaptive"
    if "dollar_volume" in lowered or "amt" in lowered:
        return "amount_efficiency"
    if "volume" in lowered and "close" in lowered:
        return "price_volume_interaction"
    if "volume" in lowered:
        return "volume_relative"
    if "returns" in lowered and ("csrank" in lowered or "zscore" in lowered):
        return "plain_return_rank"
    if "high" in lowered and "low" in lowered:
        return "range_position"
    if "close" in lowered and "delay" in lowered:
        return "price_momentum_reversal"
    return "generic_formula_region"


def _region_structure(region_name: str) -> str:
    structures = {
        "volatility_regime_switch": "conditional factor that changes behavior when realized volatility crosses a baseline",
        "higher_moment_regime": "factor using skewness or kurtosis to detect distributional regimes",
        "trend_regression_adaptive": "factor using regression trend reliability, slope, or residuals",
        "amount_efficiency": "return or price move scaled by traded dollar amount",
        "price_volume_interaction": "interaction or divergence between price movement and volume movement",
        "volume_relative": "volume relative to its own time-series baseline",
        "plain_return_rank": "ranked raw or lightly transformed returns without enough orthogonal context",
        "range_position": "close/open position inside high-low candle range",
        "price_momentum_reversal": "price move versus delayed price over a single horizon",
    }
    return structures.get(region_name, "formula neighborhood inferred from shared fields and operators")


def _region_hint(item: dict, region_name: str) -> str:
    if item.get("rejection_reason") == "high_correlation":
        return f"crowded_region:{region_name}; avoid close neighbors and require structural differentiation"
    if item.get("valid_ic") is not None and item.get("valid_ic") <= 0:
        return f"weak_region:{region_name}; do not repeat raw direction without confirmation or sign change"
    return f"below_threshold_region:{region_name}; add a new component before retesting"


def _avoid_hints(item: dict, region_name: str) -> list[str]:
    hints = []
    if item.get("rejection_reason") == "high_correlation":
        hints.append("avoid formulas with the same primary fields and first three operators")
        hints.append("do not only change window length; add interaction, neutralization, or regime condition")
    elif item.get("rejection_reason") == "weak_validation_ic":
        hints.append("avoid raw standalone direction from this region")
        hints.append("try opposite sign, normalization, or confirmation from another field")
    else:
        hints.append("avoid exact formula and shallow parameter-only variants")
    if region_name == "plain_return_rank":
        hints.append("avoid plain return rank without volume, range, volatility, or regime context")
    return hints


def _mutation_hints(region_name: str, operators: list[str], fields: list[str]) -> list[str]:
    hints = []
    if "Std" in operators:
        hints.append("try parallel dispersion operators Skew or Kurt when complexity allows")
    if "Mean" in operators:
        hints.append("try parallel smoothing operators EMA, WMA, or Med")
    if "CsRank" in operators:
        hints.append("try ZScore or Winsorize before ranking to reduce outlier sensitivity")
    if "volume" in fields:
        hints.append("combine volume signal with price/range confirmation before admission")
    if region_name in {"plain_return_rank", "price_momentum_reversal"}:
        hints.append("add volume, volatility, or range-position confirmation instead of only changing window")
    return hints or ["mutate structure before retesting; avoid exact neighbor formulas"]


def _allowed_escape_routes(region_name: str) -> list[str]:
    routes = {
        "plain_return_rank": [
            "Mul(CsRank(returns), CsRank(Sub(Div(volume, Mean(volume, 20)), 1)))",
            "IfElse(Greater(Std(returns, 12), Mean(Std(returns, 12), 48)), Neg(CsRank(Delta(close, 3))), CsRank(returns))",
        ],
        "volume_relative": [
            "Sub(CsRank(Delta(volume, 20)), CsRank(Delta(close, 20)))",
            "Mul(CsRank(Sub(Div(volume, Mean(volume, 20)), 1)), CsRank(Neg(Std(returns, 20))))",
        ],
        "price_momentum_reversal": [
            "Mul(CsRank(Delta(close, 20)), CsRank(Sub(Div(volume, Mean(volume, 20)), 1)))",
            "NeutralizeSector(CsRank(Delta(close, 20)), sector_map)",
        ],
    }
    return routes.get(region_name, ["add orthogonal field confirmation", "use normalization or neutralization before retesting"])


def _component_type(component: str) -> str:
    if component.startswith("Greater(") or component.startswith("Less("):
        return "regime_gate"
    if component.startswith("Div(Sub(close") or component.startswith("Div(Sub(high"):
        return "range_position"
    if component.startswith("Div(volume"):
        return "relative_volume"
    if component.startswith("Div(returns"):
        return "amount_efficiency"
    if component.startswith("Rsquare") or component.startswith("Slope"):
        return "trend_regression"
    if component.startswith("Std") or component.startswith("Skew") or component.startswith("Kurt"):
        return "distribution_stat"
    return "formula_component"


def _parallel_operator_suggestions(operators: list[str]) -> list[dict]:
    suggestions = []
    parallel = {
        "Std": ["Skew", "Kurt", "Med"],
        "Mean": ["EMA", "WMA", "Med", "SMA"],
        "TsRank": ["TsArgMax", "TsMin", "TsMax"],
        "Delta": ["Delay", "Slope", "Resi"],
        "CsRank": ["ZScore", "Winsorize"],
        "Slope": ["Rsquare", "Resi"],
        "Greater": ["Less", "And", "Or"],
    }
    for operator in operators:
        if operator in parallel:
            suggestions.append({"operator": operator, "parallel_operators": parallel[operator]})
    return suggestions


def _component_usage_hints(component: str, operators: list[str]) -> list[str]:
    hints = []
    if "Greater(Std(returns" in component:
        hints.append("use as volatility regime gate before choosing reversal or range-position branch")
    if "Skew(returns" in component or "Kurt(returns" in component:
        hints.append("use as higher-moment regime filter; avoid using it alone")
    if "Div(volume" in component:
        hints.append("use as confirmation for price movement or reversal signals")
    if "Rsquare" in component or "Slope" in component:
        hints.append("use to separate reliable trend regimes from noisy residual regimes")
    if not hints:
        hints.append("reuse as a component inside a simple combination before escalating complexity")
    if operators:
        hints.append("test parallel operators one at a time to isolate which component carries signal")
    return hints
