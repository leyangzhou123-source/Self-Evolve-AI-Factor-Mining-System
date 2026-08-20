from __future__ import annotations

import hashlib


def build_region_correlations(regions: list[dict], threshold: float = 0.35) -> list[dict]:
    normalized = [_normalize_region(region) for region in regions if isinstance(region, dict)]
    correlations = []

    for left_index, left in enumerate(normalized):
        for right in normalized[left_index + 1 :]:
            score, components = _region_similarity(left, right)
            if score < threshold:
                continue
            pair_key = f"{left['region_id']}::{right['region_id']}"
            correlations.append(
                {
                    "region_correlation_id": f"region_corr_{hashlib.sha1(pair_key.encode('utf-8')).hexdigest()[:10]}",
                    "left_region_id": left["region_id"],
                    "right_region_id": right["region_id"],
                    "left_region_name": left["region_name"],
                    "right_region_name": right["region_name"],
                    "correlation_score": round(score, 6),
                    "correlation_components": components,
                    "status": _correlation_status(score),
                    "writer": "deterministic",
                }
            )

    return sorted(correlations, key=lambda item: item["correlation_score"], reverse=True)


def merge_region_correlation_advice(correlations: list[dict], advice_by_id: dict[str, dict]) -> list[dict]:
    out = []
    for correlation in correlations:
        merged = dict(correlation)
        advice = advice_by_id.get(correlation.get("region_correlation_id"))
        if advice:
            if "ai_suggestions" in advice:
                merged["ai_suggestions"] = advice["ai_suggestions"]
            if "ai_rationale" in advice:
                merged["ai_rationale"] = advice["ai_rationale"]
            merged["ai_advice_writer"] = advice.get("writer", "ai")
        out.append(merged)
    return out


def _normalize_region(region: dict) -> dict:
    definition = region.get("definition") if isinstance(region.get("definition"), dict) else {}
    return {
        "region_id": region.get("region_id") or _fallback_region_id(region),
        "region_name": region.get("region_name") or "unknown_region",
        "failure_mode": region.get("failure_mode") or region.get("reason"),
        "fields": set(definition.get("fields") or region.get("fields") or []),
        "operators": set(definition.get("operators_observed") or definition.get("operators_required") or region.get("operators") or []),
        "examples": set(region.get("examples") or ([region["formula"]] if region.get("formula") else [])),
        "mutation_hints": set(region.get("mutation_hints") or []),
        "allowed_escape_routes": set(region.get("allowed_escape_routes") or []),
    }


def _region_similarity(left: dict, right: dict) -> tuple[float, dict]:
    field_overlap = _jaccard(left["fields"], right["fields"])
    operator_overlap = _jaccard(left["operators"], right["operators"])
    example_overlap = _jaccard(left["examples"], right["examples"])
    hint_overlap = _jaccard(left["mutation_hints"], right["mutation_hints"])
    escape_overlap = _jaccard(left["allowed_escape_routes"], right["allowed_escape_routes"])
    same_region_name = 1.0 if left["region_name"] == right["region_name"] else 0.0
    same_failure_mode = 1.0 if left["failure_mode"] and left["failure_mode"] == right["failure_mode"] else 0.0

    score = (
        0.25 * field_overlap
        + 0.25 * operator_overlap
        + 0.20 * same_region_name
        + 0.10 * same_failure_mode
        + 0.10 * hint_overlap
        + 0.05 * escape_overlap
        + 0.05 * example_overlap
    )
    return score, {
        "field_overlap": round(field_overlap, 6),
        "operator_overlap": round(operator_overlap, 6),
        "same_region_name": bool(same_region_name),
        "same_failure_mode": bool(same_failure_mode),
        "hint_overlap": round(hint_overlap, 6),
        "escape_route_overlap": round(escape_overlap, 6),
        "example_overlap": round(example_overlap, 6),
    }


def _jaccard(left: set, right: set) -> float:
    if not left and not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _correlation_status(score: float) -> str:
    if score >= 0.75:
        return "highly_related_regions"
    if score >= 0.5:
        return "related_regions"
    return "weakly_related_regions"


def _fallback_region_id(region: dict) -> str:
    raw = region.get("formula") or region.get("region_name") or repr(sorted(region.items()))
    return f"region_{hashlib.sha1(str(raw).encode('utf-8')).hexdigest()[:8]}"
