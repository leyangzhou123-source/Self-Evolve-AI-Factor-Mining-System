def should_replace(candidate: dict, incumbent: dict, improvement_margin: float = 0.01) -> bool:
    candidate_ic = candidate.get("ic", float("-inf"))
    incumbent_ic = incumbent.get("ic", float("-inf"))
    candidate_corr = candidate.get("max_corr", 1.0)
    incumbent_corr = incumbent.get("max_corr", 1.0)
    return candidate_ic >= incumbent_ic + improvement_margin and candidate_corr <= incumbent_corr
