def rank_candidates(candidates):
    return sorted(
        candidates,
        key=lambda x: (
            x.get("valid_ic", float("-inf")) if x.get("valid_ic") is not None else float("-inf"),
            x.get("train_ic", float("-inf")) if x.get("train_ic") is not None else float("-inf"),
            -x.get("max_corr", 999),
        ),
        reverse=True,
    )
