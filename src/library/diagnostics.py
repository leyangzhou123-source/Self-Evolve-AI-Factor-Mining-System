def summarize_library(library) -> dict:
    factors = library.list_all()
    return {
        "n_factors": library.size(),
        "themes": {},
        "crowded_regions": [],
        "top_factors": sorted(
            [
                {
                    "name": factor["name"],
                    "valid_ic": factor.get("valid_ic"),
                    "max_corr": factor.get("max_corr"),
                }
                for factor in factors
            ],
            key=lambda item: item.get("valid_ic") if item.get("valid_ic") is not None else float("-inf"),
            reverse=True,
        )[:10],
    }
