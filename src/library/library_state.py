def build_library_state(library) -> dict:
    factors = library.list_all()
    return {
        "size": library.size(),
        "factor_names": [f["name"] for f in factors],
        "formulas": [f.get("formula", "") for f in factors],
        "best_ic": max((f.get("valid_ic", float("-inf")) for f in factors if f.get("valid_ic") is not None), default=None),
    }
