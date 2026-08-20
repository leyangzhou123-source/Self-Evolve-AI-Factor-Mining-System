from src.library.factor_library import FactorLibrary


def test_library_replaces_weaker_factor_when_full():
    library = FactorLibrary(max_size=1)
    library.add({"name": "old", "formula": "Mean(close, 5)", "train_ic": 0.03, "valid_ic": 0.03, "test_ic": None, "max_corr": 0.4})

    result = library.admit(
        [{"name": "new", "formula": "Std(volume, 10)", "train_ic": 0.06, "valid_ic": 0.06, "test_ic": None, "max_corr": 0.2}],
        replacement_margin=0.01,
    )

    assert result["admitted"][0]["name"] == "new"
    assert result["replaced"][0]["old"]["name"] == "old"
    assert library.list_all()[0]["name"] == "new"
    assert library.list_all()[0]["factor_id"] == "factor_002"
