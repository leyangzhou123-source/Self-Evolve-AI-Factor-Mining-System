from src.mining.generator import CandidateGenerator


def test_generator_avoids_forbidden_formula_and_uses_priors():
    generator = CandidateGenerator(
        operator_pool=["ts_mean"],
        field_pool=["close"],
        window_pool=[5, 10],
        seed=1,
    )

    priors = {
        "success_patterns": [{"operator": "ts_mean", "field": "close"}],
        "forbidden_regions": [{"formula": "ts_mean(close, 5)"}],
    }
    candidates = generator.generate(priors=priors, n=3)

    assert candidates
    assert all(candidate["formula"] != "ts_mean(close, 5)" for candidate in candidates)
