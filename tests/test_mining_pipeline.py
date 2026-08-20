from src.mining.admission import AdmissionRule
from src.mining.batch_dedup import BatchDeduplicator
from src.mining.pipeling import HeuristicCorrelationChecker, HeuristicICChecker, MiningPipeline


def test_pipeline_filters_and_admits_candidates():
    pipeline = MiningPipeline(
        ic_checker=HeuristicICChecker(ic_threshold=0.02),
        corr_checker=HeuristicCorrelationChecker(corr_threshold=0.7),
        deduper=BatchDeduplicator(corr_threshold=0.7),
        admission=AdmissionRule(train_ic_threshold=0.02, valid_ic_threshold=0.015, corr_threshold=0.7),
    )
    candidates = [
        {"name": "a", "formula": "ts_mean(close, 5)", "operator": "ts_mean", "field": "close"},
        {"name": "b", "formula": "delta(volume, 10)", "operator": "delta", "field": "volume"},
    ]
    library_state = {"factor_names": ["seed"], "formulas": ["ts_rank(returns, 5)"], "size": 1}

    results = pipeline.run(candidates, library_state)

    assert results["stage1"]
    assert results["stage2"]
    assert results["stage3"]
    assert "admitted" in results
