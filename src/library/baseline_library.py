from src.data.loaders import load_market_data
from src.data.panel import build_panel_context
from src.evaluation.factor_evaluator import BatchFactorEvaluator
from src.factors.baseline import build_baseline_factors
from src.library.factor_library import FactorLibrary
from src.mining.admission import AdmissionRule


def build_baseline_factor_library(
    data_config: dict,
    train_ic_threshold: float = 0.01,
    valid_ic_threshold: float = 0.005,
    corr_threshold: float = 0.8,
    max_size: int | None = None,
):
    market_data = load_market_data(data_config)
    context = build_panel_context(market_data)
    factor_library = FactorLibrary(max_size=max_size)
    evaluator = BatchFactorEvaluator()
    admission = AdmissionRule(
        train_ic_threshold=train_ic_threshold,
        valid_ic_threshold=valid_ic_threshold,
        corr_threshold=corr_threshold,
    )

    evaluated = []
    approved = []
    updates = {"admitted": [], "replaced": []}

    for expression in build_baseline_factors():
        result = evaluator.evaluate_factor(expression, context, library_signals=factor_library.signal_map())
        evaluated.append(result)
        accepted = admission.admit([result], {})
        if accepted:
            approved.extend(accepted)
            latest_update = factor_library.admit(accepted, target_size=max_size)
            updates["admitted"].extend(latest_update["admitted"])
            updates["replaced"].extend(latest_update["replaced"])

    return {
        "evaluated": evaluated,
        "approved": approved,
        "library": factor_library,
        "updates": updates,
    }
