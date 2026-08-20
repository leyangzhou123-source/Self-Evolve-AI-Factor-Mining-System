from src.data.loaders import load_market_data
from src.data.panel import build_panel_context
from src.factors.baseline import build_baseline_factors
from src.factors.compiler import FactorCompiler
from src.factors.evaluator import FactorEvaluator
from src.operators.registry import build_operator_registry


def evaluate_baseline_factors(data_config: dict, sector_map=None) -> dict[str, object]:
    market_data = load_market_data(data_config)
    context = build_panel_context(market_data, sector_map=sector_map)
    compiler = FactorCompiler(build_operator_registry())
    evaluator = FactorEvaluator(compiler)

    outputs = {}
    for expression in build_baseline_factors():
        outputs[expression.name] = evaluator.evaluate(expression, context)
    return outputs
