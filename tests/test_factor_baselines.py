import pandas as pd

from src.data.panel import build_panel_context
from src.factors.baseline import build_baseline_factors
from src.factors.compiler import FactorCompiler
from src.factors.evaluator import FactorEvaluator
from src.operators.registry import build_operator_registry


def test_baseline_factors_compile_and_evaluate():
    dates = pd.date_range("2024-01-01", periods=260, freq="B")
    rows = []
    for idx, date in enumerate(dates, start=1):
        rows.extend(
            [
                {
                    "date": date,
                    "symbol": "AAA",
                    "open": 100 + idx,
                    "high": 101 + idx,
                    "low": 99 + idx,
                    "close": 100 + idx,
                    "volume": 1000 + idx,
                    "returns": 0.001,
                    "dollar_volume": (100 + idx) * (1000 + idx),
                },
                {
                    "date": date,
                    "symbol": "BBB",
                    "open": 100 + idx * 0.5,
                    "high": 101 + idx * 0.5,
                    "low": 99 + idx * 0.5,
                    "close": 100 + idx * 0.5,
                    "volume": 900 + idx,
                    "returns": 0.0005,
                    "dollar_volume": (100 + idx * 0.5) * (900 + idx),
                },
                {
                    "date": date,
                    "symbol": "CCC",
                    "open": 100 - idx * 0.25,
                    "high": 101 - idx * 0.25,
                    "low": 99 - idx * 0.25,
                    "close": 100 - idx * 0.25,
                    "volume": 800 + idx,
                    "returns": -0.0003,
                    "dollar_volume": (100 - idx * 0.25) * (800 + idx),
                },
            ]
        )

    market_data = pd.DataFrame(rows)
    context = build_panel_context(market_data, sector_map={"AAA": "tech", "BBB": "tech", "CCC": "energy"})
    evaluator = FactorEvaluator(FactorCompiler(build_operator_registry()))

    factors = build_baseline_factors()
    outputs = {factor.name: evaluator.evaluate(factor, context) for factor in factors}

    assert "momentum_10d" in outputs
    assert "momentum_1y" in outputs
    assert outputs["momentum_10d"].shape == context["close"].shape
    assert outputs["momentum_20d_sector_neutral"].shape == context["close"].shape
