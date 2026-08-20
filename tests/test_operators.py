import pandas as pd

from src.factors.compiler import FactorCompiler
from src.factors.expression import FactorExpression
from src.factors.evaluator import FactorEvaluator
from src.operators.cross_sectional import cs_rank, neutralize_sector, winsorize, zscore
from src.operators.time_series import delay, delta, ts_mean, ts_rank, ts_std
from src.operators.registry import build_operator_registry


def test_time_series_operators_basic_behavior():
    series = pd.Series([1.0, 2.0, 4.0, 7.0])

    assert delay(series, 1).iloc[-1] == 4.0
    assert delta(series, 1).iloc[-1] == 3.0
    assert ts_mean(series, 2).iloc[-1] == 5.5
    assert round(float(ts_std(series, 2).iloc[-1]), 6) == round(float(pd.Series([4.0, 7.0]).std()), 6)
    assert ts_rank(series, 3).iloc[-1] == 1.0


def test_cross_sectional_operators_basic_behavior():
    df = pd.DataFrame(
        [[1.0, 2.0, 100.0], [2.0, 4.0, 8.0]],
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
        columns=["A", "B", "C"],
    )
    sectors = {"A": "tech", "B": "tech", "C": "energy"}

    ranked = cs_rank(df)
    clipped = winsorize(df, lower=0.1, upper=0.9)
    standardized = zscore(df)
    neutralized = neutralize_sector(df, sectors)

    assert ranked.loc[pd.Timestamp("2024-01-01"), "C"] == 1.0
    assert clipped.loc[pd.Timestamp("2024-01-01"), "C"] < 100.0
    assert round(float(standardized.loc[pd.Timestamp("2024-01-02")].mean()), 6) == 0.0
    assert round(float(neutralized.loc[pd.Timestamp("2024-01-01"), "A"] + neutralized.loc[pd.Timestamp("2024-01-01"), "B"]), 6) == 0.0


def test_expanded_operator_formula_compiles_and_evaluates():
    dates = pd.date_range("2024-01-01", periods=80, freq="B")
    context = {}
    for field, base in {
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "volume": 1000.0,
        "returns": 0.001,
        "dollar_volume": 100000.0,
    }.items():
        context[field] = pd.DataFrame(
            {
                "AAA": [base + idx * 0.10 for idx in range(len(dates))],
                "BBB": [base + idx * 0.05 for idx in range(len(dates))],
                "CCC": [base - idx * 0.03 for idx in range(len(dates))],
            },
            index=dates,
        )

    expression = FactorExpression(
        name="paper_style_regime_formula",
        formula=(
            "IfElse("
            "Greater(Std(returns, 12), Mean(Std(returns, 12), 48)), "
            "Neg(CsRank(Delta(close, 3))), "
            "Neg(CsRank(Div(Sub(close, low), Add(Sub(high, low), 0.0001))))"
            ")"
        ),
    )
    evaluator = FactorEvaluator(FactorCompiler(build_operator_registry()))
    signal = evaluator.evaluate(expression, context)

    assert signal.shape == context["close"].shape
    assert signal.index.equals(context["close"].index)
    assert signal.columns.equals(context["close"].columns)
