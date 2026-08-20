import pandas as pd

from src.data.panel import build_panel_context
from src.evaluation.batches import build_yearly_batches
from src.evaluation.factor_evaluator import BatchFactorEvaluator
from src.factors.expression import FactorExpression


def test_build_yearly_batches_uses_train_valid_test_splits():
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="B")
    batches = build_yearly_batches(dates)

    assert len(batches) == 1
    batch = batches[0]
    assert len(batch["train_dates"]) > len(batch["valid_dates"])
    assert len(batch["test_dates"]) > 0


def test_batch_factor_evaluator_returns_split_ics():
    dates = pd.date_range("2024-01-01", periods=260, freq="B")
    rows = []
    for idx, date in enumerate(dates, start=1):
        momentum = float(idx)
        rows.extend(
            [
                {"date": date, "symbol": "AAA", "close": 100 + momentum, "volume": 1000, "returns": 0.003, "open": 0, "high": 0, "low": 0, "dollar_volume": 0},
                {"date": date, "symbol": "BBB", "close": 100 + momentum * 0.5, "volume": 900, "returns": 0.001, "open": 0, "high": 0, "low": 0, "dollar_volume": 0},
                {"date": date, "symbol": "CCC", "close": 100 - momentum * 0.3, "volume": 800, "returns": -0.001, "open": 0, "high": 0, "low": 0, "dollar_volume": 0},
            ]
        )

    context = build_panel_context(pd.DataFrame(rows))
    expression = FactorExpression(name="momentum_20d", formula="close / Delay(close, 20) - 1")
    result = BatchFactorEvaluator().evaluate_factor(expression, context)

    assert result["train_ic"] is not None
    assert result["valid_ic"] is not None
    assert result["test_ic"] is not None
    assert result["signal"].shape == context["close"].shape
