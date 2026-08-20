import pandas as pd

from src.backtest.engine import BacktestEngine


def test_backtest_engine_uses_lagged_weights():
    weights = pd.DataFrame(
        [[1.0, 0.0], [0.5, 0.5]],
        columns=["A", "B"],
    )
    returns = pd.DataFrame(
        [[0.01, 0.00], [0.02, -0.01]],
        columns=["A", "B"],
    )

    pnl = BacktestEngine().run(weights, returns)

    assert pnl.iloc[0] == 0.0
    assert round(float(pnl.iloc[1]), 6) == 0.02
