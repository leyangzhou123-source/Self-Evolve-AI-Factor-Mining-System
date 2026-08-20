from __future__ import annotations

import pandas as pd

from src.strategy import workflow


def build_mock_market_data() -> pd.DataFrame:
    dates = pd.date_range("2001-01-01", "2020-12-31", freq="B")
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    rows = []

    for date_index, date in enumerate(dates):
        for symbol_index, symbol in enumerate(symbols):
            base = 50.0 + symbol_index * 5.0
            trend = 0.02 * date_index
            seasonal = ((date_index + symbol_index) % 21) / 200.0
            close = base + trend + seasonal
            open_price = close * 0.995
            high = close * 1.01
            low = close * 0.99
            volume = 1_000_000 + symbol_index * 25_000 + (date_index % 50) * 1_000
            returns = 0.0005 + symbol_index * 0.0001 + ((date_index % 10) - 5) * 0.00002
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "returns": returns,
                    "dollar_volume": close * volume,
                }
            )

    return pd.DataFrame(rows)


def test_strategy_workflow_uses_15y_mining_and_5y_backtest(tmp_path, monkeypatch):
    market_data = build_mock_market_data()

    def fake_run_factor_batch(expressions, context, library, admission, strategy_dates=None, cost_bps=5.0):
        evaluated = []
        approved = []
        for index, expression in enumerate(expressions[:2], start=1):
            result = {
                "name": expression.name,
                "formula": expression.formula,
                "train_ic": 0.02 + index * 0.001,
                "valid_ic": 0.01 + index * 0.001,
                "test_ic": 0.005,
                "max_corr": 0.1,
            }
            evaluated.append(result)
            approved.append(result)
        library.admit(approved, target_size=library.max_size)
        return evaluated, approved, []

    generation_counter = {"value": 0}

    def fake_generate(self, n, priors, require_api=False):
        generation_counter["value"] += 1
        suffix = generation_counter["value"]
        return [
            {
                "name": f"ai_momentum_{suffix}",
                "formula": f"(close / Delay(close, {20 if suffix % 2 else 60})) - 1",
                "family": "momentum",
                "rationale": "mock momentum factor",
                "source": "openai_api" if require_api else "exploration",
            },
            {
                "name": f"ai_volume_{suffix}",
                "formula": f"(volume / Mean(volume, {10 if suffix % 2 else 20})) - 1",
                "family": "volume",
                "rationale": "mock volume factor",
                "source": "openai_api" if require_api else "exploration",
            },
        ]

    monkeypatch.setattr(workflow, "run_factor_batch", fake_run_factor_batch)
    monkeypatch.setattr(workflow.AIFactorFormulaAgent, "generate_with_mode", fake_generate)

    result = workflow.build_strategy_workflow(
        market_data=market_data,
        memory_dir=tmp_path / "strategy_memory",
        mining_years=15,
        backtest_years=5,
        candidate_batch_size=2,
        library_size=10,
        require_api=False,
        cost_bps=5.0,
        build_strategy=False,
        use_ai_memory_writers=False,
    )

    split = result["split"]
    backtest = result["backtest"]

    assert split.mining_years == list(range(2001, 2016))
    assert split.backtest_years == list(range(2016, 2021))
    assert len(result["mining_history"]) == 14
    assert result["mining_history"][0]["generation_mode"] == "ai_generation_forward_2y"
    assert result["mining_history"][-1]["generation_mode"] == "ai_generation_forward_2y"
    assert result["library"].size() > 0
    assert backtest["backtest_years"] == list(range(2016, 2021))
    assert backtest["summary"]["status"] == "skipped"
