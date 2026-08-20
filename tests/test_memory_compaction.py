from src.memory.baseline_memory import build_candidate_logs, build_compact_memory


def test_compact_memory_builds_expected_sections():
    evaluated = [
        {
            "name": "momentum_20d",
            "formula": "(close / Delay(close, 20)) - 1",
            "train_ic": 0.02,
            "valid_ic": 0.015,
            "test_ic": 0.01,
            "max_corr": 0.2,
        },
        {
            "name": "volume_surge_20d",
            "formula": "(volume / Mean(volume, 20)) - 1",
            "train_ic": -0.01,
            "valid_ic": -0.005,
            "test_ic": 0.0,
            "max_corr": 0.9,
        },
    ]
    approved = [evaluated[0]]
    library_records = [
        {
            "factor_id": "factor_001",
            "name": "momentum_20d",
            "formula": "(close / Delay(close, 20)) - 1",
            "train_ic": 0.02,
            "valid_ic": 0.015,
            "test_ic": None,
            "max_corr": 0.2,
            "status": "admitted",
        }
    ]

    candidate_logs = build_candidate_logs(evaluated, approved)
    memory = build_compact_memory(candidate_logs, library_records, {"train_ic_threshold": 0.005, "valid_ic_threshold": 0.002, "corr_threshold": 0.85})

    assert len(memory["successful_patterns"]) == 1
    assert "successful_components" in memory
    assert len(memory["forbidden_regions"]) == 1
    assert memory["successful_patterns"][0]["name"] == "momentum_20d"
    assert memory["forbidden_regions"][0]["reason"] == "forward_2y_abs_ic_below_reject_threshold"
    assert memory["forbidden_regions"][0]["region_name"] == "volume_relative"
    assert memory["forbidden_regions"][0]["avoid_hints"]
    assert memory["forbidden_regions"][0]["mutation_hints"]
    assert memory["mining_state"]["library_size"] == 1


def test_compact_memory_records_successful_components():
    evaluated = [
        {
            "name": "vol_regime_switch",
            "formula": "IfElse(Greater(Std(returns, 12), Mean(Std(returns, 12), 48)), Neg(CsRank(Delta(close, 3))), Neg(CsRank(returns)))",
            "train_ic": 0.03,
            "valid_ic": 0.02,
            "test_ic": 0.01,
            "max_corr": 0.1,
        }
    ]
    candidate_logs = build_candidate_logs(evaluated, evaluated)
    memory = build_compact_memory(candidate_logs, [], {})

    components = memory["successful_components"]
    assert components
    assert components[0]["component"] == "Greater(Std(returns, 12), Mean(Std(returns, 12), 48))"
    assert components[0]["parallel_operator_suggestions"]
