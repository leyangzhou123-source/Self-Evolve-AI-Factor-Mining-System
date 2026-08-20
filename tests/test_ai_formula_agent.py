from pathlib import Path

from src.memory.store import MemoryStore
from src.mining.ai_formula_agent import AIFactorFormulaAgent


def test_ai_formula_agent_generates_unique_non_forbidden_candidates():
    agent = AIFactorFormulaAgent(
        field_pool=["close", "volume", "returns"],
        window_pool=[10, 20, 60, 200, 252],
        seed=1,
    )
    priors = {
        "successful_patterns": [
            {"name": "momentum_20d", "formula": "(close / Delay(close, 20)) - 1"},
        ],
        "forbidden_regions": [
            {"formula": "(close / Delay(close, 10)) - 1"},
        ],
        "factor_library": [
            {"formula": "TsRank(close, 252)"},
        ],
    }

    candidates = agent.generate(n=8, priors=priors)

    assert len(candidates) == 8
    formulas = [item["formula"] for item in candidates]
    assert len(formulas) == len(set(formulas))
    assert "(close / Delay(close, 10)) - 1" not in formulas
    assert "TsRank(close, 252)" not in formulas


def test_ai_formula_agent_updates_memory(tmp_path):
    agent = AIFactorFormulaAgent(
        field_pool=["close", "volume", "returns"],
        window_pool=[10, 20, 60, 200, 252],
        seed=2,
    )
    priors = {
        "successful_patterns": [{"name": "momentum_20d", "formula": "(close / Delay(close, 20)) - 1"}],
        "forbidden_regions": [],
        "factor_library": [],
    }
    candidates = agent.generate(n=5, priors=priors)
    summary = agent.update_memory(candidates=candidates, priors=priors, memory_dir=tmp_path)
    tmp_path = Path(tmp_path)

    assert summary["n_generated"] == 5
    assert (tmp_path / "generated_candidates.json").exists()
    assert (tmp_path / "last_generation_summary.json").exists()
    assert (tmp_path / "mining_state.json").exists()
    assert not (tmp_path / "strategic_insights.json").exists()


def test_ai_formula_agent_reads_recent_validation_as_watchlist_repair_seeds(tmp_path):
    store = MemoryStore(tmp_path)
    store.save_json(
        "validation_trajectories.json",
        [
            {
                "run_id": "2018-01-01_old_batch",
                "formula": "old_formula",
                "lesson": "too old for generation context",
            },
            {
                "run_id": "2025-01-01_recent_batch",
                "candidate": {"formula": "recent_formula", "name": "recent", "family": "momentum"},
                "final_decision": {"status": "watchlist"},
                "yearly_objective": {"year_ic": 0.007},
                "lesson": "recent enough for generation context",
            },
            {
                "formula": "undated_formula",
                "lesson": "undated records are not exposed to the AI",
            },
        ],
    )

    agent = AIFactorFormulaAgent(
        field_pool=["close", "volume", "returns"],
        window_pool=[10, 20, 60, 200, 252],
        seed=3,
    )
    priors = agent.load_priors(tmp_path)

    assert "validation_trajectories" not in priors
    formulas = [item["formula"] for item in priors["watchlist_repair_seeds"]]
    assert formulas == ["recent_formula"]


def test_openai_prompt_emphasizes_forbidden_hints_and_watchlist_repairs():
    agent = AIFactorFormulaAgent(
        field_pool=["close", "volume", "returns"],
        window_pool=[10, 20, 60],
        seed=4,
    )
    prompt = agent._build_openai_prompt(
        n=2,
        priors={
            "successful_patterns": [],
            "forbidden_regions": [
                {
                    "formula": "CsRank(returns)",
                    "reason": "high_correlation",
                    "avoid_hints": ["avoid plain return rank"],
                }
            ],
                "watchlist_repair_seeds": [{"formula": "Delay(CsRank(returns), 1)", "lesson": "repair this"}],
                "factor_library": [],
            },
        )

    assert "forbidden regions as high-priority search guidance" in prompt
    assert "avoid_hints" in prompt
    assert "Watchlist repair seeds" in prompt
    assert "repair this" in prompt


def test_ai_formula_agent_starts_with_simple_complexity():
    agent = AIFactorFormulaAgent(
        field_pool=["open", "high", "low", "close", "volume", "returns", "dollar_volume"],
        window_pool=[10, 20, 60],
        seed=7,
    )

    first_batch = agent.generate(n=10, priors={})

    assert first_batch
    assert max(item["complexity_level"] for item in first_batch) <= 2
    assert agent._max_complexity({}) == 2


def test_ai_formula_agent_unlocks_complexity_after_library_growth():
    agent = AIFactorFormulaAgent(
        field_pool=["open", "high", "low", "close", "volume", "returns", "dollar_volume"],
        window_pool=[10, 20, 60],
        seed=8,
    )
    priors = {
        "successful_patterns": [{"formula": f"f_{idx}"} for idx in range(3)],
        "generated_candidates": [{"formula": "already_generated"}],
    }

    candidates = agent.generate(n=20, priors=priors)

    assert candidates
    assert agent._max_complexity(priors) == 6
    assert max(item["complexity_level"] for item in candidates) >= 3
