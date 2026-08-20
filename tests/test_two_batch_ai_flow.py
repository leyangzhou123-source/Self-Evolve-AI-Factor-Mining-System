from pathlib import Path

from src.memory.store import MemoryStore
from src.mining.ai_formula_agent import AIFactorFormulaAgent


def test_ai_generator_reads_and_updates_memory_round_trip(tmp_path: Path):
    store = MemoryStore(tmp_path)
    store.save_json("successful_patterns.json", [{"name": "momentum_20d", "formula": "(close / Delay(close, 20)) - 1"}])
    store.save_json("forbidden_regions.json", [{"formula": "(close / Delay(close, 10)) - 1"}])
    store.save_json("strategic_insights.json", [])
    store.save_json("mining_state.json", {"library_size": 1})
    store.save_json("factor_library.json", [{"name": "momentum_200d", "formula": "(close / Delay(close, 200)) - 1"}])

    agent = AIFactorFormulaAgent(field_pool=["close", "volume", "returns"], window_pool=[10, 20, 60, 200, 252], seed=3)
    priors = agent.load_priors(tmp_path)
    candidates = agent.generate(n=6, priors=priors)
    summary = agent.update_memory(candidates, priors, memory_dir=tmp_path)

    assert priors["successful_patterns"]
    assert summary["n_generated"] == 6
    assert (tmp_path / "generated_candidates.json").exists()
    assert (tmp_path / "last_generation_summary.json").exists()
