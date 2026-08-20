from pathlib import Path

from src.memory.retrieve import MemoryRetriever
from src.memory.store import MemoryStore


def test_memory_retriever_supports_legacy_success_filename(tmp_path: Path):
    store = MemoryStore(tmp_path)
    store.save_json("seccussful_patterns.json", [{"formula": "ts_mean(close, 5)"}])
    store.save_json("forbidden_regions.json", [])
    store.save_json("strategic_insights.json", [])
    store.save_json("mining_state.json", {"target_library_size": 3})

    priors = MemoryRetriever().retrieve(store, {"size": 0})

    assert priors["success_patterns"][0]["formula"] == "ts_mean(close, 5)"
    assert priors["mining_state"]["target_library_size"] == 3
