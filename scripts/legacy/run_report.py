from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.library.baseline_library import build_baseline_factor_library
from src.memory.baseline_memory import build_candidate_logs, build_compact_memory
from src.memory.store import MemoryStore
from src.utils.io import load_yaml


def main() -> None:
    train_ic_threshold = 0.005
    valid_ic_threshold = 0.002
    corr_threshold = 0.85
    max_size = 20

    # 1. Load processed daily data
    data_config = load_yaml("configs/data/equities.yaml")

    # 2-9. Generate candidates, evaluate them, admit/reject them, save logs and library
    result = build_baseline_factor_library(
        data_config=data_config,
        train_ic_threshold=train_ic_threshold,
        valid_ic_threshold=valid_ic_threshold,
        corr_threshold=corr_threshold,
        max_size=max_size,
    )

    library = result["library"]
    candidate_logs = build_candidate_logs(result["evaluated"], result["approved"])

    memory_store = MemoryStore("memory")
    memory_store.save_json("candidate_logs.json", candidate_logs)
    memory_store.save_json("factor_library.json", library.to_records())

    # 10. Update memory in a compact AI-agent-friendly form
    memory_payload = build_compact_memory(
        candidate_logs=candidate_logs,
        library_records=library.to_records(),
        config={
            "train_ic_threshold": train_ic_threshold,
            "valid_ic_threshold": valid_ic_threshold,
            "corr_threshold": corr_threshold,
        },
    )
    memory_store.save_json("successful_patterns.json", memory_payload["successful_patterns"])
    memory_store.save_json("forbidden_regions.json", memory_payload["forbidden_regions"])
    memory_store.save_json("strategic_insights.json", memory_payload["strategic_insights"])
    memory_store.save_json("mining_state.json", memory_payload["mining_state"])

    print("Workflow complete.")
    print("Saved candidate logs: memory/candidate_logs.json")
    print("Saved factor library: memory/factor_library.json")
    print("Saved memory files:")
    print("- memory/successful_patterns.json")
    print("- memory/forbidden_regions.json")
    print("- memory/strategic_insights.json")
    print("- memory/mining_state.json")
    print(f"Evaluated factors: {len(result['evaluated'])}")
    print(f"Admitted factors: {library.size()}")


if __name__ == "__main__":
    main()
