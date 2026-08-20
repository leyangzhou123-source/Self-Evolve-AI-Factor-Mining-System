from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import load_market_data
from src.data.panel import build_panel_context
from src.evaluation.batches import build_yearly_batches
from src.evaluation.factor_evaluator import BatchFactorEvaluator
from src.factors.baseline import build_baseline_factors
from src.factors.expression import FactorExpression
from src.library.factor_library import FactorLibrary
from src.memory.baseline_memory import build_candidate_logs, build_compact_memory
from src.memory.store import MemoryStore
from src.mining.ai_formula_agent import AIFactorFormulaAgent
from src.mining.admission import AdmissionRule
from src.utils.io import load_yaml


def subset_context_to_dates(context: dict[str, object], dates) -> dict[str, object]:
    batch_context = {}
    for key, value in context.items():
        if hasattr(value, "reindex") and hasattr(value, "index"):
            try:
                batch_context[key] = value.reindex(dates)
                continue
            except Exception:
                pass
        batch_context[key] = value
    return batch_context


def run_factor_batch(expressions, context, library, admission):
    evaluator = BatchFactorEvaluator()
    evaluated = []
    approved = []

    for expression in expressions:
        result = evaluator.evaluate_factor(expression, context, library.signal_map())
        evaluated.append(result)
        accepted = admission.admit([result], {})
        if accepted:
            approved.extend(accepted)
            library.admit(accepted, target_size=library.max_size)

    return evaluated, approved


def write_memory_bundle(memory_dir: Path, evaluated: list[dict], approved: list[dict], library: FactorLibrary, config: dict):
    memory_store = MemoryStore(memory_dir)
    candidate_logs = build_candidate_logs(evaluated, approved)
    memory_store.save_json("candidate_logs.json", candidate_logs)
    memory_store.save_json("factor_library.json", library.to_records())
    memory_payload = build_compact_memory(candidate_logs, library.to_records(), config)
    memory_store.save_json("successful_patterns.json", memory_payload["successful_patterns"])
    memory_store.save_json("forbidden_regions.json", memory_payload["forbidden_regions"])
    memory_store.save_json("strategic_insights.json", memory_payload["strategic_insights"])
    memory_store.save_json("mining_state.json", memory_payload["mining_state"])
    return candidate_logs


def main() -> None:
    data_config = load_yaml("configs/data/equities.yaml") or {}
    market_data = load_market_data(data_config)
    context = build_panel_context(market_data)
    batches = build_yearly_batches(context["close"].index)
    if len(batches) < 2:
        raise RuntimeError("Need at least two yearly batches to run the two-batch AI test.")

    memory_dir = Path("memory/two_batch_test")
    if memory_dir.exists():
        shutil.rmtree(memory_dir)
    memory_dir.mkdir(parents=True, exist_ok=True)

    admission = AdmissionRule(train_ic_threshold=0.005, valid_ic_threshold=0.002, corr_threshold=0.85)
    config = {"train_ic_threshold": 0.005, "valid_ic_threshold": 0.002, "corr_threshold": 0.85}

    batch1 = batches[0]
    batch1_dates = batch1["train_dates"].union(batch1["valid_dates"]).union(batch1["test_dates"])
    batch1_context = subset_context_to_dates(context, batch1_dates)
    library = FactorLibrary(max_size=20)

    print(f"Batch 1: {batch1['batch_id']}")
    initial_expressions = build_baseline_factors()
    batch1_evaluated, batch1_approved = run_factor_batch(initial_expressions, batch1_context, library, admission)
    batch1_logs = write_memory_bundle(memory_dir, batch1_evaluated, batch1_approved, library, config)
    print(f"Initial factors evaluated: {len(batch1_evaluated)}")
    print(f"Initial factors admitted: {len(batch1_approved)}")

    agent = AIFactorFormulaAgent(
        field_pool=["close", "volume", "returns"],
        window_pool=[10, 20, 60, 200, 252],
    )
    priors = agent.load_priors(memory_dir)
    generated = agent.generate_with_mode(n=50, priors=priors, require_api=True)
    summary = agent.update_memory(candidates=generated, priors=priors, memory_dir=memory_dir)

    print("\nAI reviewed batch 1 results and updated memory.")
    print(f"Generated new formulas: {len(generated)}")
    print(f"Generation summary: {summary}")
    print(f"Generation sources: {sorted({item.get('source') for item in generated})}")

    batch2 = batches[1]
    batch2_dates = batch2["train_dates"].union(batch2["valid_dates"]).union(batch2["test_dates"])
    batch2_context = subset_context_to_dates(context, batch2_dates)

    generated_expressions = [
        FactorExpression(name=item["name"], formula=item["formula"], metadata={"family": item.get("family"), "source": item.get("source")})
        for item in generated
    ]
    batch2_evaluated, batch2_approved = run_factor_batch(generated_expressions, batch2_context, library, admission)
    batch2_logs = write_memory_bundle(memory_dir, batch2_evaluated, batch2_approved, library, config)

    print(f"\nBatch 2: {batch2['batch_id']}")
    print(f"AI-generated factors evaluated: {len(batch2_evaluated)}")
    print(f"AI-generated factors admitted: {len(batch2_approved)}")

    print("\nFinal evaluation")
    print(f"Batch 1 admitted count: {len(batch1_approved)}")
    print(f"Batch 2 admitted count: {len(batch2_approved)}")
    print(f"Current library size: {library.size()}")
    print("Top admitted factors in library:")
    for record in library.to_records()[:10]:
        print(
            f"- {record['factor_id']} | {record['name']} | "
            f"train_ic={record['train_ic']} | valid_ic={record['valid_ic']} | "
            f"test_ic={record['test_ic']} | max_corr={record['max_corr']} | status={record['status']}"
        )

    print("\nLast 5 AI candidate logs from batch 2:")
    for row in batch2_logs[:5]:
        print(json.dumps(row))

    print(f"\nMemory test directory: {memory_dir}")


if __name__ == "__main__":
    main()
