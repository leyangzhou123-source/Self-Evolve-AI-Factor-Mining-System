from src.library.factor_library import FactorLibrary
from src.library.library_state import build_library_state
from src.memory.store import MemoryStore
from src.memory.distill import MemoryDistiller
from src.memory.retrieve import MemoryRetriever
from src.mining.generator import CandidateGenerator
from src.mining.agent import FactorMiningAgent
from src.mining.admission import AdmissionRule
from src.mining.batch_dedup import BatchDeduplicator
from src.mining.pipeling import HeuristicCorrelationChecker, HeuristicICChecker, MiningPipeline
from src.mining.skill import MiningSkill
from src.utils.io import load_yaml


def main():
    mining_cfg = load_yaml("configs/experiment/mining_run.yaml") or {}
    admission_cfg = load_yaml("configs/mining/admission_rules.yaml") or {}
    operator_cfg = load_yaml("configs/mining/operator_library.yaml") or {}

    operator_pool = []
    for operators in operator_cfg.values():
        operator_pool.extend(operators)

    library = FactorLibrary(max_size=mining_cfg.get("target_library_size"))
    memory = MemoryStore("memory")
    retriever = MemoryRetriever()
    distiller = MemoryDistiller()

    generator = CandidateGenerator(
        operator_pool=operator_pool or ["ts_mean", "ts_std", "delta"],
        field_pool=["close", "volume", "returns"],
    )
    pipeline = MiningPipeline(
        ic_checker=HeuristicICChecker(ic_threshold=admission_cfg.get("ic_threshold", 0.02)),
        corr_checker=HeuristicCorrelationChecker(corr_threshold=admission_cfg.get("corr_threshold", 0.7)),
        deduper=BatchDeduplicator(corr_threshold=admission_cfg.get("corr_threshold", 0.7)),
        admission=AdmissionRule(
            train_ic_threshold=admission_cfg.get("ic_threshold", 0.02),
            valid_ic_threshold=max(admission_cfg.get("ic_threshold", 0.02) - 0.005, 0.0),
            corr_threshold=admission_cfg.get("corr_threshold", 0.7),
        ),
    )
    skill = MiningSkill(pipeline)

    memory.save_json(
        "mining_state.json",
        {
            "target_library_size": mining_cfg.get("target_library_size", 30),
            "n_iterations": mining_cfg.get("n_iterations", 20),
            "batch_size": mining_cfg.get("batch_size", 50),
        },
    )

    agent = FactorMiningAgent(
        generator=generator,
        skill=skill,
        memory_retriever=retriever,
        memory_distiller=distiller,
    )

    n_iterations = mining_cfg.get("n_iterations", 3)
    batch_size = mining_cfg.get("batch_size", 10)

    print("Starting FactorMiner skeleton run...")
    for iteration in range(1, n_iterations + 1):
        results = agent.run_one_iteration(library, memory, n_candidates=batch_size)
        admitted = results.get("admitted", [])
        print(
            f"iteration={iteration} "
            f"generated={batch_size} "
            f"stage1={len(results.get('stage1', []))} "
            f"stage2={len(results.get('stage2', []))} "
            f"stage3={len(results.get('stage3', []))} "
            f"admitted={len(admitted)} "
            f"library_size={library.size()}"
        )

        if library.size() >= mining_cfg.get("target_library_size", 30):
            break

    state = build_library_state(library)
    print("Final library state:")
    print(state)


if __name__ == "__main__":
    main()
