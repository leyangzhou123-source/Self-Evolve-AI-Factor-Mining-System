from src.library.library_state import build_library_state


class FactorMiningAgent:
    def __init__(self, generator, skill, memory_retriever, memory_distiller=None):
        self.generator = generator
        self.skill = skill
        self.memory_retriever = memory_retriever
        self.memory_distiller = memory_distiller

    def run_one_iteration(self, library, memory_store, n_candidates: int = 10):
        library_state = build_library_state(library)
        priors = self.memory_retriever.retrieve(memory_store, library_state)
        candidates = self.generator.generate(priors=priors, n=n_candidates)
        results = self.skill.evaluate_candidates(candidates, library_state)
        library_updates = library.admit(
            results.get("admitted", []),
            target_size=priors.get("mining_state", {}).get("target_library_size"),
        )
        results["admitted"] = library_updates["admitted"]
        results["replaced"] = library_updates["replaced"]

        if self.memory_distiller is not None:
            distilled = self.memory_distiller.distill(results)
            if distilled["successful_patterns"]:
                memory_store.append_json("successful_patterns.json", distilled["successful_patterns"])
            if distilled["forbidden_regions"]:
                memory_store.append_json("forbidden_regions.json", distilled["forbidden_regions"])
            if distilled["strategic_insights"]:
                memory_store.append_json("strategic_insights.json", distilled["strategic_insights"])

            mining_state = memory_store.load_json("mining_state.json")
            if not isinstance(mining_state, dict):
                mining_state = {}
            mining_state.update(distilled["mining_state"])
            memory_store.save_json("mining_state.json", mining_state)

        return results
