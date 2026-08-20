class MemoryRetriever:
    def retrieve(self, memory_store, library_state):
        success = memory_store.load_json("successful_patterns.json")
        if not success:
            success = memory_store.load_json("seccussful_patterns.json")
        forbidden = memory_store.load_json("forbidden_regions.json")
        strategic = memory_store.load_json("strategic_insights.json")
        mining_state = memory_store.load_json("mining_state.json")
        return {
            "success_patterns": success[-5:],
            "forbidden_regions": forbidden[-5:],
            "strategic_insights": strategic[-5:],
            "mining_state": mining_state if isinstance(mining_state, dict) else {},
            "library_size": library_state.get("size", 0),
        }
