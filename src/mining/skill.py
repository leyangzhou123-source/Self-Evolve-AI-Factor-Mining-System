class MiningSkill:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def evaluate_candidates(self, candidates, library_state):
        return self.pipeline.run(candidates, library_state)