class BatchDeduplicator:
    def __init__(self, corr_threshold: float):
        self.corr_threshold = corr_threshold

    def filter(self, candidates):
        kept = []
        for c in candidates:
            too_similar = False
            for kept_candidate in kept:
                if c.get("formula") == kept_candidate.get("formula"):
                    too_similar = True
                    break

                pair_corr = c.get("pair_corr", {}).get(kept_candidate["name"], 0)
                if abs(pair_corr) > self.corr_threshold:
                    too_similar = True
                    break
            if not too_similar:
                kept.append(c)
        return kept
