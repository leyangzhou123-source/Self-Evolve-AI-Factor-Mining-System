import hashlib


def _formula_tokens(formula: str) -> set[str]:
    cleaned = formula.replace("(", " ").replace(")", " ").replace(",", " ")
    return {token for token in cleaned.split() if token}


def _stable_score(formula: str) -> float:
    digest = hashlib.sha256(formula.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


class HeuristicICChecker:
    def __init__(self, ic_threshold: float):
        self.ic_threshold = ic_threshold

    def filter(self, candidates):
        passed = []
        for candidate in candidates:
            score = 0.01 + _stable_score(candidate["formula"]) * 0.12
            prior_bonus = 0.01 if candidate.get("priors", {}).get("success_patterns") else 0.0
            ic = round(score + prior_bonus, 4)
            enriched = dict(candidate)
            enriched["train_ic"] = ic
            enriched["valid_ic"] = round(max(ic - 0.005, 0.0), 4)
            enriched["test_ic"] = round(max(ic - 0.008, 0.0), 4)
            if ic >= self.ic_threshold:
                passed.append(enriched)
            else:
                enriched["rejection_reason"] = "low_ic"
        return passed


class HeuristicCorrelationChecker:
    def __init__(self, corr_threshold: float):
        self.corr_threshold = corr_threshold

    def filter(self, candidates, library_state):
        existing_formulas = library_state.get("formulas", [])
        existing_names = library_state.get("factor_names", [])
        filtered = []

        for candidate in candidates:
            candidate_tokens = _formula_tokens(candidate["formula"])
            pair_corr = {}
            max_corr = 0.0

            for factor_name, formula in zip(existing_names, existing_formulas):
                existing_tokens = _formula_tokens(formula)
                union = candidate_tokens | existing_tokens
                corr = 0.0 if not union else round(len(candidate_tokens & existing_tokens) / len(union), 4)
                pair_corr[factor_name] = corr
                max_corr = max(max_corr, corr)

            enriched = dict(candidate)
            enriched["pair_corr"] = pair_corr
            enriched["max_corr"] = max_corr

            if max_corr < self.corr_threshold:
                filtered.append(enriched)
            else:
                enriched["rejection_reason"] = "high_library_correlation"
        return filtered


class MiningPipeline:
    def __init__(self, ic_checker, corr_checker, deduper, admission):
        self.ic_checker = ic_checker
        self.corr_checker = corr_checker
        self.deduper = deduper
        self.admission = admission

    def run(self, candidates, library_state):
        stage1 = self.ic_checker.filter(candidates)
        stage2 = self.corr_checker.filter(stage1, library_state)
        stage3 = self.deduper.filter(stage2)
        admitted = self.admission.admit(stage3, library_state)
        return {
            "stage1": stage1,
            "stage2": stage2,
            "stage3": stage3,
            "admitted": admitted,
        }
