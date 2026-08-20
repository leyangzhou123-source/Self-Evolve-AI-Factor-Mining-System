import random


class CandidateGenerator:
    def __init__(
        self,
        operator_pool: list[str],
        field_pool: list[str],
        window_pool: list[int] | None = None,
        seed: int = 7,
    ):
        self.operator_pool = operator_pool
        self.field_pool = field_pool
        self.window_pool = window_pool or [3, 5, 10, 20]
        self.rng = random.Random(seed)
        self.unary_ops = {"cs_rank", "cs_zscore", "negate"}
        self.window_ops = {"ts_mean", "ts_std", "delta", "ts_rank"}
        self.power_ops = {"signed_power"}
        self.ternary_ops = {"if_else"}

    def _build_formula(self, operator: str, field: str) -> tuple[str, dict]:
        if operator in self.unary_ops:
            return f"{operator}({field})", {}
        if operator in self.window_ops:
            window = self.rng.choice(self.window_pool)
            return f"{operator}({field}, {window})", {"window": window}
        if operator in self.power_ops:
            exponent = self.rng.choice([0.5, 1.5, 2.0])
            return f"{operator}({field}, {exponent})", {"power": exponent}
        if operator in self.ternary_ops:
            window = self.rng.choice(self.window_pool)
            return (
                f"if_else(delta({field}, {window}) > 0, ts_mean({field}, {window}), ts_std({field}, {window}))",
                {"window": window},
            )
        window = self.rng.choice(self.window_pool)
        return f"{operator}({field}, {window})", {"window": window}

    def generate(self, priors=None, n: int = 10):
        priors = priors or {}
        forbidden_formulas = {
            item.get("formula")
            for item in priors.get("forbidden_regions", [])
            if item.get("formula")
        }
        successful_patterns = priors.get("success_patterns", [])

        candidates = []
        attempts = 0
        while len(candidates) < n and attempts < n * 10:
            attempts += 1

            if successful_patterns and self.rng.random() < 0.35:
                prior = self.rng.choice(successful_patterns)
                op = prior.get("operator") or self.rng.choice(self.operator_pool)
                field = prior.get("field") or self.rng.choice(self.field_pool)
            else:
                op = self.rng.choice(self.operator_pool)
                field = self.rng.choice(self.field_pool)

            formula, metadata = self._build_formula(op, field)
            if formula in forbidden_formulas:
                continue

            candidates.append(
                {
                    "name": f"candidate_{len(candidates)}",
                    "formula": formula,
                    "operator": op,
                    "field": field,
                    "priors": priors,
                    **metadata,
                }
            )
        return candidates
