from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import random
import re
from pathlib import Path
import urllib.error
import urllib.request

from src.memory.store import MemoryStore
from src.utils.env import Env


class AIFactorFormulaAgent:
    """Memory-guided factor formula generator.

    This is an agent-style generator for the current repo stage: it reads compact
    memory, respects the operator layer we have built, mutates successful patterns,
    avoids forbidden regions, and emits a batch of candidate formulas plus short
    rationales for downstream evaluation.
    """

    def __init__(
        self,
        field_pool: list[str],
        window_pool: list[int],
        seed: int = 17,
    ):
        self.field_pool = field_pool
        self.window_pool = window_pool
        self.rng = random.Random(seed)
        self.api_key = Env.get("OPENAI_API_KEY")
        self.model = Env.get("OPENAI_MODEL")
        self.generation_timeout_seconds = self._env_int("OPENAI_GENERATION_TIMEOUT_SECONDS", 60)
        self.advice_timeout_seconds = self._env_int("OPENAI_ADVICE_TIMEOUT_SECONDS", 15)
        self.forbidden_region_timeout_seconds = self._env_int("OPENAI_FORBIDDEN_REGION_TIMEOUT_SECONDS", 45)

        self.base_templates = [
            {
                "family": "momentum",
                "template": "Sub(Div(close, Delay(close, {w})), 1)",
                "rationale": "price momentum over {w} trading days",
                "required_fields": ["close"],
                "complexity_level": 1,
            },
            {
                "family": "reversal",
                "template": "Neg(Div(Delta(close, {w}), Delay(close, {w})))",
                "rationale": "price reversal over {w} trading days",
                "required_fields": ["close"],
                "complexity_level": 1,
            },
            {
                "family": "volatility",
                "template": "Neg(Std(returns, {w}))",
                "rationale": "prefer lower realized volatility over {w} trading days",
                "required_fields": ["returns"],
                "complexity_level": 1,
            },
            {
                "family": "volume",
                "template": "Sub(Div(volume, Mean(volume, {w})), 1)",
                "rationale": "volume surge relative to its {w}-day mean",
                "required_fields": ["volume"],
                "complexity_level": 1,
            },
            {
                "family": "trend",
                "template": "TsRank(close, {w})",
                "rationale": "price location within its trailing {w}-day range proxy",
                "required_fields": ["close"],
                "complexity_level": 1,
            },
            {
                "family": "return_mean",
                "template": "Mean(returns, {w})",
                "rationale": "average return over {w} trading days",
                "required_fields": ["returns"],
                "complexity_level": 1,
            },
            {
                "family": "return_rank",
                "template": "TsRank(returns, {w})",
                "rationale": "return rank relative to its own trailing {w}-day history",
                "required_fields": ["returns"],
                "complexity_level": 1,
            },
            {
                "family": "price_delta",
                "template": "Delta(close, {w})",
                "rationale": "raw price change over {w} trading days",
                "required_fields": ["close"],
                "complexity_level": 1,
            },
            {
                "family": "moving_average_gap",
                "template": "Sub(Div(close, Mean(close, {w})), 1)",
                "rationale": "price gap versus its {w}-day moving average",
                "required_fields": ["close"],
                "complexity_level": 1,
            },
            {
                "family": "volume_delta",
                "template": "Delta(volume, {w})",
                "rationale": "raw volume change over {w} trading days",
                "required_fields": ["volume"],
                "complexity_level": 1,
            },
            {
                "family": "price_range",
                "template": "Div(Sub(close, low), Add(Sub(high, low), 0.0001))",
                "rationale": "close location inside the daily high-low range",
                "required_fields": ["close", "high", "low"],
                "complexity_level": 2,
            },
            {
                "family": "gap_reversal",
                "template": "Neg(Div(Sub(open, Delay(close, 1)), Add(Delay(close, 1), 0.0001)))",
                "rationale": "overnight gap reversal using only delayed prior close as reference",
                "required_fields": ["open", "close"],
                "complexity_level": 2,
            },
            {
                "family": "liquidity_efficiency",
                "template": "Div(Mean(returns, {w}), Add(Mean(dollar_volume, {w}), 1))",
                "rationale": "return drift scaled by average traded dollar volume over {w} days",
                "required_fields": ["returns", "dollar_volume"],
                "complexity_level": 2,
            },
            {
                "family": "volume_price_divergence",
                "template": "Sub(CsRank(Delta(volume, {w})), CsRank(Delta(close, {w})))",
                "rationale": "divergence between volume acceleration and price movement over {w} days",
                "required_fields": ["volume", "close"],
                "complexity_level": 3,
            },
            {
                "family": "trend_regression",
                "template": "Mul(Slope(close, {w}), Rsquare(close, {w}))",
                "rationale": "trend slope confirmed by regression fit over {w} days",
                "required_fields": ["close"],
                "complexity_level": 3,
            },
            {
                "family": "regime_reversal",
                "template": "IfElse(Greater(Std(returns, 12), Mean(Std(returns, 12), 48)), Neg(CsRank(Delta(close, 3))), Neg(CsRank(Div(Sub(close, low), Add(Sub(high, low), 0.0001)))))",
                "rationale": "switches reversal logic when realized volatility is above its medium-term baseline",
                "required_fields": ["returns", "close", "high", "low"],
                "complexity_level": 4,
            },
            {
                "family": "amount_efficiency",
                "template": "Neg(CsRank(Div(returns, Add(dollar_volume, 1))))",
                "rationale": "return impact relative to traded dollar volume",
                "required_fields": ["returns", "dollar_volume"],
                "complexity_level": 3,
            },
            {
                "family": "higher_moment",
                "template": "Neg(Mul(CsRank(Delta(close, {w})), CsRank(Kurt(returns, 24))))",
                "rationale": "penalizes price acceleration when return distribution is unusually fat-tailed",
                "required_fields": ["close", "returns"],
                "complexity_level": 4,
            },
        ]
        self.wrapper_templates = [
            {
                "name": "cross_sectional_rank",
                "template": "CsRank({expr})",
                "rationale": "rank the raw signal cross-sectionally to stabilize scale",
                "complexity_level": 2,
            },
            {
                "name": "zscore",
                "template": "ZScore({expr})",
                "rationale": "standardize the raw signal across stocks",
                "complexity_level": 2,
            },
            {
                "name": "winsorized",
                "template": "Winsorize({expr})",
                "rationale": "clip cross-sectional outliers before evaluation",
                "complexity_level": 2,
            },
            {
                "name": "sector_neutral",
                "template": "NeutralizeSector({expr}, sector_map)",
                "rationale": "remove coarse sector effects from the raw signal",
                "complexity_level": 3,
            },
        ]

    def load_priors(self, memory_dir: str | Path = "memory") -> dict[str, object]:
        store = MemoryStore(memory_dir)
        success = store.load_json("successful_patterns.json")
        forbidden = store.load_json("forbidden_regions.json")
        region_correlations = store.load_json("region_correlations.json")
        operator_stats = store.load_json("operator_stats.json")
        generated_candidates = store.load_json("generated_candidates.json")
        trajectories = store.load_json("validation_trajectories.json")
        recent_trajectories = self._recent_validation_trajectories(trajectories)
        return {
            "successful_patterns": success if isinstance(success, list) else [],
            "forbidden_regions": forbidden if isinstance(forbidden, list) else [],
            "region_correlations": region_correlations if isinstance(region_correlations, list) else [],
            "operator_stats": operator_stats if isinstance(operator_stats, dict) else {},
            "generated_candidates": generated_candidates if isinstance(generated_candidates, list) else [],
            "watchlist_repair_seeds": self._watchlist_repair_seeds(recent_trajectories),
        }

    def load_layer2_priors(self, memory_dir: str | Path = "memory") -> dict[str, object]:
        priors = self.load_priors(memory_dir)
        store = MemoryStore(memory_dir)
        trajectories = store.load_json("validation_trajectories.json")
        priors["validation_trajectories"] = self._recent_validation_trajectories(trajectories)
        return priors

    def update_memory(
        self,
        candidates: list[dict],
        priors: dict | None = None,
        memory_dir: str | Path = "memory",
    ) -> dict[str, object]:
        priors = priors or {}
        store = MemoryStore(memory_dir)

        generation_summary = {
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_generated": len(candidates),
            "n_memory_seeded": sum(1 for item in candidates if item.get("source") == "memory_mutation"),
            "n_exploration": sum(1 for item in candidates if item.get("source") == "exploration"),
            "generation_buckets": self._bucket_counts(candidates),
            "top_family": self._top_family(candidates),
            "successful_patterns_seen": len(priors.get("successful_patterns", [])),
            "forbidden_regions_seen": len(priors.get("forbidden_regions", [])),
            "region_correlations_seen": len(priors.get("region_correlations", [])),
            "generated_candidates_seen": len(priors.get("generated_candidates", [])),
            "complexity_level": self._max_complexity(priors),
        }

        mining_state = store.load_json("mining_state.json")
        if not isinstance(mining_state, dict):
            mining_state = {}
        mining_state.update(
            {
                "last_generation_at_utc": generation_summary["updated_at_utc"],
                "last_generation_count": generation_summary["n_generated"],
                "last_generation_top_family": generation_summary["top_family"],
                    "last_generation_memory_seeded": generation_summary["n_memory_seeded"],
                    "last_generation_exploration": generation_summary["n_exploration"],
                    "last_generation_buckets": generation_summary["generation_buckets"],
                    "last_generation_complexity_level": generation_summary["complexity_level"],
                }
            )
        store.save_json("mining_state.json", mining_state)

        store.save_json("generated_candidates.json", candidates)
        store.save_json("last_generation_summary.json", generation_summary)
        return generation_summary

    def generate(self, n: int = 20, priors: dict | None = None) -> list[dict]:
        return self.generate_with_mode(n=n, priors=priors, require_api=False)

    def suggest_after_evaluation(self, candidate_logs: list[dict], require_api: bool = False) -> dict[str, dict]:
        """Return optional AI-written suggestions without changing evaluation facts."""
        if not self.api_key or not self.model:
            if require_api:
                raise RuntimeError("Missing OPENAI_API_KEY or OPENAI_MODEL in environment.")
            return {}

        prompt = (
            "You are reviewing evaluated alpha factor candidates.\n"
            "Only write suggestions. Do not change metrics, pass/fail status, formulas, or library decisions.\n"
            "Return a JSON object keyed by candidate name. Each value may contain summary, avoid_hints, suggested_next_mutations, and failure_region_guess.\n"
            f"Evaluated candidates: {json.dumps(candidate_logs[:20])}\n"
        )
        payload = {"model": self.model, "input": prompt}
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.advice_timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
            suggestions = json.loads(self._extract_response_text(body).strip())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
            if require_api:
                raise
            return {}
        if not isinstance(suggestions, dict):
            return {}
        return {
            name: value
            for name, value in suggestions.items()
            if isinstance(name, str) and isinstance(value, dict)
        }

    def write_success_knowledge(
        self,
        candidate_logs: list[dict],
        memory_context: dict | None = None,
        require_api: bool = False,
    ) -> dict[str, list]:
        """Let AI write only positive distilled knowledge files.

        The returned payload is intentionally limited to successful_patterns and
        successful_components. Constraints such as forbidden regions and
        correlation clusters are produced by deterministic code.
        """
        admitted = [item for item in candidate_logs if item.get("status") in {"admitted", "admitted_core"}]
        if not admitted:
            return {}
        memory_context = memory_context or {}
        if not self.api_key or not self.model:
            if require_api:
                raise RuntimeError("Missing OPENAI_API_KEY or OPENAI_MODEL in environment.")
            return {}

        prompt = (
            "You are distilling positive reusable knowledge from admitted alpha factors.\n"
            "Only write short advisory text for deterministic successful_patterns. Do not write forbidden regions, components, pass/fail decisions, metrics, or formulas.\n"
            "Return valid JSON object with key successful_patterns and optional empty successful_components.\n"
            "Each successful_patterns item must identify an existing pattern by pattern_id, name, formula, or region.region_name, and include ai_include_area.\n"
            "ai_include_area must be one or two concise sentences about what future formulas should include. Do not include metrics or new facts.\n"
            "Preserve the factual metrics provided; do not invent stronger evidence.\n"
            f"Admitted candidates: {json.dumps(admitted[:20])}\n"
            f"Existing successful_patterns: {json.dumps(memory_context.get('successful_patterns', [])[:20])}\n"
            f"Existing forbidden_regions: {json.dumps(memory_context.get('forbidden_regions', [])[:20])}\n"
            f"Recent validation_trajectories: {json.dumps(memory_context.get('validation_trajectories', [])[:30])}\n"
            f"Operator stats: {json.dumps(memory_context.get('operator_stats', {}))[:5000]}\n"
        )
        payload = {"model": self.model, "input": prompt}
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.advice_timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
            distilled = json.loads(self._extract_response_text(body).strip())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
            if require_api:
                raise
            return {}

        if not isinstance(distilled, dict):
            return {}
        return {
            "successful_patterns": self._validated_distilled_list(distilled.get("successful_patterns"), "ai"),
            "successful_components": self._validated_distilled_list(distilled.get("successful_components"), "ai"),
        }

    def write_forbidden_regions(
        self,
        candidate_logs: list[dict],
        memory_context: dict | None = None,
        require_api: bool = False,
    ) -> list[dict]:
        """Let AI summarize rejected formulas into semantic forbidden regions."""
        rejected = [item for item in candidate_logs if item.get("status") == "rejected"]
        if not rejected:
            return []
        memory_context = memory_context or {}
        if not self.api_key or not self.model:
            if require_api:
                raise RuntimeError("Missing OPENAI_API_KEY or OPENAI_MODEL in environment.")
            return []

        prompt = (
            "You are writing short exclusion advice for deterministic forbidden factor regions.\n"
            "Use only rejected candidates as evidence. Do not mark watchlist, regime_watchlist, conditional_core, or admitted_core formulas as forbidden.\n"
            "Do not change metrics, candidate status, formulas, or pass/fail decisions.\n"
            "Return valid JSON list. Each item must identify a region by region_name or examples and include ai_avoid_area.\n"
            "ai_avoid_area must be one or two concise sentences about what future formulas should exclude. Do not include metrics or new facts.\n"
            f"Rejected candidates: {json.dumps(rejected[:40])}\n"
            f"Existing forbidden_regions: {json.dumps(memory_context.get('forbidden_regions', [])[:30])}\n"
            f"Successful_patterns to avoid banning: {json.dumps(memory_context.get('successful_patterns', [])[:20])}\n"
            f"Recent validation_trajectories: {json.dumps(memory_context.get('validation_trajectories', [])[:40])}\n"
            f"Watchlist candidates for caution but not banning: {json.dumps([item for item in candidate_logs if item.get('status') == 'watchlist'][:20])}\n"
        )
        payload = {"model": self.model, "input": prompt}
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.forbidden_region_timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
            regions = json.loads(self._extract_response_text(body).strip())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
            if require_api:
                raise
            return []
        return self._validated_forbidden_regions(regions)

    def write_constraint_advice(
        self,
        forbidden_regions: list[dict],
        correlation_clusters: list[dict],
        require_api: bool = False,
    ) -> dict[str, dict]:
        """Let AI write only advisory text for deterministic constraints."""
        if not forbidden_regions and not correlation_clusters:
            return {}
        if not self.api_key or not self.model:
            if require_api:
                raise RuntimeError("Missing OPENAI_API_KEY or OPENAI_MODEL in environment.")
            return {}

        prompt = (
            "You are adding advisory notes to deterministic factor-mining constraints.\n"
            "Do not create, delete, rename, or reclassify forbidden regions or correlation clusters.\n"
            "Do not change metrics, evidence, status, members, thresholds, formulas, or deterministic hints.\n"
            "For forbidden regions, only write the area that should be avoided.\n"
            "For correlation clusters, only write a list of components that should be used to escape or complement the cluster.\n"
            "Return valid JSON object with keys forbidden_region_advice and correlation_cluster_advice.\n"
            "forbidden_region_advice must be keyed by region_id; each value may only contain ai_avoid_area.\n"
            "ai_avoid_area must be one or two concise sentences about what future formulas should exclude.\n"
            "correlation_cluster_advice must be keyed by cluster_id; each value may contain ai_components_to_use and ai_component_rationale.\n"
            f"Deterministic forbidden regions: {json.dumps(forbidden_regions[:20])}\n"
            f"Deterministic correlation clusters: {json.dumps(correlation_clusters[:20])}\n"
        )
        payload = {"model": self.model, "input": prompt}
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.advice_timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
            advice = json.loads(self._extract_response_text(body).strip())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
            if require_api:
                raise
            return {}

        if not isinstance(advice, dict):
            return {}
        return {
            "forbidden_region_advice": self._validated_advice_map(
                advice.get("forbidden_region_advice"),
                allowed_keys={"ai_avoid_area"},
            ),
            "correlation_cluster_advice": self._validated_advice_map(
                advice.get("correlation_cluster_advice"),
                allowed_keys={"ai_components_to_use", "ai_component_rationale"},
            ),
        }

    def write_region_correlation_advice(
        self,
        region_correlations: list[dict],
        require_api: bool = False,
    ) -> dict[str, dict]:
        """Let AI suggest what to do with deterministic region correlations."""
        if not region_correlations:
            return {}
        if not self.api_key or not self.model:
            if require_api:
                raise RuntimeError("Missing OPENAI_API_KEY or OPENAI_MODEL in environment.")
            return {}

        prompt = (
            "You are reviewing deterministic correlations between forbidden factor regions.\n"
            "Do not change region_correlation_id, score, status, region names, or component metrics.\n"
            "Only write suggestions based on the computed result.\n"
            "Return valid JSON object keyed by region_correlation_id. Each value may contain ai_suggestions and ai_rationale.\n"
            "Suggestions should explain whether to merge, avoid both together, or use a differentiating component/operator.\n"
            f"Region correlations: {json.dumps(region_correlations[:30])}\n"
        )
        payload = {"model": self.model, "input": prompt}
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.advice_timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
            advice = json.loads(self._extract_response_text(body).strip())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
            if require_api:
                raise
            return {}
        return self._validated_advice_map(
            advice,
            allowed_keys={"ai_suggestions", "ai_rationale"},
        )

    def _validated_distilled_list(self, value: object, writer: str) -> list[dict]:
        if not isinstance(value, list):
            return []
        out = []
        for item in value:
            if not isinstance(item, dict):
                continue
            normalized = dict(item)
            if isinstance(normalized.get("ai_include_area"), str):
                normalized["ai_include_area"] = self._one_or_two_sentence(normalized["ai_include_area"])
            allowed = {
                "pattern_id",
                "name",
                "formula",
                "region",
                "ai_include_area",
                "writer",
            }
            normalized = {key: value for key, value in normalized.items() if key in allowed}
            normalized["writer"] = writer
            out.append(normalized)
        return out

    def _validated_advice_map(self, value: object, allowed_keys: set[str]) -> dict[str, dict]:
        if not isinstance(value, dict):
            return {}
        out = {}
        for item_id, payload in value.items():
            if not isinstance(item_id, str) or not isinstance(payload, dict):
                continue
            filtered = {key: payload[key] for key in allowed_keys if key in payload}
            if isinstance(filtered.get("ai_avoid_area"), str):
                filtered["ai_avoid_area"] = self._one_or_two_sentence(filtered["ai_avoid_area"])
            if filtered:
                filtered["writer"] = "ai"
                out[item_id] = filtered
        return out

    def _validated_forbidden_regions(self, value: object) -> list[dict]:
        if not isinstance(value, list):
            return []
        out = []
        for item in value:
            if not isinstance(item, dict):
                continue
            region_name = item.get("region_name")
            avoid_area = item.get("ai_avoid_area")
            examples = item.get("examples")
            if not isinstance(region_name, str) or not region_name:
                continue
            if not isinstance(avoid_area, str) or not avoid_area:
                continue
            normalized_examples = self._normalized_region_examples(examples) if isinstance(examples, list) else []
            digest = hashlib.sha1(f"{region_name}|{normalized_examples[:5]}".encode("utf-8")).hexdigest()[:10]
            region = self._normalized_ai_region(item.get("region"), region_name, normalized_examples)
            out.append(
                {
                    "region_id": item.get("region_id") or f"ai_forbid_{digest}",
                    "region_name": region_name,
                    "region": region,
                    "status": "forbidden",
                    "writer": "ai",
                    "ai_avoid_area": self._one_or_two_sentence(avoid_area),
                    "failure_mode": item.get("failure_mode") or "ai_distilled_rejected_formulas",
                    "examples": normalized_examples[:10],
                }
            )
        return out

    def _one_or_two_sentence(self, text: str) -> str:
        normalized = " ".join(text.split())
        parts = []
        current = []
        for token in normalized.split(" "):
            current.append(token)
            if token.endswith((".", "!", "?")):
                parts.append(" ".join(current))
                current = []
                if len(parts) == 2:
                    break
        if current and len(parts) < 2:
            parts.append(" ".join(current))
        return " ".join(parts)[:500]

    def _normalized_ai_region(self, region: object, region_name: str, examples: list[str]) -> dict:
        if isinstance(region, dict):
            normalized = dict(region)
            normalized["region_name"] = normalized.get("region_name") or region_name
            signature = normalized.get("signature")
            if not isinstance(signature, dict):
                signature = {}
            normalized["signature"] = signature
        else:
            normalized = {"region_name": region_name, "signature": {}}

        first_formula = examples[0] if examples else ""
        signature = normalized["signature"]
        signature.setdefault("fields", self._extract_formula_fields(first_formula))
        signature.setdefault("operators_observed", self._extract_formula_operators(first_formula))
        signature.setdefault("template", first_formula)
        signature.setdefault("structure", "ai_semantic_region_from_rejected_formulas")
        normalized.setdefault("region_type", "forbidden")
        return normalized

    def _normalized_region_examples(self, examples: list) -> list[str]:
        normalized = []
        for example in examples:
            if isinstance(example, str) and example:
                normalized.append(example)
            elif isinstance(example, dict):
                formula = example.get("formula") or example.get("name")
                if isinstance(formula, str) and formula:
                    normalized.append(formula)
        return normalized

    def _extract_formula_operators(self, formula: str) -> list[str]:
        return sorted(set(re.findall(r"\b([A-Z][A-Za-z0-9_]*)\s*\(", formula)))

    def _extract_formula_fields(self, formula: str) -> list[str]:
        fields = ["open", "high", "low", "close", "returns", "volume", "dollar_volume", "vwap", "amt"]
        return [field for field in fields if re.search(rf"\b{field}\b", formula)]

    def generate_with_mode(self, n: int = 20, priors: dict | None = None, require_api: bool = False) -> list[dict]:
        priors = priors or {}
        api_candidates = self._generate_with_openai(n=n, priors=priors, require_api=require_api)
        if api_candidates:
            return self._complete_generation_plan(api_candidates, n=n, priors=priors)

        if require_api:
            raise RuntimeError("OpenAI API generation was required, but no API-generated candidates were returned.")

        success = priors.get("successful_patterns", [])
        region_correlations = priors.get("region_correlations", [])
        repair_seeds = priors.get("watchlist_repair_seeds", [])
        max_complexity = self._max_complexity(priors)
        generation_plan = self._generation_plan(n)

        candidates = []
        seen = self._initial_seen_formulas(priors)
        for bucket, count in generation_plan.items():
            candidates.extend(
                self._generate_bucket(
                    bucket=bucket,
                    count=count,
                    success_patterns=success,
                    region_correlations=region_correlations,
                    repair_seeds=repair_seeds,
                    max_complexity=max_complexity,
                    seen=seen,
                )
            )

        attempts = 0
        while len(candidates) < n and attempts < n * 40:
            attempts += 1
            candidate = self._make_candidate(
                bucket="new_formula",
                success_patterns=[],
                region_correlations=[],
                repair_seeds=[],
                max_complexity=max_complexity,
                index=len(candidates) + 1,
            )
            if not candidate or candidate["formula"] in seen:
                continue
            seen.add(candidate["formula"])
            candidates.append(candidate)

        return candidates

    def _complete_generation_plan(self, candidates: list[dict], n: int, priors: dict) -> list[dict]:
        generation_plan = self._generation_plan(n)
        allowed_buckets = set(generation_plan)
        success = priors.get("successful_patterns", [])
        region_correlations = priors.get("region_correlations", [])
        repair_seeds = priors.get("watchlist_repair_seeds", [])
        max_complexity = self._max_complexity(priors)
        seen = self._initial_seen_formulas(priors)
        completed = []
        counts = {bucket: 0 for bucket in generation_plan}

        for candidate in candidates:
            formula = candidate.get("formula")
            if not formula or formula in seen:
                continue
            bucket = candidate.get("generation_bucket") or candidate.get("bucket") or "new_formula"
            if bucket not in allowed_buckets:
                bucket = "new_formula"
            if counts[bucket] >= generation_plan[bucket]:
                continue
            candidate = dict(candidate)
            candidate["generation_bucket"] = bucket
            candidate["source"] = candidate.get("source") or f"openai_{bucket}"
            seen.add(formula)
            completed.append(candidate)
            counts[bucket] += 1

        for bucket, target_count in generation_plan.items():
            missing = target_count - counts[bucket]
            if missing <= 0:
                continue
            additions = self._generate_bucket(
                bucket=bucket,
                count=missing,
                success_patterns=success,
                region_correlations=region_correlations,
                repair_seeds=repair_seeds,
                max_complexity=max_complexity,
                seen=seen,
            )
            completed.extend(additions)
            counts[bucket] += len(additions)

        attempts = 0
        while len(completed) < n and attempts < n * 40:
            attempts += 1
            candidate = self._make_candidate(
                bucket="new_formula",
                success_patterns=[],
                region_correlations=[],
                repair_seeds=[],
                max_complexity=max_complexity,
                index=len(completed) + 1,
            )
            if not candidate or candidate["formula"] in seen:
                continue
            seen.add(candidate["formula"])
            completed.append(candidate)

        return completed[:n]

    def _initial_seen_formulas(self, priors: dict) -> set[str]:
        forbidden = set()
        for item in priors.get("forbidden_regions", []):
            if item.get("formula"):
                forbidden.add(item["formula"])
            examples = item.get("examples")
            if isinstance(examples, list):
                forbidden.update(example for example in examples if isinstance(example, str) and example)
        existing = {
            item.get("formula")
            for item in priors.get("generated_candidates", [])
            if item.get("formula")
        }
        return set(forbidden) | set(existing)

    def _generation_plan(self, n: int) -> dict[str, int]:
        target = {
            "new_formula": 20,
            "successful_pattern_mutation": 20,
            "crowded_region_complement": 15,
            "watchlist_repair": 10,
        }
        if n == 65:
            return target

        buckets = list(target)
        scaled = {key: int(n * target[key] / 65) for key in buckets}
        remainder = n - sum(scaled.values())
        order = sorted(buckets, key=lambda key: (n * target[key] / 65) - scaled[key], reverse=True)
        for key in order[:remainder]:
            scaled[key] += 1
        return scaled

    def _generate_bucket(
        self,
        bucket: str,
        count: int,
        success_patterns: list[dict],
        region_correlations: list[dict],
        repair_seeds: list[dict],
        max_complexity: int,
        seen: set[str],
    ) -> list[dict]:
        candidates = []
        attempts = 0
        while len(candidates) < count and attempts < max(50, count * 40):
            attempts += 1
            candidate = self._make_candidate(
                bucket=bucket,
                success_patterns=success_patterns,
                region_correlations=region_correlations,
                repair_seeds=repair_seeds,
                max_complexity=max_complexity,
                index=len(candidates) + 1,
            )
            if not candidate or candidate["formula"] in seen:
                continue
            seen.add(candidate["formula"])
            candidates.append(candidate)
        return candidates

    def _make_candidate(
        self,
        bucket: str,
        success_patterns: list[dict],
        region_correlations: list[dict],
        repair_seeds: list[dict],
        max_complexity: int,
        index: int,
    ) -> dict | None:
        base = self._base_for_bucket(
            bucket=bucket,
            success_patterns=success_patterns,
            region_correlations=region_correlations,
            repair_seeds=repair_seeds,
            max_complexity=max_complexity,
        )
        if not base:
            return None

        formula = base["formula"]
        rationale = base["rationale"]
        complexity = base.get("complexity_level", 1)

        formula, rationale, complexity = self._maybe_wrap_formula(
            formula=formula,
            rationale=rationale,
            complexity=complexity,
            bucket=bucket,
            max_complexity=max_complexity,
        )
        formula = self._ensure_signal_delay(formula)
        complexity = max(complexity, 2)

        return {
            "name": f"ai_{bucket}_{index:03d}_{self._short_hash(formula)}",
            "formula": formula,
            "family": base["family"],
            "rationale": rationale,
            "source": base["source"],
            "generation_bucket": bucket,
            "complexity_level": min(max_complexity, complexity),
        }

    def _base_for_bucket(
        self,
        bucket: str,
        success_patterns: list[dict],
        region_correlations: list[dict],
        repair_seeds: list[dict],
        max_complexity: int,
    ) -> dict | None:
        if bucket == "successful_pattern_mutation" and success_patterns:
            seed = self.rng.choice(success_patterns)
            family = self._infer_family(seed.get("name", ""), seed.get("formula", ""))
            window = self._choose_neighbor_window(seed.get("formula", ""))
            return self._family_formula(family=family, window=window, source="memory_mutation", max_complexity=max_complexity)

        if bucket == "crowded_region_complement" and region_correlations:
            seed = self.rng.choice(region_correlations)
            family = self._complement_family(seed)
            return self._family_formula(
                family=family,
                window=self.rng.choice(self.window_pool),
                source="crowded_region_complement",
                max_complexity=max_complexity,
            )

        if bucket == "watchlist_repair" and repair_seeds:
            seed = self.rng.choice(repair_seeds)
            family = self._repair_family(seed)
            window = self._choose_neighbor_window(seed.get("formula", ""))
            repaired = self._family_formula(
                family=family,
                window=window,
                source="watchlist_repair",
                max_complexity=max_complexity,
            )
            repaired["rationale"] = f"repair watchlist neighbor toward core admission; {repaired['rationale']}"
            return repaired

        return self._propose_base_formula([], max_complexity=max_complexity, source="exploration")

    def _maybe_wrap_formula(
        self,
        formula: str,
        rationale: str,
        complexity: int,
        bucket: str,
        max_complexity: int,
    ) -> tuple[str, str, int]:
        eligible_wrappers = self._eligible_wrapper_templates(max_complexity=max_complexity)
        if not eligible_wrappers:
            return formula, rationale, complexity

        if bucket == "new_formula":
            wrapper_probability = 0.25 if max_complexity <= 2 else 0.45
        elif bucket == "successful_pattern_mutation":
            wrapper_probability = 0.55
        else:
            wrapper_probability = 0.75
        if self.rng.random() >= wrapper_probability:
            return formula, rationale, complexity

        wrapper = self.rng.choice(eligible_wrappers)
        return (
            wrapper["template"].format(expr=formula),
            f"{rationale}; then {wrapper['rationale']}",
            max(complexity, wrapper.get("complexity_level", 1)),
        )

    def _ensure_signal_delay(self, formula: str) -> str:
        stripped = formula.strip()
        if stripped.startswith("Delay(") and stripped.endswith(", 1)"):
            return stripped
        return f"Delay({stripped}, 1)"

    def _complement_family(self, region_correlation: dict) -> str:
        text = json.dumps(region_correlation).lower()
        if "volume" in text:
            return self.rng.choice(["price_range", "volatility", "momentum"])
        if "momentum" in text or "reversal" in text or "close" in text:
            return self.rng.choice(["volume_price_divergence", "price_range", "amount_efficiency"])
        if "volatility" in text or "std" in text:
            return self.rng.choice(["momentum", "volume_price_divergence", "trend_regression"])
        return self.rng.choice(["price_range", "volume_price_divergence", "amount_efficiency"])

    def _repair_family(self, seed: dict) -> str:
        text = f"{seed.get('name', '')} {seed.get('formula', '')} {seed.get('family', '')}".lower()
        if "returns" in text:
            return self.rng.choice(["return_mean", "return_rank", "volatility", "higher_moment"])
        if "volume" in text:
            return self.rng.choice(["volume_price_divergence", "liquidity_efficiency", "amount_efficiency"])
        if "delay(close" in text or "delta(close" in text or "momentum" in text or "reversal" in text:
            return self.rng.choice(["momentum", "reversal", "price_range", "trend_regression"])
        return self.rng.choice(["price_range", "volume_price_divergence", "trend_regression", "liquidity_efficiency"])

    def _short_hash(self, text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]

    def _bucket_counts(self, candidates: list[dict]) -> dict[str, int]:
        counts = {}
        for candidate in candidates:
            bucket = candidate.get("generation_bucket") or candidate.get("source") or "unknown"
            counts[bucket] = counts.get(bucket, 0) + 1
        return counts

    def _watchlist_repair_seeds(self, trajectories: list[dict], limit: int = 30) -> list[dict]:
        seeds = []
        for item in trajectories:
            if not isinstance(item, dict):
                continue
            final_decision = item.get("final_decision") or {}
            if final_decision.get("status") != "watchlist":
                continue
            candidate = item.get("candidate") or {}
            yearly = item.get("yearly_objective") or {}
            robustness = item.get("robustness_oos") or {}
            oos_result = robustness.get("oos_result") if isinstance(robustness, dict) else {}
            year_ic = yearly.get("year_ic")
            oos_ic = oos_result.get("test_ic") if isinstance(oos_result, dict) else None
            if not ((year_ic is not None and year_ic > 0) or (oos_ic is not None and oos_ic > 0)):
                continue
            formula = candidate.get("formula")
            if not isinstance(formula, str) or not formula:
                continue
            seeds.append(
                {
                    "name": candidate.get("name"),
                    "formula": formula,
                    "family": candidate.get("family"),
                    "year_ic": year_ic,
                    "oos_ic": oos_ic,
                    "watchlist_reason": (item.get("replacement_decision") or {}).get("reason"),
                }
            )
        return sorted(
            seeds,
            key=lambda item: (
                item.get("oos_ic") if item.get("oos_ic") is not None else float("-inf"),
                item.get("year_ic") if item.get("year_ic") is not None else float("-inf"),
            ),
            reverse=True,
        )[:limit]

    def _env_int(self, key: str, default: int) -> int:
        value = Env.get(key)
        if not value:
            return default
        try:
            parsed = int(value)
        except ValueError:
            return default
        return max(1, parsed)

    def _max_complexity(self, priors: dict) -> int:
        n_generated = len(priors.get("generated_candidates", []))
        n_success_regions = len(priors.get("successful_patterns", []))

        if n_generated == 0 and n_success_regions == 0:
            return 2
        if n_success_regions < 3:
            return 4
        if n_success_regions < 10:
            return 6
        return 8

    def _recent_validation_trajectories(self, trajectories: object, years: int = 5) -> list[dict]:
        if not isinstance(trajectories, list):
            return []

        cutoff = datetime.now(timezone.utc) - timedelta(days=365 * years)
        recent = []
        for item in trajectories:
            if not isinstance(item, dict):
                continue
            timestamp = self._trajectory_timestamp(item)
            if timestamp is not None and timestamp >= cutoff:
                recent.append(item)
        return recent

    def _trajectory_timestamp(self, item: dict) -> datetime | None:
        candidate_keys = [
            "updated_at_utc",
            "created_at_utc",
            "run_at_utc",
            "date",
            "end_date",
            "batch_end",
        ]
        for key in candidate_keys:
            value = item.get(key)
            timestamp = self._parse_datetime(value)
            if timestamp is not None:
                return timestamp

        run_id = item.get("run_id")
        if isinstance(run_id, str) and len(run_id) >= 10:
            return self._parse_datetime(run_id[:10])
        return None

    def _parse_datetime(self, value: object) -> datetime | None:
        if not isinstance(value, str) or not value:
            return None
        normalized = value.replace("Z", "+00:00")
        try:
            timestamp = datetime.fromisoformat(normalized)
        except ValueError:
            try:
                timestamp = datetime.strptime(value[:10], "%Y-%m-%d")
            except ValueError:
                return None
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        return timestamp.astimezone(timezone.utc)

    def _generate_with_openai(self, n: int, priors: dict, require_api: bool = False) -> list[dict]:
        if not self.api_key or not self.model:
            if require_api:
                raise RuntimeError("Missing OPENAI_API_KEY or OPENAI_MODEL in environment.")
            return []

        prompt = self._build_openai_prompt(n=n, priors=priors)
        payload = {
            "model": self.model,
            "input": prompt,
        }
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.generation_timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            if require_api:
                raise RuntimeError(f"OpenAI API request failed: {exc}") from exc
            return []

        text = self._extract_response_text(body).strip()
        if not text:
            if require_api:
                raise RuntimeError("OpenAI API returned no output_text.")
            return []

        try:
            candidates = json.loads(text)
        except json.JSONDecodeError as exc:
            if require_api:
                raise RuntimeError(f"OpenAI API returned non-JSON text: {text[:500]}") from exc
            return []

        if not isinstance(candidates, list):
            if require_api:
                raise RuntimeError("OpenAI API JSON output was not a list.")
            return []

        normalized = []
        seen = {
            item.get("formula")
            for item in priors.get("generated_candidates", [])
            if item.get("formula")
        }
        seen.update(
            item.get("formula")
            for item in priors.get("forbidden_regions", [])
            if item.get("formula")
        )
        max_complexity = self._max_complexity(priors)
        for idx, item in enumerate(candidates, start=1):
            if not isinstance(item, dict):
                continue
            formula = item.get("formula")
            if not formula:
                continue
            formula = self._ensure_signal_delay(formula)
            if formula in seen:
                continue
            seen.add(formula)
            bucket = item.get("generation_bucket") or item.get("bucket") or "openai_unspecified"
            normalized.append(
                {
                    "name": item.get("name") or f"ai_candidate_{idx:03d}",
                    "formula": formula,
                    "family": item.get("family") or self._infer_family(item.get("name", ""), formula),
                    "rationale": item.get("rationale") or "generated by OpenAI from current memory and library context",
                    "source": f"openai_{bucket}",
                    "generation_bucket": bucket,
                    "complexity_level": min(max_complexity, max(2, item.get("complexity_level") or max_complexity)),
                }
            )
            if len(normalized) >= n:
                break
        if require_api and not normalized:
            raise RuntimeError("OpenAI API returned no usable candidates.")
        return normalized

    def _extract_response_text(self, body: dict) -> str:
        direct = body.get("output_text")
        if isinstance(direct, str) and direct:
            return direct

        chunks = []
        for item in body.get("output", []):
            if item.get("type") != "message":
                continue
            for content in item.get("content", []):
                if content.get("type") == "output_text" and isinstance(content.get("text"), str):
                    chunks.append(content["text"])
        return "\n".join(chunks)

    def _build_openai_prompt(self, n: int, priors: dict) -> str:
        allowed_ops = [
            "Delay(x, n)",
            "Delta(x, n)",
            "Mean(x, n)",
            "Std(x, n)",
            "TsMin(x, n)",
            "TsMax(x, n)",
            "TsRank(x, n)",
            "TsArgMax(x, n)",
            "SMA(x, n)",
            "EMA(x, n)",
            "WMA(x, n)",
            "Med(x, n)",
            "Corr(x, y, n)",
            "Cov(x, y, n)",
            "Skew(x, n)",
            "Kurt(x, n)",
            "Slope(x, n)",
            "Rsquare(x, n)",
            "Resi(x, n)",
            "Add(x, y)",
            "Sub(x, y)",
            "Mul(x, y)",
            "Div(x, y)",
            "Neg(x)",
            "Abs(x)",
            "Log(x)",
            "Log1p(x)",
            "SignedPower(x, p)",
            "Sign(x)",
            "Min2(x, y)",
            "Max2(x, y)",
            "CsRank(x)",
            "ZScore(x)",
            "Winsorize(x)",
            "NeutralizeSector(x, sector_map)",
            "IfElse(cond, x, y)",
            "Greater(x, y)",
            "Less(x, y)",
            "Eq(x, y)",
            "And(x, y)",
            "Or(x, y)",
        ]
        success = priors.get("successful_patterns", [])[:5]
        forbidden = priors.get("forbidden_regions", [])
        region_correlations = priors.get("region_correlations", [])[:20]
        generated_candidates = priors.get("generated_candidates", [])[:50]
        operator_stats = priors.get("operator_stats", {})
        repair_seeds = priors.get("watchlist_repair_seeds", [])[:20]
        max_complexity = self._max_complexity(priors)
        plan = self._generation_plan(n)
        return (
            "You are generating new stock factor formulas.\n"
            f"Generate {n} candidate formulas as JSON array.\n"
            "Each item must have keys: name, formula, family, rationale, generation_bucket, complexity_level.\n"
            "Only output valid JSON.\n"
            f"Allowed operators: {allowed_ops}\n"
            f"Allowed windows: {self.window_pool}\n"
            f"Fields available: {self.field_pool}\n"
            f"Current max complexity level: {max_complexity} on a 2-8 scale.\n"
            "Complexity rule: level 2 allows simple formulas plus one normalization/range component; level 4 allows nested transforms and two-component interactions; level 6 allows richer multi-component formulas, sector neutralization, and conditional logic; level 8 allows deeper regime-aware combinations. Do not exceed the current max complexity.\n"
            f"Generation bucket targets: {json.dumps(plan)}. Use generation_bucket exactly as one of new_formula, successful_pattern_mutation, crowded_region_complement, watchlist_repair.\n"
            "Improve formula components before increasing complexity: prefer delayed returns, range position, gap reversal, liquidity/amount efficiency, volume-price divergence, regression trend quality, volatility normalization, and sector-neutralized versions before adding deep nesting.\n"
            "Every formula must be safe for next-period prediction: include a final one-bar Delay around the signal or otherwise use only delayed inputs. Prefer final form Delay(<signal>, 1).\n"
            "Read the full forbidden_regions.json family memory below and avoid those bad factor families unless using a listed structural escape route.\n"
            "Avoid duplicating formulas in generated_candidates.json or forbidden_regions.json examples.\n"
            "Treat forbidden regions as high-priority search guidance: if many rejected formulas are slight variants of the same region, avoid the whole region, not only the exact formula. Use allowed_escape_routes only when creating a structurally different complement.\n"
            "Mutate successful patterns by changing one component at a time: parallel operator, window neighbor, normalization, neutralization, or one confirmation component.\n"
            "For crowded_region_complement, do not create another shallow variant of the crowded region; use a different field/operator family that can diversify it.\n"
            "For watchlist_repair, start from watchlist repair seeds and improve them with delay, sign flip, normalization, neutralization, or an added confirmation component.\n"
            "Only use fields listed in Fields available.\n"
            "Operator stats are deterministic evidence from prior evaluations; use them to bias search but do not rewrite them.\n"
            "Region correlations are deterministic memory constraints; use AI advice fields only as suggestions, and generate candidates that escape crowded areas.\n"
            f"Successful patterns: {json.dumps(success)}\n"
            f"Forbidden regions: {json.dumps(forbidden)}\n"
            f"Region correlations: {json.dumps(region_correlations)}\n"
            f"Watchlist repair seeds: {json.dumps(repair_seeds)}\n"
            f"Generated candidates to avoid duplicating: {json.dumps(generated_candidates)}\n"
            f"Operator stats: {json.dumps(operator_stats)}\n"
        )

    def _propose_base_formula(self, success_patterns: list[dict], max_complexity: int, source: str | None = None) -> dict[str, str]:
        guided = bool(success_patterns) and self.rng.random() < 0.55
        if guided:
            seed = self.rng.choice(success_patterns)
            formula = seed.get("formula", "")
            family = self._infer_family(seed.get("name", ""), formula)
            window = self._choose_neighbor_window(formula)
            return self._family_formula(family=family, window=window, source=source or "memory_mutation", max_complexity=max_complexity)

        family = self.rng.choice([template["family"] for template in self._eligible_base_templates(max_complexity=max_complexity)])
        window = self.rng.choice(self.window_pool)
        return self._family_formula(family=family, window=window, source=source or "exploration", max_complexity=max_complexity)

    def _family_formula(self, family: str, window: int, source: str, max_complexity: int) -> dict[str, str]:
        eligible = self._eligible_base_templates(max_complexity=max_complexity)
        template = next((item for item in eligible if item["family"] == family), None)
        if template is None:
            template = self.rng.choice(eligible)
            family = template["family"]
        formula = template["template"].format(w=window)
        rationale = template["rationale"].format(w=window)
        return {
            "family": family,
            "formula": formula,
            "rationale": rationale,
            "source": source,
            "complexity_level": template.get("complexity_level", 1),
        }

    def _eligible_base_templates(self, max_complexity: int = 4) -> list[dict]:
        available = set(self.field_pool)
        eligible = [
            template
            for template in self.base_templates
            if set(template.get("required_fields", [])).issubset(available)
            and template.get("complexity_level", 1) <= max_complexity
        ]
        if not eligible:
            raise RuntimeError("No factor templates are compatible with the configured field pool.")
        return eligible

    def _eligible_wrapper_templates(self, max_complexity: int) -> list[dict]:
        return [
            template
            for template in self.wrapper_templates
            if template.get("complexity_level", 1) <= max_complexity
        ]

    def _choose_neighbor_window(self, formula: str) -> int:
        mentioned = [window for window in self.window_pool if str(window) in formula]
        if not mentioned:
            return self.rng.choice(self.window_pool)

        base_window = self.rng.choice(mentioned)
        window_index = self.window_pool.index(base_window)
        candidate_indices = {window_index}
        if window_index > 0:
            candidate_indices.add(window_index - 1)
        if window_index < len(self.window_pool) - 1:
            candidate_indices.add(window_index + 1)
        return self.window_pool[self.rng.choice(sorted(candidate_indices))]

    def _infer_family(self, name: str, formula: str) -> str:
        text = f"{name} {formula}".lower()
        if "momentum" in text:
            return "momentum"
        if "reversal" in text or "-(delta" in text:
            return "reversal"
        if "volatility" in text or "std(" in text:
            return "volatility"
        if "volume" in text:
            return "volume"
        if "dollar_volume" in text or "amount" in text or "amt" in text:
            return "amount_efficiency"
        if "kurt" in text or "skew" in text:
            return "higher_moment"
        if "ifelse" in text:
            return "regime_reversal"
        if "tsrank" in text or "trend" in text:
            return "trend"
        return "momentum"

    def _top_family(self, candidates: list[dict]) -> str | None:
        counts = {}
        for candidate in candidates:
            family = candidate.get("family")
            if not family:
                continue
            counts[family] = counts.get(family, 0) + 1
        if not counts:
            return None
        return max(counts, key=counts.get)

    def _build_generation_insights(self, candidates: list[dict], summary: dict[str, object]) -> list[dict]:
        insights = []
        if not candidates:
            return insights

        top_family = summary.get("top_family")
        if top_family:
            insights.append(
                {
                    "topic": "generation_mix",
                    "insight": f"Latest generation favored {top_family} formulas with {summary['n_memory_seeded']} memory-guided and {summary['n_exploration']} exploratory candidates.",
                }
            )

        sector_neutral = sum(1 for item in candidates if "NeutralizeSector(" in item.get("formula", ""))
        if sector_neutral:
            insights.append(
                {
                    "topic": "sector_neutral_bias",
                    "insight": f"Latest generation proposed {sector_neutral} sector-neutralized formulas for follow-up evaluation.",
                }
            )

        long_horizon = sum(1 for item in candidates if any(f",{window})" in item.get("formula", "") for window in [200, 252]))
        if long_horizon:
            insights.append(
                {
                    "topic": "long_horizon_focus",
                    "insight": f"Latest generation included {long_horizon} long-horizon formulas using 200d or 1y windows.",
                }
            )
        return insights
