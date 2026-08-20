from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mining.ai_formula_agent import AIFactorFormulaAgent
from src.utils.io import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a batch of new factor formulas using compact memory and the current factor library."
    )
    parser.add_argument("--n", type=int, default=20, help="Number of candidate formulas to generate.")
    parser.add_argument(
        "--output",
        default="memory/generated_candidates.json",
        help="Where to save the generated candidate batch.",
    )
    parser.add_argument(
        "--require-api",
        action="store_true",
        help="Fail instead of falling back if OpenAI API generation is unavailable.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_config = load_yaml("configs/data/equities.yaml") or {}
    fields = [field for field in data_config.get("fields", []) if field in {"close", "volume", "returns"}]
    field_pool = fields or ["close", "volume", "returns"]

    agent = AIFactorFormulaAgent(
        field_pool=field_pool,
        window_pool=[10, 20, 60, 200, 252],
    )
    priors = agent.load_priors("memory")
    candidates = agent.generate_with_mode(n=args.n, priors=priors, require_api=args.require_api)
    summary = agent.update_memory(candidates=candidates, priors=priors, memory_dir="memory")

    output_path = Path(args.output)
    if output_path != Path("memory/generated_candidates.json"):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(candidates, indent=2))

    print("AI factor generation complete.")
    print(f"Loaded successful patterns: {len(priors['successful_patterns'])}")
    print(f"Loaded forbidden regions: {len(priors['forbidden_regions'])}")
    print(f"Loaded admitted library factors: {len(priors['factor_library'])}")
    print("Updated memory files:")
    print("- memory/generated_candidates.json")
    print("- memory/last_generation_summary.json")
    print("- memory/strategic_insights.json")
    print("- memory/mining_state.json")
    print(f"Generation summary: {summary}")
    if output_path != Path('memory/generated_candidates.json'):
        print(f"Also saved generated candidates copy: {output_path}")
    print()
    print("Sample candidates:")
    for candidate in candidates[:10]:
        print(
            f"- {candidate['name']} | {candidate['formula']} | "
            f"family={candidate['family']} | source={candidate['source']}"
        )
        print(f"  rationale: {candidate['rationale']}")


if __name__ == "__main__":
    main()
