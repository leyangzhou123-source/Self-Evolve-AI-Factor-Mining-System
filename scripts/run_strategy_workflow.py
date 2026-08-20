from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import load_market_data
from src.strategy.workflow import build_strategy_workflow
from src.utils.io import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a rolling factor mining loop and final strategy backtest."
    )
    parser.add_argument("--memory-dir", default="memory/strategy_workflow", help="Directory for rolling memory artifacts.")
    parser.add_argument("--mining-years", type=int, default=15, help="Number of calendar years used for mining.")
    parser.add_argument("--backtest-years", type=int, default=2, help="Number of calendar years used for final OOS evaluation.")
    parser.add_argument("--mining-start-year", type=int, default=2006, help="First calendar year used for factor mining.")
    parser.add_argument("--mining-end-year", type=int, default=2024, help="Last calendar year used for factor mining.")
    parser.add_argument("--backtest-start-year", type=int, default=2025, help="First calendar year used for final evaluation.")
    parser.add_argument("--backtest-end-year", type=int, default=2026, help="Last calendar year used for final evaluation.")
    parser.add_argument("--candidate-batch-size", type=int, default=65, help="How many AI factors to generate per mining year.")
    parser.add_argument("--library-size", type=int, default=100, help="Maximum admitted-core factor library size.")
    parser.add_argument("--cost-bps", type=float, default=5.0, help="Linear transaction cost in basis points per one-way turnover.")
    parser.add_argument(
        "--require-api",
        action="store_true",
        help="Fail instead of falling back if OpenAI generation is unavailable during mining years after the seed year.",
    )
    parser.add_argument(
        "--use-ai-seed-year",
        action="store_true",
        help="Use AI-generated factors in the first mining year instead of baseline seed factors.",
    )
    parser.add_argument(
        "--factor-oos-only",
        action="store_true",
        help="Skip combined strategy construction and report individual factor behavior in the final OOS window.",
    )
    parser.add_argument(
        "--skip-ai-memory-writers",
        action="store_true",
        help="Use AI for formula generation but skip optional post-evaluation AI memory-writing calls.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_config = load_yaml("configs/data/equities.yaml") or {}
    market_data = load_market_data(data_config)

    result = build_strategy_workflow(
        market_data=market_data,
        memory_dir=args.memory_dir,
        mining_years=args.mining_years,
        backtest_years=args.backtest_years,
        mining_start_year=args.mining_start_year,
        mining_end_year=args.mining_end_year,
        backtest_start_year=args.backtest_start_year,
        backtest_end_year=args.backtest_end_year,
        candidate_batch_size=args.candidate_batch_size,
        library_size=args.library_size,
        require_api=args.require_api,
        cost_bps=args.cost_bps,
        use_ai_seed_year=args.use_ai_seed_year,
        build_strategy=not args.factor_oos_only,
        use_ai_memory_writers=not args.skip_ai_memory_writers,
    )

    split = result["split"]
    backtest = result["backtest"]

    print("Strategy workflow complete.")
    print(f"Mining years: {split.mining_years[0]}-{split.mining_years[-1]} ({len(split.mining_years)} years)")
    print(f"Backtest years: {split.backtest_years[0]}-{split.backtest_years[-1]} ({len(split.backtest_years)} years)")
    if split.overlap_years:
        print(f"Warning: mining/backtest overlap years: {split.overlap_years}")
    print(f"Memory dir: {result['memory_dir']}")
    print()
    print("Mining history:")
    for row in result["mining_history"]:
        print(
            f"- batch={row['batch_id']} mode={row['generation_mode']} "
            f"evaluated={row['n_evaluated']} approved={row['n_approved']} library_size={row['library_size']}"
        )
    print()
    if args.factor_oos_only:
        factor_oos = result["factor_oos"]
        print("Individual factor OOS summary:")
        for key, value in factor_oos["summary"].items():
            print(f"- {key}: {value}")
        print()
        print("Top individual factor OOS behavior:")
        for index, row in enumerate(factor_oos["rows"][:30], start=1):
            print(
                f"{index:02d}. {row['name']} | status={row['status']} | "
                f"oos_ic={row['oos_ic']} | oos_abs_ic={row['oos_abs_ic']} | "
                f"oos_abs_icir={row['oos_abs_icir']} | formula={row['formula']}"
            )
    else:
        print("Backtest summary:")
        for key, value in backtest["summary"].items():
            print(f"- {key}: {value}")
        print(f"- n_factors: {backtest['n_factors']}")
        print(f"- backtest_days: {len(backtest['net_pnl'])}")


if __name__ == "__main__":
    main()
