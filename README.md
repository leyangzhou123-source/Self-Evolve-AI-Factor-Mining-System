# AI Factor Mining

AI-guided symbolic factor mining for equity alpha research. The current workflow generates formula candidates, tests each generation on the following rolling out-of-sample years, updates compact memory, and reports individual final-OOS factor behavior.

The implementation is inspired by `FactorMiner: A Self-Evolving Agent with Skills and Experience Memory for Financial Alpha Discovery`, but this repo is organized around one runnable research path rather than the earlier skeleton experiments.

## Current Best Workflow

Run the rolling miner and final factor OOS report:

```bash
python -u scripts/run_strategy_workflow.py --require-api --factor-oos-only
```

Default windows:

- Mining: `2006-2024`
- Final OOS: `2025-2026`
- AI formulas per mining year: `65`
- Generation mix: `20` new formulas, `20` successful-pattern mutations, `15` crowded-region complements, `10` watchlist repairs
- Admission objective: absolute cross-sectional IC and ICIR

The workflow deliberately does not use final OOS years during admission. Correlation is recorded in memory, but no longer rejects candidates by itself.

## Repository Layout

```text
configs/                  YAML config for data, mining, evaluation, portfolio settings
scripts/run_strategy_workflow.py
                          canonical executable workflow
scripts/legacy/           older exploratory scripts kept for reference
src/data/                 market-data loading and panel construction
src/factors/              symbolic formula representation, compiler, evaluator
src/operators/            formula operator registry and implementations
src/mining/               AI formula generation and deterministic mining helpers
src/evaluation/           IC, rolling yearly validation, correlation metrics
src/library/              factor library state and lifecycle updates
src/memory/               JSON memory builders and distillation logic
src/strategy/             end-to-end rolling workflow orchestration
tests/                    unit and workflow tests
```

Generated directories such as `data/`, `memory/`, `results/`, `.venv/`, and notebooks are local research artifacts and are ignored by Git.

## Memory Contract

During formula generation, AI reads only the compact search memory needed to propose new candidates:

- `successful_patterns.json`
- `forbidden_regions.json`
- `region_correlations.json`
- `operator_stats.json`
- `generated_candidates.json`

During layer-2 memory writing, deterministic code owns all metrics, status decisions, rankings, and region IDs. AI only writes short include/exclude guidance such as `ai_include_area` and `ai_avoid_area`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set these values in `.env`:

```bash
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-5.4-mini
```

The data loader expects the configured parquet dataset under `data/processed/`. Data files are intentionally not committed.

## Tests

```bash
pytest
```

For a quick structural check of the live entrypoint:

```bash
python -m py_compile scripts/run_strategy_workflow.py src/strategy/workflow.py src/mining/ai_formula_agent.py src/evaluation/yearly.py
```

## Latest Local Result

The last full local run mined factors across `2006-2024` and evaluated final OOS behavior on `2025-2026`.

- Total factors evaluated in final OOS: `520`
- Mean final OOS absolute IC: `0.01184`
- Mean final OOS absolute ICIR: `0.06941`
- Top 20 by rolling test absolute IC: mean test abs IC `0.02150`
- Of those top 20, `14/20` retained final OOS absolute IC above `0.02`

One known evaluation issue remains: long-window factors can have missing or shortened final-OOS IC samples because signals are currently computed on the OOS window itself instead of using pre-OOS warmup history. This is not future leakage, but it should be fixed before treating long-window OOS statistics as final.
