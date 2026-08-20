# Memory Files

The live memory directory is local and ignored by Git. Its default path is:

```text
memory/strategy_workflow/
```

## AI-readable during generation

- `successful_patterns.json`: accepted regions and components sorted mainly by absolute IC.
- `forbidden_regions.json`: rejected or weak regions with concise AI avoid guidance.
- `region_correlations.json`: deterministic correlation relationships between regions.
- `operator_stats.json`: deterministic operator usage/performance summaries.
- `generated_candidates.json`: most recent generated formulas to avoid duplicates.

## Deterministic ownership

Deterministic code owns:

- factor metrics
- admission status
- watchlist/rejection/core lifecycle decisions
- region IDs
- operator statistics
- correlation calculations

AI owns only concise advice fields:

- `ai_include_area`
- `ai_avoid_area`

This keeps the memory useful for search without letting AI rewrite measured results.
