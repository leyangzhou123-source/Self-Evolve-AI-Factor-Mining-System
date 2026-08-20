class MemoryDistiller:
    def distill(self, mining_results: dict):
        admitted = mining_results.get("admitted", [])
        stage1 = mining_results.get("stage1", [])
        rejected = [candidate for candidate in stage1 if candidate not in admitted]
        replacements = mining_results.get("replaced", [])

        success_patterns = [
            {
                "formula": candidate["formula"],
                "operator": candidate.get("operator"),
                "field": candidate.get("field"),
                "reason": "admitted",
                "train_ic": candidate.get("train_ic"),
                "valid_ic": candidate.get("valid_ic"),
            }
            for candidate in admitted
        ]
        forbidden_regions = [
            {
                "formula": candidate["formula"],
                "operator": candidate.get("operator"),
                "field": candidate.get("field"),
                "reason": candidate.get("rejection_reason", "failed_or_redundant"),
                "max_corr": candidate.get("max_corr"),
            }
            for candidate in rejected
        ]
        strategic_insights = []

        if admitted:
            best = max(admitted, key=lambda candidate: candidate.get("valid_ic", float("-inf")) if candidate.get("valid_ic") is not None else float("-inf"))
            strategic_insights.append(
                {
                    "theme": "successful_pattern",
                    "message": f"Prefer {best.get('operator')} on {best.get('field')}",
                    "evidence_ic": best.get("valid_ic"),
                }
            )

        if rejected:
            most_redundant = max(rejected, key=lambda candidate: candidate.get("max_corr", float("-inf")))
            strategic_insights.append(
                {
                    "theme": "forbidden_direction",
                    "message": f"Avoid {most_redundant.get('formula')} due to correlation overlap",
                    "evidence_corr": most_redundant.get("max_corr"),
                }
            )

        return {
            "successful_patterns": success_patterns,
            "forbidden_regions": forbidden_regions,
            "strategic_insights": strategic_insights,
            "mining_state": {
                "last_iteration_admitted": len(admitted),
                "last_iteration_replaced": len(replacements),
            },
        }
