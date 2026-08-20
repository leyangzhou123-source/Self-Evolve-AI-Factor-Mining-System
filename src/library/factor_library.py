from src.mining.replacement import should_replace


class FactorLibrary:
    def __init__(self, max_size: int | None = None):
        self.factors = []
        self.max_size = max_size
        self._next_id = 1

    def _generate_factor_id(self) -> str:
        factor_id = f"factor_{self._next_id:03d}"
        self._next_id += 1
        return factor_id

    def _format_factor_record(self, factor: dict, status: str = "candidate") -> dict:
        record = {
            "factor_id": factor.get("factor_id") or self._generate_factor_id(),
            "name": factor["name"],
            "formula": factor["formula"],
            "family": factor.get("family"),
            "source": factor.get("source"),
            "complexity_level": factor.get("complexity_level"),
            "train_ic": factor.get("train_ic"),
            "valid_ic": factor.get("valid_ic"),
            "test_ic": None if status in {"admitted", "admitted_core"} else factor.get("test_ic"),
            "year_ic": factor.get("year_ic"),
            "test_abs_ic": factor.get("test_abs_ic"),
            "test_icir": factor.get("test_icir"),
            "test_abs_icir": factor.get("test_abs_icir"),
            "max_corr": factor.get("max_corr"),
            "strategy_sharpe": factor.get("strategy_sharpe"),
            "strategy_delta_sharpe": factor.get("strategy_delta_sharpe"),
            "status": status,
        }
        if factor.get("rejection_reason") is not None:
            record["rejection_reason"] = factor.get("rejection_reason")
        if "strategy_interaction" in factor:
            record["strategy_interaction"] = factor["strategy_interaction"]
        if factor.get("test_ic") is not None:
            record["evaluated_test_ic"] = factor.get("test_ic")
        if "signal" in factor:
            record["signal"] = factor["signal"]
        if "batch_results" in factor:
            record["batch_results"] = factor["batch_results"]
        if "yearly_performance" in factor:
            record["yearly_performance"] = factor["yearly_performance"]
        return record

    def add(self, factor: dict, status: str = "admitted_core"):
        self.factors.append(self._format_factor_record(factor, status=status))

    def extend(self, factors):
        for factor in factors:
            self.add(factor)

    def list_all(self):
        return list(self.factors)

    def to_records(self, include_internal: bool = False):
        if include_internal:
            return self.list_all()

        records = []
        for factor in self.factors:
            records.append(
                {
                    key: value
                    for key, value in factor.items()
                    if key not in {"signal", "batch_results", "evaluated_test_ic"}
                }
            )
        return records

    def size(self):
        return len(self.factors)

    def weakest(self):
        if not self.factors:
            return None
        return min(
            self.factors,
            key=lambda factor: (
                factor.get("valid_ic", float("-inf")) if factor.get("valid_ic") is not None else float("-inf")
            ),
        )

    def weakest_in_family(self, family: str | None):
        if not family:
            return None
        same_family = [factor for factor in self.factors if factor.get("family") == family]
        if not same_family:
            return None
        return min(
            same_family,
            key=lambda factor: (
                factor.get("evaluated_test_ic", float("-inf")) if factor.get("evaluated_test_ic") is not None else float("-inf"),
                factor.get("valid_ic", float("-inf")) if factor.get("valid_ic") is not None else float("-inf"),
            ),
        )

    def signal_map(self) -> dict[str, object]:
        return {
            factor["name"]: factor["signal"]
            for factor in self.factors
            if "signal" in factor and factor.get("status") != "rejected"
        }

    def admit(
        self,
        candidates,
        target_size: int | None = None,
        replacement_margin: float = 0.01,
        same_family_oos_margin: float = 0.005,
    ):
        target = target_size if target_size is not None else self.max_size
        admitted = []
        replaced = []

        candidates = sorted(
            candidates,
            key=lambda item: (
                item.get("strategy_delta_sharpe") if item.get("strategy_delta_sharpe") is not None else float("-inf"),
                item.get("strategy_sharpe") if item.get("strategy_sharpe") is not None else float("-inf"),
                item.get("valid_ic", float("-inf")) if item.get("valid_ic") is not None else float("-inf")
            ),
            reverse=True,
        )

        for candidate in candidates:
            if any(existing.get("name") == candidate.get("name") for existing in self.factors):
                continue

            family_incumbent = self.weakest_in_family(candidate.get("family"))
            candidate_oos = candidate.get("test_ic")
            incumbent_oos = family_incumbent.get("evaluated_test_ic") if family_incumbent else None
            if (
                family_incumbent
                and candidate_oos is not None
                and incumbent_oos is not None
                and candidate_oos >= incumbent_oos + same_family_oos_margin
                and (candidate.get("valid_ic") or float("-inf")) >= (family_incumbent.get("valid_ic") or float("-inf"))
            ):
                self.factors.remove(family_incumbent)
                self.add(candidate, status="admitted_core")
                admitted.append(self.factors[-1])
                replaced.append(
                    {
                        "old": family_incumbent,
                        "new": self.factors[-1],
                        "reason": "same_family_oos_improvement",
                    }
                )
                continue

            if target is None or self.size() < target:
                self.add(candidate, status="admitted_core")
                admitted.append(self.factors[-1])
                continue

            incumbent = self.weakest()
            if incumbent and should_replace(
                {"ic": candidate.get("valid_ic"), "max_corr": candidate.get("max_corr")},
                {"ic": incumbent.get("valid_ic"), "max_corr": incumbent.get("max_corr")},
                improvement_margin=replacement_margin,
            ):
                self.factors.remove(incumbent)
                self.add(candidate, status="admitted_core")
                admitted.append(self.factors[-1])
                replaced.append({"old": incumbent, "new": self.factors[-1], "reason": "global_valid_ic_improvement"})

        return {"admitted": admitted, "replaced": replaced}

    def upsert_yearly(
        self,
        factors,
        target_size: int | None = None,
        promote_year_ic_threshold: float = 0.01,
        reject_mean_ic_threshold: float = 0.0,
    ):
        target = target_size if target_size is not None else self.max_size
        admitted = []
        conditional = []
        watchlisted = []
        regime_watchlisted = []
        promoted = []
        rejected = []
        updated = []

        ranked = sorted(
            factors,
            key=lambda item: (
                item.get("year_ic") if item.get("year_ic") is not None else float("-inf"),
                item.get("strategy_sharpe") if item.get("strategy_sharpe") is not None else float("-inf"),
            ),
            reverse=True,
        )

        for factor in ranked:
            status = factor.get("status")
            existing = self._find_by_formula_or_name(factor)
            if existing:
                was_watchlist = existing.get("status") == "watchlist"
                self._update_existing(existing, factor)
                lifecycle_status, lifecycle_reason = self._lifecycle_status(existing, promote_year_ic_threshold)
                previous_status = existing.get("status")
                existing["status"] = lifecycle_status
                existing["lifecycle_reason"] = lifecycle_reason
                existing["lifecycle_metrics"] = self._lifecycle_metrics(existing)
                if was_watchlist and lifecycle_status == "admitted_core":
                    existing["promotion_reason"] = lifecycle_reason
                    existing["promotion_threshold"] = promote_year_ic_threshold
                    promoted.append(existing)
                elif lifecycle_status == "conditional_core":
                    conditional.append(existing)
                elif lifecycle_status == "regime_watchlist":
                    regime_watchlisted.append(existing)
                elif lifecycle_status == "rejected" and previous_status != "rejected":
                    existing["rejection_reason"] = lifecycle_reason
                    existing["rejection_threshold"] = reject_mean_ic_threshold
                    rejected.append(existing)
                updated.append(existing)
            elif status == "admitted_core":
                if target is None or len([item for item in self.factors if item.get("status") == "admitted_core"]) < target:
                    self.add(factor, status="admitted_core")
                    existing = self.factors[-1]
                    admitted.append(existing)
                else:
                    weakest = self.weakest()
                    if weakest and (factor.get("year_ic") or float("-inf")) > (weakest.get("year_ic") or weakest.get("valid_ic") or float("-inf")):
                        self.factors.remove(weakest)
                        self.add(factor, status="admitted_core")
                        existing = self.factors[-1]
                        admitted.append(existing)
                    else:
                        watch_factor = dict(factor)
                        watch_factor["status"] = "watchlist"
                        self.add(watch_factor, status="watchlist")
                        existing = self.factors[-1]
                        watchlisted.append(existing)
            elif status == "watchlist":
                self.add(factor, status="watchlist")
                existing = self.factors[-1]
                watchlisted.append(existing)

            if existing and existing.get("status") in {"admitted_core", "conditional_core", "watchlist", "regime_watchlist"}:
                lifecycle_status, lifecycle_reason = self._lifecycle_status(existing, promote_year_ic_threshold)
                previous_status = existing.get("status")
                existing["lifecycle_reason"] = lifecycle_reason
                existing["lifecycle_metrics"] = self._lifecycle_metrics(existing)
                if lifecycle_status != existing.get("status"):
                    existing["status"] = lifecycle_status
                    if lifecycle_status == "conditional_core" and existing not in conditional:
                        conditional.append(existing)
                    elif lifecycle_status == "regime_watchlist" and existing not in regime_watchlisted:
                        regime_watchlisted.append(existing)
                    elif lifecycle_status == "rejected":
                        existing["rejection_reason"] = lifecycle_reason
                        existing["rejection_threshold"] = reject_mean_ic_threshold
                        if previous_status != "rejected" and existing not in rejected:
                            rejected.append(existing)

        return {
            "admitted": admitted,
            "conditional": conditional,
            "watchlisted": watchlisted,
            "regime_watchlisted": regime_watchlisted,
            "updated": updated,
            "promoted": promoted,
            "rejected": rejected,
            "replaced": [],
        }

    def upsert_forward_test(
        self,
        factors,
        target_size: int | None = None,
        corr_replacement_threshold: float = 0.75,
    ):
        target = target_size if target_size is not None else self.max_size
        admitted = []
        watchlisted = []
        rejected = []
        updated = []
        replaced = []

        ranked = sorted(
            factors,
            key=lambda item: (
                self._abs_ic_value(item),
                item.get("test_abs_icir") if item.get("test_abs_icir") is not None else float("-inf"),
            ),
            reverse=True,
        )

        for factor in ranked:
            status = factor.get("status")
            existing = self._find_by_formula_or_name(factor)

            if existing:
                self._update_existing_forward(existing, factor)
                updated.append(existing)
                if existing.get("status") == "admitted_core":
                    admitted.append(existing)
                elif existing.get("status") == "watchlist":
                    watchlisted.append(existing)
                elif existing.get("status") == "rejected":
                    rejected.append(existing)
                continue

            if status == "admitted_core":
                if target is None or len([item for item in self.factors if item.get("status") == "admitted_core"]) < target:
                    self.add(factor, status="admitted_core")
                    admitted.append(self.factors[-1])
                else:
                    weakest = self._weakest_core_by_abs_ic()
                    if weakest and self._abs_ic_value(factor) > self._abs_ic_value(weakest):
                        self.factors.remove(weakest)
                        self.add(factor, status="admitted_core")
                        admitted.append(self.factors[-1])
                        replaced.append({"old": weakest, "new": self.factors[-1], "reason": "library_full_kept_larger_abs_ic"})
                    else:
                        watch_factor = dict(factor)
                        watch_factor["status"] = "watchlist"
                        self.add(watch_factor, status="watchlist")
                        watchlisted.append(self.factors[-1])
            elif status == "watchlist":
                self.add(factor, status="watchlist")
                watchlisted.append(self.factors[-1])
            elif status == "rejected":
                self.add(factor, status="rejected")
                rejected.append(self.factors[-1])

        return {
            "admitted": admitted,
            "watchlisted": watchlisted,
            "updated": updated,
            "rejected": rejected,
            "replaced": replaced,
            "conditional": [],
            "regime_watchlisted": [],
            "promoted": [],
        }

    def _find_by_formula_or_name(self, factor: dict):
        for existing in self.factors:
            if existing.get("formula") == factor.get("formula") or existing.get("name") == factor.get("name"):
                return existing
        return None

    def _find_by_name(self, name: str | None):
        if not name:
            return None
        for existing in self.factors:
            if existing.get("name") == name:
                return existing
        return None

    def _abs_ic_value(self, factor: dict) -> float:
        value = factor.get("test_abs_ic")
        if value is None:
            value = factor.get("abs_ic")
        if value is None and factor.get("test_ic") is not None:
            value = abs(factor.get("test_ic"))
        if value is None and factor.get("year_ic") is not None:
            value = abs(factor.get("year_ic"))
        if value is None and factor.get("valid_ic") is not None:
            value = abs(factor.get("valid_ic"))
        return value if value is not None else float("-inf")

    def _weakest_core_by_abs_ic(self):
        core = [factor for factor in self.factors if factor.get("status") == "admitted_core"]
        if not core:
            return None
        return min(core, key=self._abs_ic_value)

    def _update_existing_forward(self, existing: dict, factor: dict) -> None:
        for key in [
            "family",
            "source",
            "complexity_level",
            "train_ic",
            "valid_ic",
            "test_ic",
            "year_ic",
            "test_abs_ic",
            "test_icir",
            "test_abs_icir",
            "max_corr",
            "signal",
            "batch_results",
            "rejection_reason",
        ]:
            if key in factor:
                existing[key] = factor[key]
        existing["status"] = factor.get("status") or existing.get("status")
        if factor.get("test_ic") is not None:
            existing["evaluated_test_ic"] = factor.get("test_ic")
        yearly = list(existing.get("yearly_performance") or [])
        for item in factor.get("yearly_performance") or []:
            if item.get("batch_id") is None or all(previous.get("batch_id") != item.get("batch_id") for previous in yearly):
                yearly.append(item)
        existing["yearly_performance"] = yearly

    def _update_existing(self, existing: dict, factor: dict) -> None:
        previous_status = existing.get("status")
        new_status = factor.get("status") or previous_status
        if previous_status == "admitted_core" and new_status == "watchlist":
            new_status = "admitted_core"
        if previous_status in {"admitted_core", "watchlist"} and new_status == "rejected":
            new_status = previous_status
        for key in [
            "family",
            "source",
            "complexity_level",
            "train_ic",
            "valid_ic",
            "test_ic",
            "year_ic",
            "max_corr",
            "strategy_sharpe",
            "strategy_delta_sharpe",
            "strategy_interaction",
            "signal",
            "batch_results",
        ]:
            if key in factor:
                existing[key] = factor[key]
        existing["status"] = new_status
        yearly = list(existing.get("yearly_performance") or [])
        for item in factor.get("yearly_performance") or []:
            if item.get("batch_id") is None or all(previous.get("batch_id") != item.get("batch_id") for previous in yearly):
                yearly.append(item)
        existing["yearly_performance"] = yearly

    def _mean_year_ic(self, factor: dict) -> float:
        values = [
            item.get("ic")
            for item in factor.get("yearly_performance") or []
            if item.get("ic") is not None
        ]
        if not values:
            value = factor.get("year_ic") if factor.get("year_ic") is not None else factor.get("valid_ic")
            return value if value is not None else float("-inf")
        return sum(values) / len(values)

    def _lifecycle_metrics(self, factor: dict) -> dict:
        values = [
            item.get("ic")
            for item in factor.get("yearly_performance") or []
            if item.get("ic") is not None
        ]
        if not values:
            value = factor.get("year_ic") if factor.get("year_ic") is not None else factor.get("valid_ic")
            values = [] if value is None else [value]
        recent = values[-3:]
        avg_ic = sum(values) / len(values) if values else None
        recent_3y_ic = sum(recent) / len(recent) if recent else None
        positive_year_ratio = sum(1 for value in values if value > 0) / len(values) if values else None
        return {
            "n_years": len(values),
            "avg_year_ic": avg_ic,
            "recent_3y_ic": recent_3y_ic,
            "positive_year_ratio": positive_year_ratio,
            "best_year_ic": max(values) if values else None,
            "worst_year_ic": min(values) if values else None,
            "negative_years": sum(1 for value in values if value < 0),
        }

    def _lifecycle_status(self, factor: dict, promote_year_ic_threshold: float) -> tuple[str, str]:
        metrics = self._lifecycle_metrics(factor)
        avg_ic = metrics.get("avg_year_ic")
        recent_ic = metrics.get("recent_3y_ic")
        positive_ratio = metrics.get("positive_year_ratio")
        best_ic = metrics.get("best_year_ic")
        sharpe = factor.get("strategy_sharpe")
        positive_sharpe = sharpe is None or sharpe > 0

        if (
            avg_ic is not None
            and avg_ic < 0
            and (positive_ratio is None or positive_ratio < 0.4)
            and (recent_ic is None or recent_ic <= 0)
            and (best_ic is None or best_ic < 0.02)
        ):
            return "rejected", "negative_average_weak_consistency_no_regime_evidence"

        if (
            avg_ic is not None
            and recent_ic is not None
            and positive_ratio is not None
            and avg_ic > 0.005
            and recent_ic > 0.005
            and positive_ratio > 0.55
            and positive_sharpe
        ):
            return "admitted_core", "stable_positive_avg_recent_and_consistency"

        if best_ic is not None and best_ic >= 0.02:
            return "conditional_core", "strong_regime_evidence_best_year_ic_above_0.02"

        if recent_ic is not None and recent_ic > promote_year_ic_threshold and positive_sharpe:
            return "conditional_core", "recent_ic_above_0.01_but_not_stable_core"

        if avg_ic is not None and avg_ic < 0:
            return "regime_watchlist", "negative_average_but_regime_evidence_or_recent_support"

        return "watchlist", "positive_or_mixed_evidence_not_core"
