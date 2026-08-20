from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import load_market_data
from src.data.panel import build_panel_context
from src.evaluation.batches import build_yearly_batches
from src.evaluation.factor_evaluator import BatchFactorEvaluator
from src.factors.baseline import build_baseline_factors
from src.library.factor_library import FactorLibrary
from src.mining.admission import AdmissionRule
from src.utils.io import load_yaml


def subset_context_to_dates(context: dict[str, object], dates) -> dict[str, object]:
    batch_context: dict[str, object] = {}
    for key, value in context.items():
        if hasattr(value, "reindex") and hasattr(value, "index"):
            try:
                batch_context[key] = value.reindex(dates)
                continue
            except Exception:
                pass
        batch_context[key] = value
    return batch_context


def main() -> None:
    train_ic_threshold = 0.005
    valid_ic_threshold = 0.002
    corr_threshold = 0.85
    max_size = 20

    print("Step 1. Load processed daily data")
    data_config = load_yaml("configs/data/equities.yaml")
    market_data = load_market_data(data_config)
    context = build_panel_context(market_data)

    batches = build_yearly_batches(context["close"].index)
    if not batches:
        raise RuntimeError("No valid yearly batch found in the processed dataset.")

    first_batch = batches[0]
    batch_dates = first_batch["train_dates"].union(first_batch["valid_dates"]).union(first_batch["test_dates"])
    batch_context = subset_context_to_dates(context, batch_dates)

    print(
        f"Using first batch: {first_batch['batch_id']} | "
        f"train={first_batch['train_dates'][0].date()}->{first_batch['train_dates'][-1].date()} "
        f"({len(first_batch['train_dates'])} days), "
        f"valid={first_batch['valid_dates'][0].date()}->{first_batch['valid_dates'][-1].date()} "
        f"({len(first_batch['valid_dates'])} days), "
        f"test={first_batch['test_dates'][0].date()}->{first_batch['test_dates'][-1].date()} "
        f"({len(first_batch['test_dates'])} days)"
    )

    print("Step 2. Generate simple factor candidates")
    expressions = build_baseline_factors()
    print(f"Generated {len(expressions)} baseline factor candidates.")

    evaluator = BatchFactorEvaluator()
    admission = AdmissionRule(
        train_ic_threshold=train_ic_threshold,
        valid_ic_threshold=valid_ic_threshold,
        corr_threshold=corr_threshold,
    )
    library = FactorLibrary(max_size=max_size)

    evaluated = []
    admitted = []
    rejected = []

    for idx, expression in enumerate(expressions, start=1):
        print(f"Step 3-7. Evaluate candidate {idx}/{len(expressions)}: {expression.name}")
        result = evaluator.evaluate_factor(expression, batch_context, library.signal_map())
        evaluated.append(result)
        train_ic_text = "nan" if result["train_ic"] is None else f"{result['train_ic']:.4f}"
        valid_ic_text = "nan" if result["valid_ic"] is None else f"{result['valid_ic']:.4f}"
        test_ic_text = "nan" if result["test_ic"] is None else f"{result['test_ic']:.4f}"

        approved = admission.admit([result], {})
        if approved:
            update = library.admit(approved, target_size=max_size)
            admitted.extend(update["admitted"])
            print(
                f"  admitted | train_ic={train_ic_text} "
                f"valid_ic={valid_ic_text} "
                f"test_ic={test_ic_text} "
                f"max_corr={result['max_corr']:.4f}"
            )
        else:
            rejected.append(result)
            print(
                f"  rejected | train_ic={train_ic_text} "
                f"valid_ic={valid_ic_text} "
                f"test_ic={test_ic_text} "
                f"max_corr={result['max_corr']:.4f}"
            )

    print("Step 8. Save candidate logs")
    print("  mock run only: skipping file write")
    print("Step 9. Save admitted factor library")
    print("  mock run only: skipping file write")
    print("Step 10. Update memory")
    print("  mock run only: skipping file write")

    print("\nSummary")
    print(f"Batch: {first_batch['batch_id']}")
    print(f"Evaluated: {len(evaluated)}")
    print(f"Admitted: {len(admitted)}")
    print(f"Rejected: {len(rejected)}")
    print(f"Library size: {library.size()}")

    if admitted:
        print("\nAdmitted factors")
        for factor in library.to_records():
            print(
                f"- {factor['factor_id']} | {factor['name']} | "
                f"train_ic={factor['train_ic']:.4f} | valid_ic={factor['valid_ic']:.4f} | "
                f"test_ic={factor['test_ic']} | max_corr={factor['max_corr']:.4f} | status={factor['status']}"
            )


if __name__ == "__main__":
    main()
