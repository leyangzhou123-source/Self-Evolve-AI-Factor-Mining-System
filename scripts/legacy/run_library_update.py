from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.library.baseline_library import build_baseline_factor_library
from src.utils.io import load_yaml


def main() -> None:
    data_config = load_yaml("configs/data/equities.yaml")
    result = build_baseline_factor_library(
        data_config=data_config,
        train_ic_threshold=0.005,
        valid_ic_threshold=0.002,
        corr_threshold=0.85,
        max_size=20,
    )

    library = result["library"]
    output_path = Path("memory/factor_library.json")
    output_path.write_text(json.dumps(library.to_records(), indent=2))

    print(f"Saved factor library: {output_path}")
    print(f"Evaluated factors: {len(result['evaluated'])}")
    print(f"Admitted factors: {library.size()}")
    if library.size():
        print(library.to_records()[0])


if __name__ == "__main__":
    main()
