import yaml
from pathlib import Path


def load_yaml(path: str | Path):
    with open(path, "r") as f:
        return yaml.safe_load(f)