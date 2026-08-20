import json
from pathlib import Path


class MemoryStore:
    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def load_json(self, filename: str):
        path = self.base_dir / filename
        if not path.exists():
            return []
        raw = path.read_text().strip()
        if not raw:
            return []
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return []

    def save_json(self, filename: str, obj):
        path = self.base_dir / filename
        path.write_text(json.dumps(obj, indent=2))

    def append_json(self, filename: str, items):
        current = self.load_json(filename)
        current.extend(items)
        self.save_json(filename, current)
