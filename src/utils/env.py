import os
from pathlib import Path


class Env:
    ROOT = Path(__file__).resolve().parents[2]
    _loaded = False

    @classmethod
    def path(cls, *parts):
        return cls.ROOT.joinpath(*parts)

    @classmethod
    def load_dotenv(cls, filename: str = ".env"):
        if cls._loaded:
            return

        env_path = cls.path(filename)
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                raw = line.strip()
                if not raw or raw.startswith("#") or "=" not in raw:
                    continue
                key, value = raw.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                os.environ.setdefault(key, value)
        cls._loaded = True

    @classmethod
    def get(cls, key: str, default=None):
        cls.load_dotenv()
        return os.environ.get(key, default)
