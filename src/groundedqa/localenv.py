"""Machine-specific settings (account names, spending caps, credentials) from a local `.env`.

`.env` is gitignored: values that identify an account or a budget stay out of the repository.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    """Set KEY=value lines from `path` into the environment; existing variables win."""
    env = Path(path)
    if not env.is_file():
        return
    for line in env.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not line.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def required(name: str, why: str) -> str:
    """The variable's value, or a clear error naming it and what it is for."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"set {name} in the environment or .env: {why}")
    return value
