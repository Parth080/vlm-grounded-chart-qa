"""Config loading. String values may use environment variables such as ${DATA_DIR}, so one config
runs unchanged on Kaggle (DATA_DIR=/tmp) and Modal (DATA_DIR=/vol). The config digest is taken
over the file's bytes, before expansion."""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

# A shell-style reference that expandvars would have replaced had the variable been set.
# Names cannot start with a digit, so a literal "$5" in a config value is left alone.
_UNEXPANDED = re.compile(r"\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)")


def _expand(value):
    if isinstance(value, str):
        expanded = os.path.expandvars(value)
        if m := _UNEXPANDED.search(expanded):
            name = m.group(1) or m.group(2)
            raise ValueError(f"environment variable ${name} is not set, in config value {value!r}")
        return expanded
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_config(path: str | Path) -> tuple[bytes, dict]:
    raw = Path(path).read_bytes()
    return raw, _expand(yaml.safe_load(raw))
