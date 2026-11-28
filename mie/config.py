"""Minimal .env loader (no python-dotenv). Real environment variables win over the file."""
from __future__ import annotations

import os
from pathlib import Path


def load_env_file(path: str | Path = ".env", environ: dict[str, str] | None = None) -> int:
    environ = os.environ if environ is None else environ
    p = Path(path)
    if not p.is_file():
        return 0
    n = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip().removeprefix("export ").strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        if key and key not in environ:
            environ[key] = val
            n += 1
    return n
