"""Minimal .env loader (no python-dotenv). Real environment variables win over the file."""
from __future__ import annotations

import os
import re
from pathlib import Path


def _value(raw: str) -> str:
    """Parse the right-hand side of KEY=VALUE.

    A quoted value ends at its closing quote (anything after it, such as a comment, is ignored). An unquoted value
    ends at a '#' that is preceded by whitespace, so `KEY=abc   # note` gives 'abc' while URLs and tokens containing
    '#' with no space before it are kept intact.
    """
    val = raw.strip()
    if val[:1] in ("'", '"'):
        end = val.find(val[0], 1)
        if end != -1:
            return val[1:end]
        return val
    m = re.search(r"\s#", raw)           # on the raw text: `KEY=  # note` is empty, `KEY=#fff` keeps its value
    return (raw[:m.start()] if m else raw).strip()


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
        key, val = key.strip().removeprefix("export ").strip(), _value(val)
        if key and key not in environ:
            environ[key] = val
            n += 1
    return n
