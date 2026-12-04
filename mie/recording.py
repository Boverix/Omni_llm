"""Open the shared usage database (SQLite) for the server and the command-line tools.

The daily request/token caps (<NAME>_RPD / <NAME>_TPD) are only accurate if EVERY process that calls a provider records
into the same database: the server, `python -m mie.smoke` and `python -m mie.evaluate` all do, and a running server
re-reads the totals periodically so it notices calls made by the others.
"""
from __future__ import annotations

from mie.providers.base import Provider
from mie.store import Store
from mie.telemetry import Telemetry


def db_path(env: dict[str, str]) -> str:
    return env.get("MIE_DB", "mie.db").strip() or "mie.db"


def open_telemetry(env: dict[str, str], *, store_content: bool = False, memory_if_off: bool = True) -> Telemetry | None:
    """Telemetry bound to MIE_DB. `MIE_DB=off` means memory only (server) or nothing at all (CLI tools)."""
    path = db_path(env)
    if path == "off":
        if not memory_if_off:
            return None
        path = ":memory:"
    days = env.get("MIE_RETENTION_DAYS", "").strip()
    return Telemetry(Store(path, store_content=store_content), int(days) if days.isdigit() and int(days) > 0 else None,
                     adaptive=env.get("MIE_ADAPTIVE", "").strip() == "1")


def attach_cli_recording(providers: dict[str, Provider], env: dict[str, str], disabled: bool = False) -> Telemetry | None:
    """For smoke/evaluate: record this process's provider calls so quota counters stay correct. None if disabled."""
    if disabled:
        return None
    tel = open_telemetry(env, memory_if_off=False)
    if tel is not None:
        tel.attach(providers)
    return tel
