"""Show or reset what MIE has learned from outcomes (see mie/learning.py).

    python -m mie.learn            # the table: per provider and task kind, win rates and how many outcomes stand behind them
    python -m mie.learn --reset    # forget it all (asks first; --yes skips the question)

Reads the database named by MIE_DB. The table is only used for routing while MIE_ADAPTIVE=1.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from mie.config import load_env_file
from mie.learning import aggregate
from mie.recording import db_path
from mie.store import Store
from mie.telemetry import SKILL_DAYS


def format_table(skill: dict, adaptive: bool) -> str:
    if not skill:
        return "Nothing learned yet: outcomes are recorded as requests run (consensus, verify and agents teach the most)."
    rows = [("provider", "task kind", "quality", "reliability")]

    def cell(group: dict, name: str) -> str:
        w, n = group.get(name, (0.0, 0.0))
        return f"{w / n:.0%} of {n:.0f}" if n else "-"
    for (provider, kind), groups in sorted(skill.items()):
        rows.append((provider, kind, cell(groups, "quality"), cell(groups, "reliability")))
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
    lines.append("")
    lines.append("Rates are weighted: recent outcomes count more, calculator checks count three times. Each provider is compared "
                 "with the others when ranking.")
    lines.append("Used for routing: yes (MIE_ADAPTIVE=1)." if adaptive else "Used for routing: no (set MIE_ADAPTIVE=1 to use it).")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reset", action="store_true", help="forget everything learned")
    ap.add_argument("--yes", action="store_true", help="with --reset: do not ask")
    a = ap.parse_args(argv)
    load_env_file(os.environ.get("MIE_ENV_FILE", ".env"))
    path = db_path(dict(os.environ))
    if path == "off" or (path != ":memory:" and not os.path.exists(path)):
        print("No database (MIE_DB is off or the file does not exist yet): nothing learned.")
        return 0
    store = Store(path)
    try:
        if a.reset:
            if not a.yes and input("Forget everything MIE has learned about the providers? [y/N] ").strip().lower() != "y":
                print("Nothing changed.")
                return 1
            print(f"Forgot {store.clear_outcomes()} outcomes.")
            return 0
        now = time.time()
        print(format_table(aggregate(store.outcomes(now - SKILL_DAYS * 86400), now), os.environ.get("MIE_ADAPTIVE") == "1"))
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
