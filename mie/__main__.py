"""Entry point: python -m mie"""
import logging
import os
import sys

from mie.config import load_env_file
from mie.providers.registry import build_providers
from mie.security import from_env, startup_problems
from mie.server import Server
from mie.store import Store
from mie.telemetry import Telemetry


def main() -> int:
    load_env_file(os.environ.get("MIE_ENV_FILE", ".env"))
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(message)s")
    env_file = os.environ.get("MIE_ENV_FILE", ".env")
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "8000"))
    token = os.environ.get("APP_TOKEN", "")
    errors, warnings = startup_problems(dict(os.environ), host, env_file)
    for w in warnings:
        print("WARNING:", w, file=sys.stderr)
    if errors:
        for e in errors:
            print("ERROR:", e, file=sys.stderr)
        return 2
    providers = build_providers()
    db = os.environ.get("MIE_DB", "mie.db")
    content = os.environ.get("STORE_CONTENT", "") == "1"
    days = os.environ.get("MIE_RETENTION_DAYS", "")
    telemetry = Telemetry(Store(":memory:" if db == "off" else db, store_content=content),
                          int(days) if days.isdigit() and int(days) > 0 else None)
    telemetry.attach(providers)
    print(f"Storage: {'memory only' if db == 'off' else db}; prompts/answers {'STORED' if content else 'not stored (metadata only)'}"
          f"{'; retention ' + days + ' days' if days.isdigit() else ''}")
    print(f"MIE listening on http://{host}:{port}  providers: {', '.join(providers) or 'none (see .env.example)'}")
    try:
        Server((host, port), providers, token, telemetry, from_env(dict(os.environ))).serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
