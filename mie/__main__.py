"""Entry point: python -m mie"""
import logging
import os
import sqlite3
import sys

from mie.config import load_env_file
from mie.providers.registry import build_providers
from mie.security import from_env, startup_problems
from mie.server import Server
from mie.cache import from_env as cache_from_env
from mie.conversations import from_env as conversations_from_env
from mie.recording import db_path, open_telemetry


def main() -> int:
    load_env_file(os.environ.get("MIE_ENV_FILE", ".env"))
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(message)s")
    env_file = os.environ.get("MIE_ENV_FILE", ".env")
    host, raw_port = os.environ.get("HOST", "127.0.0.1"), os.environ.get("PORT", "8000").strip()
    if not (raw_port.isdigit() and 1 <= int(raw_port) <= 65535):
        print(f"ERROR: PORT must be a number between 1 and 65535 (got {raw_port!r})", file=sys.stderr)
        return 2
    port = int(raw_port)
    token = os.environ.get("APP_TOKEN", "")
    errors, warnings = startup_problems(dict(os.environ), host, env_file)
    for w in warnings:
        print("WARNING:", w, file=sys.stderr)
    if errors:
        for e in errors:
            print("ERROR:", e, file=sys.stderr)
        return 2
    providers = build_providers()
    for name in dict.fromkeys(n.strip().lower() for n in os.environ.get("MIE_PREFER", "").split(",") if n.strip()):
        if name not in providers:
            print(f"WARNING: MIE_PREFER lists {name!r}, which is not a configured provider (configured: {', '.join(providers) or 'none'})", file=sys.stderr)
    db = db_path(os.environ)
    content = os.environ.get("STORE_CONTENT", "") == "1"
    days = os.environ.get("MIE_RETENTION_DAYS", "")
    try:
        telemetry = open_telemetry(dict(os.environ), store_content=content)
    except (OSError, sqlite3.Error) as e:
        print(f"ERROR: cannot open the usage database {db!r}: {e}. Set MIE_DB to a writable path, or MIE_DB=off.", file=sys.stderr)
        return 2
    telemetry.attach(providers)
    cache = cache_from_env(dict(os.environ))
    print(f"Cache: {'on, ' + str(int(cache.ttl)) + ' s' + (', all temperatures' if cache.cache_all else ', temperature 0 only') if cache.enabled else 'off'}")
    print(f"Storage: {'memory only' if db == 'off' else db}; prompts/answers {'STORED' if content else 'not stored (metadata only)'}"
          f"{'; retention ' + days + ' days' if days.isdigit() else ''}")
    print(f"MIE listening on http://{host}:{port}  providers: {', '.join(providers) or 'none (see .env.example)'}")
    try:
        server = Server((host, port), providers, token, telemetry, from_env(dict(os.environ)), cache,
                        conversations_from_env(dict(os.environ), telemetry.store))
    except OSError as e:
        print(f"ERROR: cannot listen on {host}:{port}: {e.strerror or e}. Is another copy running? Change PORT.", file=sys.stderr)
        return 2
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
