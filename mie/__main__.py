"""Entry point: python -m mie"""
import logging
import os
import sys

from mie.config import load_env_file
from mie.providers.registry import build_providers
from mie.server import Server


def main() -> int:
    load_env_file(os.environ.get("MIE_ENV_FILE", ".env"))
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(message)s")
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "8000"))
    token = os.environ.get("APP_TOKEN", "")
    providers = build_providers()
    if host not in ("127.0.0.1", "localhost", "::1") and not token:
        print("Refusing to listen on a non-local address without APP_TOKEN set.", file=sys.stderr)
        return 2
    print(f"MIE listening on http://{host}:{port}  providers: {', '.join(providers) or 'none (see .env.example)'}")
    try:
        Server((host, port), providers, token).serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
