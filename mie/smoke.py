"""Live smoke check: does each configured provider actually work with your key, model and endpoint?

    python -m mie.smoke [--providers groq,gemini] [--no-models]

Costs at most 2 requests per provider (a model-list call and one tiny completion). It exists because
endpoints, model ids and response formats change; run it after editing .env and when something breaks.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

from mie.calls import _call
from mie.config import load_env_file
from mie.providers.base import Provider
from mie.providers.openai_compat import HTML_MARK
from mie.providers.registry import build_providers
from mie.schemas import ChatRequest

HINTS = {
    "auth": "key rejected (401): check <NAME>_API_KEY",
    "permission": "key valid but no access (403): check model access, region or account tier",
    "billing": "provider wants payment or credits (402)",
    "bad_request": "HTTP 400/404: check <NAME>_BASE_URL and <NAME>_MODEL (GET /api/providers/<name>/models lists valid ids)",
    "rate_limit": "rate or quota limit hit: wait, or lower usage",
    "timeout": "no answer in time: provider slow or unreachable, or raise <NAME>_TIMEOUT",
    "network": "cannot connect: check the URL, your network or proxy allow-list (or that a local server is running)",
    "server": "provider-side error or an empty/malformed reply: retry later; if it persists, check the model id",
    "overloaded": "provider is overloaded: retry later",
    "too_large": "request rejected as too large",
    "context_exceeded": "prompt exceeded the model's context window",
}
PROMPT = "Reply with the single word: OK"


def _listed(name: str, model: str) -> bool:
    tail = lambda x: x.rsplit("/", 1)[-1]          # Gemini lists 'models/<id>'; OpenRouter 'vendor/<id>'
    return name == model or tail(name) == tail(model)


async def check_provider(p: Provider, timeout: float = 30.0, check_models: bool = True) -> dict:
    out: dict = {"provider": p.name, "model": p.model, "models_listed": None, "chat_ok": False, "latency_ms": None,
                 "error_kind": None, "error": None, "hint": None, "usage_reported": False, "finish_reason": None,
                 "warnings": []}
    if p.model.startswith(("http://", "https://")):
        out["warnings"].append(f"the model name looks like a URL: did you put the address in {p.name.upper()}_MODEL? "
                               f"It belongs in {p.name.upper()}_BASE_URL; the model is the name the server serves")
    if any(c.isspace() for c in p.model):
        out["warnings"].append(f"the model name contains whitespace: check {p.name.upper()}_MODEL in .env "
                               "(a trailing '# comment' or stray text?)")
    if check_models:
        try:
            names = await p.list_models(timeout)
            out["models_listed"] = any(_listed(n, p.model) for n in names)
            if not out["models_listed"]:
                out["warnings"].append("configured model is not in the provider's model list")
        except Exception as e:                      # a missing /models endpoint is common and not fatal
            out["warnings"].append(f"model list unavailable ({getattr(e, 'kind', type(e).__name__)})")
    req = ChatRequest(prompt=PROMPT, temperature=0.0, max_tokens=64)   # room for models that think first
    res = await _call(p, req, timeout, retries=0)
    if res.ok:
        out.update(chat_ok=True, latency_ms=res.latency_ms, finish_reason=res.finish_reason,
                   usage_reported=isinstance(res.usage.get("total_tokens"), int))
        if "ok" not in res.text.lower():
            out["warnings"].append("reply did not contain 'OK' (model may ignore instructions)")
        if not out["usage_reported"]:
            out["warnings"].append("no token usage reported: token quotas will not be tracked for this provider")
    else:
        hint = HINTS.get(res.error_kind, "unexpected failure")
        if HTML_MARK in (res.error or ""):
            hint = ("this URL answers with a web page, not an API: another server (a web server, a proxy, a router page) "
                    "is listening there, or the base URL is wrong. Set <NAME>_BASE_URL to the exact http://HOST:PORT/v1 "
                    "of your model server")
        out.update(error_kind=res.error_kind, error=(res.error or "")[:200],
                   hint=hint.replace("<NAME>", p.name.upper()).replace("<name>", p.name))
    return out


def format_report(results: list[dict]) -> str:
    lines = [f"{'provider':<12}{'model':<34}{'chat':<6}{'ms':>6}  {'listed':<7}{'usage':<6}"]
    for r in results:
        listed = {True: "yes", False: "NO", None: "n/a"}[r["models_listed"]]
        lines.append(f"{r['provider']:<12}{r['model'][:32]:<34}{'OK' if r['chat_ok'] else 'FAIL':<6}"
                     f"{r['latency_ms'] if r['latency_ms'] is not None else '-':>6}  {listed:<7}"
                     f"{'yes' if r['usage_reported'] else 'no':<6}")
        if not r["chat_ok"]:
            lines.append(f"    -> [{r['error_kind']}] {r['error']}\n    -> {r['hint']}")
        lines += [f"    ! {w}" for w in r["warnings"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--providers", default="", help="comma list; default: all configured")
    ap.add_argument("--no-models", action="store_true", help="skip the model-list request")
    ap.add_argument("--timeout", type=float, default=30.0)
    a = ap.parse_args(argv)
    load_env_file(os.environ.get("MIE_ENV_FILE", ".env"))
    providers = build_providers()
    wanted = [n for n in a.providers.split(",") if n]
    unknown = [n for n in wanted if n not in providers]
    if unknown:
        print(f"Not configured: {', '.join(unknown)}", file=sys.stderr)
        return 2
    chosen = [providers[n] for n in wanted] if wanted else list(providers.values())
    if not chosen:
        print("No providers configured (see .env.example).", file=sys.stderr)
        return 2

    async def run() -> list[dict]:
        return [await check_provider(p, a.timeout, not a.no_models) for p in chosen]   # sequential: gentle on limits

    print(f"Checking {len(chosen)} provider(s): up to 2 small requests each.")
    pkg_logger = logging.getLogger("mie")
    old_level = pkg_logger.level
    pkg_logger.setLevel(logging.ERROR)   # the table below already reports every failure; skip the duplicate log lines
    try:
        results = asyncio.run(run())
    finally:
        pkg_logger.setLevel(old_level)
    print(format_report(results))
    return 0 if all(r["chat_ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
