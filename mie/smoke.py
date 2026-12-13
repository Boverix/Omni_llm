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
import time

from mie import __version__
from mie.calls import _call, list_models_tracked
from mie.config import load_env_file
from mie.providers.base import Provider
from mie.providers.openai_compat import HTML_MARK
from mie.providers.registry import build_providers
from mie.recording import attach_cli_recording
from mie.schemas import ChatRequest

HINTS = {
    "auth": "key rejected (401): check <NAME>_API_KEY",
    "permission": "key valid but no access (403): check model access, region or account tier",
    "billing": ("provider wants payment or credits (402): this model or account is not covered by the free tier. Pick a "
                "free model: python -m mie.smoke --list <name> --filter free (OpenRouter's free ids usually end in ':free')"),
    "bad_request": "HTTP 400/404: check <NAME>_BASE_URL and <NAME>_MODEL (GET /api/providers/<name>/models lists valid ids)",
    "rate_limit": "rate or quota limit hit: wait, or lower usage",
    "timeout": ("no answer in time: provider slow or unreachable, or raise <NAME>_TIMEOUT. If this is your own model server it "
                "may still be busy with earlier requests (a client that gives up does not always stop it): check its "
                "console, restart it, and serve one request at a time"),
    "network": "cannot connect: check the URL, your network or proxy allow-list (or that a local server is running)",
    "server": "provider-side error or an empty/malformed reply: retry later; if it persists, check the model id",
    "overloaded": "provider is overloaded: retry later",
    "too_large": "request rejected as too large",
    "context_exceeded": "prompt exceeded the model's context window",
    "cancelled": "the request was cancelled by the client before the provider finished",
    "truncated": "the reply was cut off before any text (reasoning models think first): raise max_tokens or disable thinking",
}
PROMPT = "Reply with the single word: OK"


SLOW_MS = 20_000


def _canon(x: str) -> str:
    """Forms that are the same model to the provider: Gemini lists 'models/<id>' but accepts '<id>'; llama.cpp lists a
    file path or '<file>.gguf' and ignores the name; ids are case-insensitive for our purposes."""
    x = x.strip()
    if x.startswith("models/"):
        x = x[len("models/"):]
    if x.startswith("/") or "\\" in x or (len(x) > 2 and x[1] == ":"):      # a filesystem path
        x = x.replace("\\", "/").rsplit("/", 1)[-1]
    return (x[:-5] if x.lower().endswith(".gguf") else x).lower()


def match_model(names: list[str], model: str) -> tuple[str, str | None]:
    """How the configured model relates to the provider's list: 'exact', 'equivalent' (works as is),
    'needs_full_id' (the list has it under a vendor prefix, e.g. 'openai/gpt-oss-120b': a bare name is REJECTED by APIs
    that treat the prefix as part of the id) or 'missing'. Second value: the listed id to use."""
    for n in names:
        if n == model:
            return "exact", n
    for n in names:
        if _canon(n) == _canon(model):
            return "equivalent", n
    tail = lambda x: _canon(x).rsplit("/", 1)[-1]
    for n in names:
        if tail(n) == tail(model):
            return "needs_full_id", n
    return "missing", None


async def check_provider(p: Provider, timeout: float = 30.0, check_models: bool = True, force_timeout: bool = False) -> dict:
    """Check one provider. `force_timeout` makes `timeout` win over the provider's own (longer) default."""
    saved = p.timeout
    if force_timeout:
        p.timeout = timeout
    try:
        return await _check(p, timeout, check_models)
    finally:
        p.timeout = saved


def _names(p: Provider) -> tuple[str, str]:
    """(NAME for <NAME>_API_KEY etc., the setting holding the model id). Tier instances like 'groq:strong' use GROQ_MODEL_STRONG."""
    n = p.env_name or p.name.upper()
    return n, p.model_setting or f"{n}_MODEL"


def _name_warnings(p: Provider) -> list[str]:
    """Mistakes that show up in the MODEL setting itself."""
    n, setting = _names(p)
    out = []
    if p.model.startswith(("http://", "https://")):
        out.append(f"the model name looks like a URL: did you put the address in {setting}? "
                   f"It belongs in {n}_BASE_URL; the model is the name the server serves")
    if any(c.isspace() for c in p.model):
        out.append(f"the model name contains whitespace: check {setting} in .env (a trailing '# comment' or stray text?)")
    return out


async def _check_models(p: Provider, timeout: float, out: dict) -> None:
    n, setting = _names(p)
    try:
        names = await list_models_tracked(p, timeout)
    except Exception as e:                      # a missing /models endpoint is common and not fatal
        out["warnings"].append(f"model list unavailable ({getattr(e, 'kind', type(e).__name__)})")
        return
    status, listed_id = match_model(names, p.model)
    out["models_listed"] = status in ("exact", "equivalent")
    if status == "needs_full_id":
        out["suggested_model"] = listed_id
        out["warnings"].append(f"the provider lists this model as '{listed_id}': set {setting} to exactly that "
                               "(APIs with vendor prefixes reject the bare name)")
    elif status == "missing":
        shown = ", ".join(names[:5]) + (f" (+{len(names) - 5} more)" if len(names) > 5 else "")
        out["warnings"].append(f"configured model is not in the provider's model list; it offers: {shown or 'nothing'}"
                               + ("  (a local server with a single model usually ignores the name)" if len(names) == 1 else ""))


async def _check_chat(p: Provider, timeout: float, out: dict):
    """One tiny completion. Fills `out` and returns the raw result."""
    req = ChatRequest(prompt=PROMPT, temperature=0.0, max_tokens=64)   # room for models that think first
    started = time.monotonic()
    res = await _call(p, req, timeout, retries=0)
    elapsed_ms = int((time.monotonic() - started) * 1000)
    if res.error_kind == "truncated":
        # Reachable, authenticated and answering - it just spent the tiny test budget thinking. That is a property of
        # the model, so report it as working with a warning, not as a failure.
        out.update(chat_ok=True, latency_ms=elapsed_ms, finish_reason="length")
        out["warnings"].append("reasoning model: it used all 64 test tokens thinking and returned no text. It works, but "
                               "give it a generous max_tokens (several hundred or more) or turn thinking off "
                               "(Qwen3 documents a /no_think switch; check your server's help for a reasoning option)")
    elif res.ok:
        out.update(chat_ok=True, latency_ms=res.latency_ms, finish_reason=res.finish_reason,
                   usage_reported=isinstance(res.usage.get("total_tokens"), int))
        if "ok" not in res.text.lower():
            out["warnings"].append("reply did not contain 'OK' (model may ignore instructions)")
        if not out["usage_reported"]:
            out["warnings"].append("no token usage reported: token quotas will not be tracked for this provider")
        out["limits_reported"] = bool(p.health.snapshot()["reported"])
    return res


def _explain_failure(p: Provider, res, out: dict) -> None:
    hint = HINTS.get(res.error_kind, "unexpected failure")
    if HTML_MARK in (res.error or ""):
        hint = ("this URL answers with a web page, not an API: another server (a web server, a proxy, a router page) "
                "is listening there, or the base URL is wrong. Set <NAME>_BASE_URL to the exact http://HOST:PORT/v1 "
                "of your model server")
    if out.get("suggested_model") and res.error_kind == "bad_request":
        hint = (f"the model id is wrong: the provider lists it as '{out['suggested_model']}'. "
                f"Set <NAME>_MODEL to exactly that")
    n, setting = _names(p)
    out.update(error_kind=res.error_kind, error=(res.error or "")[:200],
               hint=hint.replace("<NAME>_MODEL", setting).replace("<NAME>", n).replace("<name>", p.name))


async def _check(p: Provider, timeout: float, check_models: bool) -> dict:
    out: dict = {"provider": p.name, "model": p.model, "models_listed": None, "chat_ok": False, "latency_ms": None,
                 "error_kind": None, "error": None, "hint": None, "suggested_model": None, "usage_reported": False,
                 "finish_reason": None, "limits_reported": False, "warnings": _name_warnings(p)}
    if check_models:
        await _check_models(p, timeout, out)
    res = await _check_chat(p, timeout, out)
    if out["chat_ok"] and (out["latency_ms"] or 0) > SLOW_MS:
        out["warnings"].append(f"slow: {out['latency_ms'] / 1000:.0f} s for a one-word reply. Multi-step modes (consensus, "
                               "verify, debate) will take minutes with this provider; prefer it for single/multi, keep "
                               f"it out of the judge role (JUDGE_PROVIDER=...) and raise {p.name.upper()}_TIMEOUT if needed")
    if not out["chat_ok"]:
        _explain_failure(p, res, out)
    return out


def format_report(results: list[dict]) -> str:
    lines = [f"{'provider':<12}{'model':<34}{'chat':<6}{'ms':>6}  {'listed':<7}{'usage':<6}{'limits':<6}"]
    for r in results:
        listed = {True: "yes", False: "NO", None: "n/a"}[r["models_listed"]]
        lines.append(f"{r['provider']:<12}{r['model'][:32]:<34}{'OK' if r['chat_ok'] else 'FAIL':<6}"
                     f"{r['latency_ms'] if r['latency_ms'] is not None else '-':>6}  {listed:<7}"
                     f"{'yes' if r['usage_reported'] else 'no':<6}{'yes' if r.get('limits_reported') else 'no':<6}")
        if not r["chat_ok"]:
            lines.append(f"    -> [{r['error_kind']}] {r['error']}\n    -> {r['hint']}")
        lines += [f"    ! {w}" for w in r["warnings"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--providers", default="", help="comma list; default: all configured")
    ap.add_argument("--no-models", action="store_true", help="skip the model-list request")
    ap.add_argument("--timeout", type=float, default=None, help="seconds per request, overriding each provider's own timeout")
    ap.add_argument("--no-record", action="store_true", help="do not record these requests in the usage database (MIE_DB)")
    ap.add_argument("--list", metavar="PROVIDER", help="print the model ids this provider offers, then exit")
    ap.add_argument("--filter", default="", help="with --list: only ids containing this text (case-insensitive)")
    a = ap.parse_args(argv)
    load_env_file(os.environ.get("MIE_ENV_FILE", ".env"))
    providers = build_providers()
    recording = attach_cli_recording(providers, dict(os.environ), a.no_record)
    try:
        return _run(a, providers)
    finally:
        if recording:
            recording.detach()


def _run(a: argparse.Namespace, providers: dict) -> int:
    if a.list:
        if a.list not in providers:
            print(f"Not configured: {a.list}", file=sys.stderr)
            return 2
        try:
            names = asyncio.run(list_models_tracked(providers[a.list], a.timeout or 30.0))
        except Exception as e:
            print(f"Could not list models: {getattr(e, 'kind', type(e).__name__)}: {e}", file=sys.stderr)
            return 1
        shown = [n for n in names if a.filter.lower() in n.lower()]
        print("\n".join(shown[:200]) + (f"\n... and {len(shown) - 200} more (use --filter)" if len(shown) > 200 else ""))
        print(f"# {len(shown)} of {len(names)} models; set {_names(providers[a.list])[1]} to one of them exactly", file=sys.stderr)
        return 0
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
        return [await check_provider(p, a.timeout or 30.0, not a.no_models, force_timeout=a.timeout is not None)
                for p in chosen]   # sequential: gentle on limits

    print(f"MIE {__version__}: checking {len(chosen)} provider(s), up to 2 small requests each.")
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
