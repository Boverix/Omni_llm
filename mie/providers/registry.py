"""Provider presets and construction from environment variables.

A provider is enabled only when BOTH `<NAME>_API_KEY` and `<NAME>_MODEL` are set.
No model ids are hardcoded: providers rename and retire models, so you choose them
(use GET /api/providers/{name}/models to list what your key can actually access).
Endpoints below are the providers' documented OpenAI-compatible bases at time of
writing - verify against current docs if a provider starts returning 404s.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse

from mie.providers.base import Provider
from mie.providers.openai_compat import OpenAICompatProvider


@dataclass(frozen=True)
class Preset:
    name: str
    base_url: str
    privacy: str = "unknown"
    needs_key: bool = True            # local servers run without one
    tags: tuple = ()
    timeout: float | None = None      # local models can be slow; remote ones use the request default


PRESETS: dict[str, Preset] = {p.name: p for p in [
    Preset("gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "may-train"),
    Preset("groq", "https://api.groq.com/openai/v1"),
    Preset("openrouter", "https://openrouter.ai/api/v1"),
    Preset("sambanova", "https://api.sambanova.ai/v1"),
    Preset("cerebras", "https://api.cerebras.ai/v1"),
    Preset("nvidia", "https://integrate.api.nvidia.com/v1"),   # NVIDIA NIM hosted API (build.nvidia.com); ids look like vendor/model
    # Local servers (OpenAI-compatible endpoints on your own machine): no key, no quota, prompts never leave the
    # machine, so they qualify for privacy=no-training requests. Default ports are the servers' own defaults.
    Preset("ollama", "http://localhost:11434/v1", "no-training", needs_key=False, tags=("local",), timeout=180),
    Preset("lmstudio", "http://localhost:1234/v1", "no-training", needs_key=False, tags=("local",), timeout=180),
    Preset("llamacpp", "http://localhost:8080/v1", "no-training", needs_key=False, tags=("local",), timeout=180),
    # Cloudflare needs the account id in the URL; handled below.
    Preset("cloudflare", "https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1"),
]}


LOOPBACK = ("localhost", "127.0.0.1", "::1")


def _int(env, key: str) -> int | None:
    v = env.get(key, "").strip()
    return int(v) if v.isdigit() and int(v) > 0 else None


def _float(env, key: str) -> float | None:
    try:
        v = float(env.get(key, "").strip())
    except ValueError:
        return None
    return v if 0 < v <= 3600 else None


def build_providers(env: dict[str, str] | None = None) -> dict[str, Provider]:
    env = os.environ if env is None else env
    out: dict[str, Provider] = {}
    for name, preset in PRESETS.items():
        key = env.get(f"{name.upper()}_API_KEY", "").strip()
        model = env.get(f"{name.upper()}_MODEL", "").strip()
        if not model or (preset.needs_key and not key):
            continue
        base = preset.base_url
        if "{CLOUDFLARE_ACCOUNT_ID}" in base:
            acct = env.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
            if not acct:
                continue
            base = base.replace("{CLOUDFLARE_ACCOUNT_ID}", acct)
        base = env.get(f"{name.upper()}_BASE_URL", base)
        privacy, tags = env.get(f"{name.upper()}_PRIVACY", preset.privacy), set(preset.tags)
        if not preset.needs_key and (urlparse(base).hostname or "") not in LOOPBACK:
            # The preset promises "prompts never leave this machine". Pointed at another host (even on your LAN)
            # that is no longer something we can know, so it must be declared: <NAME>_PRIVACY=no-training.
            tags.discard("local")
            if f"{name.upper()}_PRIVACY" not in env:
                privacy = "unknown"
        rpm = env.get(f"{name.upper()}_RPM", "").strip()
        out[name] = OpenAICompatProvider(
            name, base, key, model,
            privacy=privacy,
            rpm_limit=int(rpm) if rpm.isdigit() else None,
            rpd_limit=_int(env, f"{name.upper()}_RPD"), tpd_limit=_int(env, f"{name.upper()}_TPD"),
            tags=frozenset(tags) | frozenset(t.strip().lower() for t in env.get(f"{name.upper()}_TAGS", "").split(",") if t.strip()),
            timeout=_float(env, f"{name.upper()}_TIMEOUT") or preset.timeout,
            context_tokens=int(ctx) if (ctx := env.get(f"{name.upper()}_CONTEXT", "").strip()).isdigit() else None,
        )
    prefer = [n.strip().lower() for n in env.get("MIE_PREFER", "").split(",") if n.strip()]
    for rank_, name in enumerate(dict.fromkeys(prefer)):      # unknown names are ignored here; the server warns at startup
        if name in out:
            out[name].priority = rank_
    return out


def configured_names(env: dict[str, str] | None = None) -> list[str]:
    return list(build_providers(env))
