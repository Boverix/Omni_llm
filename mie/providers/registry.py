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


def _int(text: str) -> int | None:
    return int(text) if text.isdigit() and int(text) > 0 else None


def _float(text: str) -> float | None:
    try:
        v = float(text)
    except ValueError:
        return None
    return v if 0 < v <= 3600 else None


def _get(env, name: str, tier: str | None, suffix: str) -> str:
    """A per-provider setting. A tier instance (`<NAME>_MODEL_<TIER>`) may override it with `<NAME>_<TIER>_<SUFFIX>`;
    otherwise it inherits the provider's own `<NAME>_<SUFFIX>`."""
    if tier and (v := env.get(f"{name.upper()}_{tier.upper()}_{suffix}", "").strip()):
        return v
    return env.get(f"{name.upper()}_{suffix}", "").strip()


def _tiers(env, name: str) -> list[str]:
    """Tier names configured as `<NAME>_MODEL_<TIER>` (letters and digits), sorted for a stable order."""
    prefix = f"{name.upper()}_MODEL_"
    return sorted(k[len(prefix):].lower() for k, v in env.items()
                  if k.startswith(prefix) and k[len(prefix):].isalnum() and k[len(prefix):].isascii() and isinstance(v, str) and v.strip())


def build_providers(env: dict[str, str] | None = None) -> dict[str, Provider]:
    env = os.environ if env is None else env
    out: dict[str, Provider] = {}
    for name, preset in PRESETS.items():
        key = env.get(f"{name.upper()}_API_KEY", "").strip()
        if preset.needs_key and not key:
            continue
        base = preset.base_url
        if "{CLOUDFLARE_ACCOUNT_ID}" in base:
            acct = env.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
            if not acct:
                continue
            base = base.replace("{CLOUDFLARE_ACCOUNT_ID}", acct)
        base = env.get(f"{name.upper()}_BASE_URL", base)
        # one provider account can serve several models: `<NAME>_MODEL` is the provider itself, `<NAME>_MODEL_<TIER>` adds
        # an instance called `<name>:<tier>` with its own counters, cooldowns and tag `<tier>` (e.g. fast, strong)
        instances = [(name, None, env.get(f"{name.upper()}_MODEL", "").strip())]
        instances += [(f"{name}:{t}", t, env.get(f"{name.upper()}_MODEL_{t.upper()}", "").strip()) for t in _tiers(env, name)]
        for inst, tier, model in instances:
            if not model:
                continue
            privacy, tags = env.get(f"{name.upper()}_PRIVACY", preset.privacy), set(preset.tags)
            if tier:
                tags.add(tier)
            if not preset.needs_key and (urlparse(base).hostname or "") not in LOOPBACK:
                # The preset promises "prompts never leave this machine". Pointed at another host (even on your LAN)
                # that is no longer something we can know, so it must be declared: <NAME>_PRIVACY=no-training.
                tags.discard("local")
                if f"{name.upper()}_PRIVACY" not in env:
                    privacy = "unknown"
            rpm, ctx = _get(env, name, tier, "RPM"), _get(env, name, tier, "CONTEXT")
            p = OpenAICompatProvider(
                inst, base, key, model,
                privacy=privacy,
                rpm_limit=int(rpm) if rpm.isdigit() else None,
                rpd_limit=_int(_get(env, name, tier, "RPD")), tpd_limit=_int(_get(env, name, tier, "TPD")),
                tags=frozenset(tags) | frozenset(t.strip().lower() for t in _get(env, name, tier, "TAGS").split(",") if t.strip()),
                timeout=_float(_get(env, name, tier, "TIMEOUT")) or preset.timeout,
                context_tokens=int(ctx) if ctx.isdigit() else None,
            )
            p.env_name, p.model_setting = name.upper(), f"{name.upper()}_MODEL" + (f"_{tier.upper()}" if tier else "")
            out[inst] = p
    prefer = [n.strip().lower() for n in env.get("MIE_PREFER", "").split(",") if n.strip()]
    for rank_, name in enumerate(dict.fromkeys(prefer)):      # unknown names are ignored here; the server warns at startup
        if name in out:
            out[name].priority = rank_
    return out


def configured_names(env: dict[str, str] | None = None) -> list[str]:
    return list(build_providers(env))
