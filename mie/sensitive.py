"""Detect secrets and card numbers in text BEFORE it is sent to a third-party provider.

Deliberately conservative (few false positives) and value-free: findings carry the kind and position,
never the matched text, so nothing sensitive can leak through logs or error messages.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

PATTERNS: list[tuple[str, re.Pattern]] = [(k, re.compile(p)) for k, p in [
    ("private_key", r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY(?: BLOCK)?-----"),
    ("aws_access_key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("google_api_key", r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    ("api_key", r"\bsk-[A-Za-z0-9_\-]{20,}\b"),                 # OpenAI / Anthropic / OpenRouter style
    ("api_key", r"\bgsk_[A-Za-z0-9]{20,}\b"),                   # Groq style
    ("api_key", r"\bhf_[A-Za-z0-9]{30,}\b"),                    # Hugging Face style
    ("github_token", r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})\b"),
    ("slack_token", r"\bxox[abprs]-[A-Za-z0-9\-]{10,}\b"),
    ("stripe_key", r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}\b"),
    ("jwt", r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
]]
# `password = "..."` style assignments: only long values mixing letters and digits (skips `token = get_token()`).
ASSIGNMENT = re.compile(r"""(?i)\b(?:api[_-]?key|secret|access[_-]?token|auth[_-]?token|passwd|password|pwd)\b"""
                        r"""\s*[:=]\s*['"]?([A-Za-z0-9_\-./+=]{16,})""")
CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


@dataclass(frozen=True)
class Finding:
    kind: str
    start: int
    end: int


def _luhn(digits: str) -> bool:
    if len(set(digits)) == 1:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def scan(text: str, known_secrets: frozenset[str] | set[str] = frozenset()) -> list[Finding]:
    found: list[Finding] = []
    for secret in known_secrets:                       # the strongest signal: one of YOUR configured keys
        i = text.find(secret)
        while i != -1:
            found.append(Finding("configured_secret", i, i + len(secret)))
            i = text.find(secret, i + len(secret))
    for kind, rx in PATTERNS:
        found += [Finding(kind, m.start(), m.end()) for m in rx.finditer(text)]
    for m in ASSIGNMENT.finditer(text):
        v = m.group(1)
        if any(c.isdigit() for c in v) and any(c.isalpha() for c in v):
            found.append(Finding("credential_assignment", m.start(1), m.end(1)))
    for m in CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            found.append(Finding("card_number", m.start(), m.start() + len(m.group().rstrip(" -"))))
    return _merge(found)


def _merge(found: list[Finding]) -> list[Finding]:
    """Drop findings covered by an earlier/longer one (e.g. an sk- key also matching an assignment)."""
    out: list[Finding] = []
    for f in sorted(found, key=lambda f: (f.start, -(f.end - f.start))):
        if out and f.start < out[-1].end:
            if f.end > out[-1].end:
                out[-1] = Finding(out[-1].kind, out[-1].start, f.end)
            continue
        out.append(f)
    return out


def mask(text: str, findings: list[Finding]) -> str:
    for f in sorted(findings, key=lambda f: -f.start):
        text = text[:f.start] + f"[REDACTED:{f.kind}]" + text[f.end:]
    return text
