"""Independent checks on an answer: deterministic, no model involved, nothing is executed.

A model can be confidently wrong and several models can be wrong together, so agreement between them proves nothing.
What can be checked without a model is checked here, claim by claim:

* `arithmetic`    - `a + b * c = d` written in the answer is recomputed exactly (`tools.safe_eval`).
* `date`          - "2024-03-15 is a Friday" and "N days between D1 and D2" are recomputed with the calendar.
* `json`          - a fenced ```json block (or the whole answer, when it looks like JSON) must parse, and must satisfy the
                    request's `json_schema` when one is given (a documented subset of JSON Schema).
* `python_syntax` - a fenced ```python block must parse. It is never run, imported or evaluated: that would execute model
                    output. A parsing block is a weak result and says nothing about whether the code works.

Not done on purpose: running code or tests (unsafe without a real sandbox), checking citations or URLs (needs network access
driven by model output), databases and files (MIE has none of them).

Adding a check = a `Verifier` subclass with `name` and `check()`, registered in `VERIFIERS`. A verifier sees untrusted text:
it must be linear-time and bounded; `run_checks` additionally turns any exception into an "inconclusive" result.
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import re
from dataclasses import dataclass, field

from mie.tools import ToolError, check_claim, safe_eval

MAX_TEXT = 20_000          # characters of an answer that are examined
MAX_CHECKS = 30            # checks reported per text
MAX_CLAIM_CHARS = 80       # how much of a claim is quoted back
MAX_SCHEMA_DEPTH = 8
MAX_ERRORS = 5
CONFIRMED, REFUTED, INCONCLUSIVE = "confirmed", "refuted", "inconclusive"


@dataclass
class Check:
    verifier: str
    claim: str
    status: str                 # confirmed | refuted | inconclusive
    detail: str = ""
    weak: bool = False          # a confirmation that says little (syntax only); it is reported but never counted as evidence

    def to_dict(self) -> dict:
        return {"verifier": self.verifier, "claim": self.claim[:MAX_CLAIM_CHARS], "status": self.status,
                "detail": self.detail[:200], "weak": self.weak}


@dataclass
class Context:
    json_schema: dict | None = None
    extra: dict = field(default_factory=dict)


class Verifier:
    name = "verifier"

    def check(self, text: str, ctx: Context) -> list[Check]:
        raise NotImplementedError


# -- arithmetic ---------------------------------------------------------------------
_EXPR_CHARS = frozenset("0123456789 .,+-*/^()×÷%")
_NUMBER = re.compile(r"\s*(-?[$€£]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)")
_BINARY = re.compile(r"\d\s*[-+*/^×÷]\s*[\d(]")
_LIST_MARKER = re.compile(r"^\d{1,3}[.)] +")


class Arithmetic(Verifier):
    """`17 * 23 = 391` anywhere in the text. Anything ambiguous (a dash, units, a chain) is skipped, never guessed."""
    name = "arithmetic"

    def check(self, text: str, ctx: Context) -> list[Check]:
        out: list[Check] = []
        for line in text.splitlines():
            line = line[:400]
            pos = line.find("=")
            while pos != -1 and len(out) < MAX_CHECKS:
                nxt = line.find("=", pos + 1)
                if (pos > 0 and line[pos - 1] in "=!<>") or line[pos + 1:pos + 2] == "=":
                    pos = nxt
                    continue
                start = pos
                while start > 0 and line[start - 1] in _EXPR_CHARS and pos - start < 100:
                    start -= 1
                left = _LIST_MARKER.sub("", line[start:pos].strip())
                m = _NUMBER.match(line, pos + 1)
                tail = line[m.end():].lstrip()[:1] if m else ""
                if left and m and _BINARY.search(left) and left[0] not in "-+*/^×÷%" and tail not in tuple("+-*/^×÷%(") \
                        and left.count("(") == left.count(")"):
                    res = check_claim(left, m.group(1))
                    if res["match"] is not None:
                        out.append(Check(self.name, f"{left} = {m.group(1)}", CONFIRMED if res["match"] else REFUTED,
                                         "" if res["match"] else f"computes to {res['computed']}"))
                pos = nxt
        return out


# -- dates --------------------------------------------------------------------------
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_ISO = r"(\d{4}-\d{2}-\d{2})"
_WEEKDAY_CLAIM = re.compile(_ISO + r"\W{1,3}(?:is|was|falls on|=)\W{0,6}(?:a |an |on )?(" + "|".join(_WEEKDAYS) + ")", re.I)
_DAYS_BEFORE = re.compile(r"(\d{1,6}) days? (?:between|from) " + _ISO + r" (?:and|to) " + _ISO, re.I)
_DAYS_AFTER = re.compile(r"between " + _ISO + r" and " + _ISO + r"\W{1,4}(?:(?:there|that) )?(?:is|are|=)\W{0,3}(\d{1,6}) days?", re.I)


def _date(text: str) -> dt.date | None:
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        return None


class Dates(Verifier):
    name = "date"

    def check(self, text: str, ctx: Context) -> list[Check]:
        out: list[Check] = []
        for m in _WEEKDAY_CLAIM.finditer(text):
            d = _date(m.group(1))
            if d and len(out) < MAX_CHECKS:
                actual = _WEEKDAYS[d.weekday()]
                ok = actual == m.group(2).lower()
                out.append(Check(self.name, m.group(0), CONFIRMED if ok else REFUTED, "" if ok else f"it is a {actual.capitalize()}"))
        for pattern, order in ((_DAYS_BEFORE, (1, 2, 3)), (_DAYS_AFTER, (3, 1, 2))):
            for m in pattern.finditer(text):
                n, a, b = (m.group(i) for i in order)
                da, db = _date(a), _date(b)
                if da and db and len(out) < MAX_CHECKS:
                    actual = abs((db - da).days)
                    ok = actual == int(n)
                    out.append(Check(self.name, m.group(0), CONFIRMED if ok else REFUTED, "" if ok else f"it is {actual} days"))
        return out


# -- JSON and schemas ---------------------------------------------------------------
def _fenced(text: str, tags: tuple[str, ...]) -> list[str]:
    """Bodies of ```tag fences, by plain string search (a regex over unclosed fences would be quadratic)."""
    out, pos = [], 0
    while len(out) < 5:
        i = text.find("```", pos)
        if i == -1:
            break
        eol = text.find("\n", i)
        if eol == -1:
            break
        tag = text[i + 3:eol].strip().lower()
        end = text.find("```", eol)
        if end == -1:
            break
        if tag in tags:
            out.append(text[eol + 1:end])
        pos = end + 3
    return out


_TYPES = {"string": str, "boolean": bool, "null": type(None), "array": list, "object": dict}
_KEYWORDS = frozenset({"type", "required", "properties", "additionalProperties", "items", "enum", "const", "minimum", "maximum",
                       "minLength", "maxLength", "minItems", "maxItems", "title", "description", "$schema", "default", "examples"})


def _is_type(value, name: str) -> bool:
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _TYPES[name]) and not (name != "boolean" and isinstance(value, bool))


def validate(value, schema: dict, path: str = "$", depth: int = 0, errors: list | None = None,
             unsupported: set | None = None) -> tuple[list[str], set[str]]:
    """Errors against a subset of JSON Schema (keywords in `_KEYWORDS`). Keywords outside it are reported as unsupported,
    never silently treated as satisfied."""
    errors = [] if errors is None else errors
    unsupported = set() if unsupported is None else unsupported
    if depth > MAX_SCHEMA_DEPTH or not isinstance(schema, dict):
        unsupported.add("depth" if depth > MAX_SCHEMA_DEPTH else "non-object schema")
        return errors, unsupported
    unsupported |= {k for k in schema if k not in _KEYWORDS}
    if len(errors) >= MAX_ERRORS:
        return errors, unsupported

    def bad(msg: str) -> None:
        if len(errors) < MAX_ERRORS:
            errors.append(f"{path}: {msg}")
    t = schema.get("type")
    names = [t] if isinstance(t, str) else t if isinstance(t, list) else []
    if names and all(n in {*_TYPES, "integer", "number"} for n in names):
        if not any(_is_type(value, n) for n in names):
            bad(f"expected {'/'.join(names)}")
            return errors, unsupported
    elif t is not None:
        unsupported.add("type")
    if "enum" in schema and isinstance(schema["enum"], list) and value not in schema["enum"]:
        bad("not one of the allowed values")
    if "const" in schema and value != schema["const"]:
        bad("not the required value")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(schema.get("minimum"), (int, float)) and value < schema["minimum"]:
            bad(f"below {schema['minimum']}")
        if isinstance(schema.get("maximum"), (int, float)) and value > schema["maximum"]:
            bad(f"above {schema['maximum']}")
    if isinstance(value, str):
        if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
            bad("too short")
        if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
            bad("too long")
    if isinstance(value, list):
        if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
            bad("too few items")
        if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
            bad("too many items")
        if isinstance(schema.get("items"), dict):
            for i, item in enumerate(value[:50]):
                validate(item, schema["items"], f"{path}[{i}]", depth + 1, errors, unsupported)
    if isinstance(value, dict):
        for key in schema.get("required") or []:
            if isinstance(key, str) and key not in value:
                bad(f"missing '{key[:40]}'")
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        for key, sub in props.items():
            if key in value:
                validate(value[key], sub, f"{path}.{key[:40]}", depth + 1, errors, unsupported)
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    bad(f"unexpected '{str(key)[:40]}'")
    return errors, unsupported


def schema_problem(schema) -> str | None:
    """Why a request's json_schema is not acceptable, or None."""
    if not isinstance(schema, dict):
        return "must be a JSON object"
    try:
        if len(json.dumps(schema)) > 20_000:
            return "is larger than 20000 characters"
    except (TypeError, ValueError):
        return "must be plain JSON"
    stack = [(schema, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > 2 * MAX_SCHEMA_DEPTH:
            return "is nested too deeply"
        children = [v for v in node.values() if isinstance(v, dict)] + [x for v in node.values() if isinstance(v, list) for x in v if isinstance(x, dict)]
        stack += [(c, depth + 1) for c in children]
    return None


class Json(Verifier):
    name = "json"

    def check(self, text: str, ctx: Context) -> list[Check]:
        docs = [(body, True) for body in _fenced(text, ("json",))]
        whole = text.strip()
        if not docs and whole[:1] in ("{", "[") and whole[-1:] in ("}", "]"):
            docs = [(whole, bool(ctx.json_schema))]        # bare JSON counts as a claim only when JSON was asked for
        out: list[Check] = []
        for body, claimed in docs[:3]:
            try:
                value = json.loads(body)
            except (ValueError, RecursionError) as e:
                if claimed:
                    out.append(Check(self.name, "valid JSON", REFUTED, f"does not parse ({type(e).__name__})"))
                continue
            out.append(Check(self.name, "valid JSON", CONFIRMED, "parses", weak=ctx.json_schema is not None))
            if ctx.json_schema is not None:
                errors, unsupported = validate(value, ctx.json_schema)
                if errors:
                    out.append(Check(self.name, "matches the schema", REFUTED, "; ".join(errors)))
                elif unsupported:
                    out.append(Check(self.name, "matches the schema", INCONCLUSIVE, "keywords not supported: " + ", ".join(sorted(unsupported)[:5])))
                else:
                    out.append(Check(self.name, "matches the schema", CONFIRMED))
        return out


class PythonSyntax(Verifier):
    name = "python_syntax"

    def check(self, text: str, ctx: Context) -> list[Check]:
        out = []
        for body in _fenced(text, ("python", "py", "python3"))[:3]:
            try:
                ast.parse(body)
            except SyntaxError as e:
                out.append(Check(self.name, "code block parses", REFUTED, f"syntax error on line {e.lineno}"))
            except (ValueError, RecursionError, MemoryError):
                out.append(Check(self.name, "code block parses", INCONCLUSIVE, "could not be examined"))
            else:
                out.append(Check(self.name, "code block parses", CONFIRMED, "syntax only; not run", weak=True))
        return out


VERIFIERS: list[Verifier] = [Arithmetic(), Dates(), Json(), PythonSyntax()]


def run_checks(text: str | None, ctx: Context | None = None, verifiers: list[Verifier] | None = None) -> list[Check]:
    """All checks that apply to `text`. Never raises: a verifier that fails reports `inconclusive`."""
    if not text:
        return []
    ctx, text, out = ctx or Context(), text[:MAX_TEXT], []
    for v in verifiers if verifiers is not None else VERIFIERS:
        try:
            out += v.check(text, ctx)
        except (ToolError, ValueError, TypeError, RecursionError, MemoryError, OverflowError, ZeroDivisionError, KeyError, IndexError):
            out.append(Check(getattr(v, "name", "verifier"), "(verifier failed)", INCONCLUSIVE, "the check itself failed"))
        if len(out) >= MAX_CHECKS:
            break
    return out[:MAX_CHECKS]
