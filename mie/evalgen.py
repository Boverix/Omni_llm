"""Generator of hard evaluation questions with machine-computed answers (no hand-written answers to get wrong).

The hand-written set in eval/questions.jsonl is easy for strong models, so every configuration scores ~100% and nothing
can be compared. These tasks are chosen because single LLMs genuinely slip on them (long arithmetic, counting letters,
calendar maths, modular arithmetic) while the correct answer is exact and checkable. Seeded, so runs are reproducible.
"""
from __future__ import annotations

import functools
import itertools
import math
import random
import re
from datetime import date, timedelta

SYLLABLES = ["ta", "ne", "ro", "se", "li", "ke", "mu", "de", "ve", "re", "no", "el", "an", "to", "ba", "ce"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _by(lv: int, *values):
    """The value for difficulty level `lv` (1 = the original settings, which must never change: past results depend on them)."""
    return values[min(max(lv, 1), len(values)) - 1]


@functools.lru_cache(maxsize=None)
def _primes(lo: int, hi: int) -> list[int]:
    return [p for p in range(lo, hi) if _is_prime(p)]


def _int_re(n: int) -> str:
    """Whole-answer regex for an integer, accepting plain or thousands-separated digits."""
    forms = sorted({str(abs(n)), f"{abs(n):,}"})
    return r"^\W*" + ("-" if n < 0 else "") + "(?:" + "|".join(re.escape(f) for f in forms) + r")\W*$"


def _word_re(w: str) -> str:
    return r"^\W*" + re.escape(w) + r"\W*$"


def _gibberish(rng: random.Random, syllables: int) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(syllables))


def _largest_prime_factor(n: int) -> int:
    p, best = 2, 1
    while p * p <= n:
        while n % p == 0:
            best, n = p, n // p
        p += 1
    return max(best, n) if n > 1 else best


def _is_prime(n: int) -> bool:
    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))


def _mul(r, lv=1):
    a = r.randint(*_by(lv, (10_000, 99_999), (100_000, 999_999), (1_000_000, 9_999_999)))
    b = r.randint(*_by(lv, (1_000, 9_999), (10_000, 99_999), (100_000, 999_999)))
    return f"What is {a} × {b}?", a * b, "int"


def _chain(r, lv=1):
    lo, hi = _by(lv, (100, 999), (1_000, 9_999), (10_000, 99_999))
    a, b, c, d = (r.randint(lo, hi) for _ in range(4))
    if a * b < c * d:
        a, b, c, d = c, d, a, b
    e = r.randint(*_by(lv, (1_000, 9_999), (10_000, 99_999), (100_000, 999_999)))
    return f"Compute ({a} × {b}) − ({c} × {d}) + {e}.", a * b - c * d + e, "int"


def _mod(r, lv=1):
    m = r.choice(_primes(*_by(lv, (50, 200), (200, 1_000), (1_000, 5_000))))
    a, b = r.randint(*_by(lv, (2, 20), (2, 99), (2, 999))), r.randint(*_by(lv, (100, 400), (300, 900), (600, 1_000)))
    return f"What is {a}^{b} mod {m}? (the remainder when {a} to the power {b} is divided by {m})", pow(a, b, m), "int"


def _bigmod(r, lv=1):
    n = r.randint(*_by(lv, (100_000_000, 999_999_999), (10**10, 10**11 - 1), (10**12, 10**13 - 1)))
    m = r.randint(*_by(lv, (31, 97), (101, 997), (1_009, 9_973)))
    return f"What is the remainder when {n} is divided by {m}?", n % m, "int"


def _weekday(r, lv=1):
    start, span = _by(lv, (date(1950, 1, 1), 29_000), (date(1700, 1, 1), 110_000), (date(1600, 1, 1), 290_000))
    d = start + timedelta(days=r.randint(0, span))
    return f"What day of the week was {d.day} {d.strftime('%B')} {d.year}? Answer with the weekday name.", WEEKDAYS[d.weekday()], "word"


def _datediff(r, lv=1):
    start, span, gap = _by(lv, (date(2000, 1, 1), 6_000, (200, 3_000)), (date(1900, 1, 1), 40_000, (3_000, 40_000)),
                           (date(1700, 1, 1), 100_000, (20_000, 150_000)))
    d1 = start + timedelta(days=r.randint(0, span))
    d2 = d1 + timedelta(days=r.randint(*gap))
    return f"How many days are there from {d1.isoformat()} to {d2.isoformat()} (the later date minus the earlier)?", (d2 - d1).days, "int"


def _letters(r, lv=1):
    s = _gibberish(r, _by(lv, 14, 30, 60))
    letter = r.choice(sorted(set(s)))
    return f"How many times does the letter '{letter}' appear in the string \"{s}\"? Answer with a number only.", s.count(letter), "int"


def _reverse(r, lv=1):
    s = _gibberish(r, _by(lv, 5, 10, 16))
    return f"Write the string \"{s}\" backwards (reverse the order of its characters). Answer with the reversed string only.", s[::-1], "word"


def _gcd(r, lv=1):
    lo, hi = _by(lv, (100, 999), (1_000, 9_999), (10_000, 99_999))
    g, x, y = r.randint(lo, hi), r.randint(lo, hi), r.randint(lo, hi)
    return f"What is the greatest common divisor of {g * x} and {g * y}?", math.gcd(g * x, g * y), "int"


def _factor(r, lv=1):
    primes = _primes(*_by(lv, (100, 1_000), (1_000, 5_000), (5_000, 20_000)))
    n = r.choice(primes) * r.choice(primes) * r.choice(primes)
    return f"What is the largest prime factor of {n}?", _largest_prime_factor(n), "int"


def _binary(r, lv=1):
    n = r.randint(*_by(lv, (2_000, 60_000), (100_000, 1_000_000), (10_000_000, 200_000_000)))
    return f"Convert the decimal number {n} to binary. Answer with the binary digits only.", format(n, "b"), "word"


def _hex(r, lv=1):
    n = r.randint(*_by(lv, (0x1000, 0xFFFF), (0x10000, 0xFFFFF), (0x1000000, 0xFFFFFFF)))
    return f"What is the hexadecimal number 0x{n:X} in decimal?", n, "int"


def _median(r, lv=1):
    pool, size = _by(lv, (range(10, 100), 9), (range(100, 1_000), 15), (range(100, 10_000), 25))
    nums = r.sample(pool, size)
    return f"What is the median of these numbers: {', '.join(map(str, nums))}?", sorted(nums)[size // 2], "int"


# ---- non-arithmetic tasks: the verification agent's calculator gives it no edge here -------------------------------

def _run_snippet(src: str) -> str:
    """Run one of OUR OWN fixed code templates (never model output) with a minimal builtin set and return what it prints."""
    out: list[str] = []
    safe = {"print": lambda *a: out.append(" ".join(map(str, a))), "range": range, "len": len, "sum": sum, "max": max, "min": min,
            "sorted": sorted, "str": str, "int": int, "list": list, "dict": dict, "enumerate": enumerate}
    exec(compile(src, "<snippet>", "exec"), {"__builtins__": safe})
    return "\n".join(out)


def _trace(r, lv=1):
    kind = r.randrange(6)
    if kind == 0:
        nums, k, m = [r.randint(2, 40) for _ in range(_by(lv, 7, 11, 16))], r.randint(2, 5), r.choice([2, 3, 4])
        src = f"nums = {nums}\nout = [n * {k} for n in nums if n % {m} != 0]\nprint(sum(out))"
    elif kind == 1:
        src = (f"n = {r.randint(*_by(lv, (7, 60), (60, 300), (300, 2000)))}\nsteps = 0\nwhile n != 1:\n    n = n // 2 if n % 2 == 0 else 3 * n + 1\n"
               "    steps += 1\nprint(steps)")
    elif kind == 2:
        s = _gibberish(r, _by(lv, 5, 8, 12))
        src = f's = "{s}"\nt = s[{r.randint(0, 2)}::{r.randint(2, 3)}] + s[::{r.choice([4, 5])}]\nprint(t.upper())'
    elif kind == 3:
        words = " ".join(r.choice(["red", "blue", "green", "pink", "gold"]) for _ in range(r.randint(*_by(lv, (9, 13), (15, 22), (25, 40)))))
        src = (f'words = "{words}"\ncounts = {{}}\nfor w in words.split():\n    counts[w] = counts.get(w, 0) + 1\n'
               "print(max(counts.values()))")
    elif kind == 4:
        src = f"def f(n):\n    if n <= 1:\n        return n\n    return f(n - 1) + f(n - 2) + {r.randint(1, 3)}\nprint(f({r.randint(*_by(lv, (7, 12), (11, 16), (14, 19)))}))"
    else:
        a, b, m = (r.randint(*_by(lv, (5, 9), (10, 16), (15, 25))), r.randint(*_by(lv, (8, 14), (14, 26), (25, 45))),
                   r.choice([2, 3, 4, 5]))
        src = (f"count = 0\nfor i in range({a}):\n    for j in range(i, {b}):\n        if (i + j) % {m} == 0:\n"
               "            count += 1\nprint(count)")
    answer = _run_snippet(src)
    text = f"What does this Python program print? Answer with the exact output only.\n```python\n{src}\n```"
    is_int = answer.lstrip("-").isdigit()
    return text, (int(answer) if is_int else answer), ("int" if is_int else "word")


NAMES = ["Ada", "Ben", "Cleo", "Dev", "Eli"]
NAMES6 = NAMES + ["Fay"]          # level 3 only: adding a name to NAMES would change every level-1 question
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth"]


def _statements(order: list[str], r: random.Random) -> list[tuple[str, str]]:
    """True statements about a finishing order, as (text, kind). Pairwise ones first, exact positions only as a last resort."""
    pos = {n: i for i, n in enumerate(order)}
    pool = []
    for x, y in itertools.permutations(order, 2):
        if pos[x] < pos[y]:
            pool.append((f"{x} finished before {y}.", "before"))
        if pos[y] == pos[x] + 1:
            pool.append((f"{x} finished immediately before {y}.", "imm"))
    pool += [(f"{x} did not finish last.", "notlast") for x in order if pos[x] != len(order) - 1]
    pool += [(f"{x} did not finish first.", "notfirst") for x in order if pos[x] != 0]
    r.shuffle(pool)
    return pool + [(f"{x} finished in position {pos[x] + 1}.", "pos") for x in order]


def _solutions(names: list[str], statements: list[str]) -> list[tuple[str, ...]]:
    """Brute-force every finishing order consistent with the statements (parsed back from their text)."""
    found = []
    for order in itertools.permutations(names):
        pos = {n: i for i, n in enumerate(order)}
        ok = True
        for st in statements:
            if m := re.fullmatch(r"(\w+) finished before (\w+)\.", st):
                ok = pos[m[1]] < pos[m[2]]
            elif m := re.fullmatch(r"(\w+) finished immediately before (\w+)\.", st):
                ok = pos[m[2]] == pos[m[1]] + 1
            elif m := re.fullmatch(r"(\w+) did not finish last\.", st):
                ok = pos[m[1]] != len(names) - 1
            elif m := re.fullmatch(r"(\w+) did not finish first\.", st):
                ok = pos[m[1]] != 0
            elif m := re.fullmatch(r"(\w+) finished in position (\d)\.", st):
                ok = pos[m[1]] == int(m[2]) - 1
            if not ok:
                break
        if ok:
            found.append(order)
    return found


def _race(r, lv=1):
    n = r.choice([4, 5]) if lv == 1 else _by(lv, 4, 5, 6)
    order = r.sample(NAMES6 if n == 6 else (NAMES[:n] if n < 5 else NAMES), n)
    chosen: list[str] = []
    for text, _ in _statements(order, r):
        chosen.append(text)
        if len(_solutions(sorted(order), chosen)) == 1:       # the clues now pin down exactly one finishing order
            break
    k = r.randrange(n)
    clues = " ".join(chosen)
    return (f"{n} runners ({', '.join(sorted(order))}) ran a race with no ties. {clues} Who finished {ORDINALS[k]}? Answer with the name only.",
            order[k], "word")


def _words(r, lv=1):
    count = _by(lv, 7, 12, 18)
    words = []
    while len(words) < count:
        w = _gibberish(r, r.randint(*_by(lv, (2, 4), (3, 5), (3, 6))))
        if w not in words:
            words.append(w)
    if r.random() < 0.5:
        k = r.randrange(1, count - 1)
        return (f"Sort these words alphabetically: {', '.join(words)}. What is word number {k + 1} in the sorted list "
                "(counting from 1)? Answer with the word only."), sorted(words)[k], "word"
    letter = r.choice("aeiou")
    return (f"How many of these words contain the letter '{letter}' at least twice: {', '.join(words)}? Answer with a number only.",
            sum(w.count(letter) >= 2 for w in words), "int")


GENERATORS = [_mul, _chain, _mod, _bigmod, _weekday, _datediff, _letters, _reverse, _gcd, _factor, _binary, _hex, _median,
              _trace, _race, _words]


def generate(n: int, seed: int = 1, level: int = 1) -> list[dict]:
    """n questions cycling through every task type, deterministic for a given seed.

    `level` 1 is the original set (unchanged, so earlier results stay comparable); 2 and 3 use longer numbers, longer strings and
    more items, for when the best single model already scores ~90% at level 1 and there is nothing left for a mode to fix.
    """
    level = min(max(int(level), 1), 3)
    rng = random.Random(seed)
    out = []
    for i in range(n):
        gen = GENERATORS[i % len(GENERATORS)]
        text, answer, kind = gen(rng, level)
        out.append({"id": f"h{seed}{'' if level == 1 else f'L{level}'}-{i + 1:03d}", "category": "hard-" + gen.__name__.lstrip("_"), "question": text,
                    "expect": _int_re(answer) if kind == "int" else _word_re(str(answer)), "gold": str(answer)})
    return out
