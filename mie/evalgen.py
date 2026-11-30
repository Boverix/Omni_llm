"""Generator of hard evaluation questions with machine-computed answers (no hand-written answers to get wrong).

The hand-written set in eval/questions.jsonl is easy for strong models, so every configuration scores ~100% and nothing
can be compared. These tasks are chosen because single LLMs genuinely slip on them (long arithmetic, counting letters,
calendar maths, modular arithmetic) while the correct answer is exact and checkable. Seeded, so runs are reproducible.
"""
from __future__ import annotations

import math
import random
import re
from datetime import date, timedelta

SYLLABLES = ["ta", "ne", "ro", "se", "li", "ke", "mu", "de", "ve", "re", "no", "el", "an", "to", "ba", "ce"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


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


def _mul(r):
    a, b = r.randint(10_000, 99_999), r.randint(1_000, 9_999)
    return f"What is {a} × {b}?", a * b, "int"


def _chain(r):
    a, b, c, d = (r.randint(100, 999) for _ in range(4))
    if a * b < c * d:
        a, b, c, d = c, d, a, b
    e = r.randint(1_000, 9_999)
    return f"Compute ({a} × {b}) − ({c} × {d}) + {e}.", a * b - c * d + e, "int"


def _mod(r):
    m = r.choice([p for p in range(50, 200) if _is_prime(p)])
    a, b = r.randint(2, 20), r.randint(100, 400)
    return f"What is {a}^{b} mod {m}? (the remainder when {a} to the power {b} is divided by {m})", pow(a, b, m), "int"


def _bigmod(r):
    n, m = r.randint(100_000_000, 999_999_999), r.randint(31, 97)
    return f"What is the remainder when {n} is divided by {m}?", n % m, "int"


def _weekday(r):
    d = date(1950, 1, 1) + timedelta(days=r.randint(0, 29_000))
    return f"What day of the week was {d.day} {d.strftime('%B')} {d.year}? Answer with the weekday name.", WEEKDAYS[d.weekday()], "word"


def _datediff(r):
    d1 = date(2000, 1, 1) + timedelta(days=r.randint(0, 6_000))
    d2 = d1 + timedelta(days=r.randint(200, 3_000))
    return f"How many days are there from {d1.isoformat()} to {d2.isoformat()} (the later date minus the earlier)?", (d2 - d1).days, "int"


def _letters(r):
    s = _gibberish(r, 14)
    letter = r.choice(sorted(set(s)))
    return f"How many times does the letter '{letter}' appear in the string \"{s}\"? Answer with a number only.", s.count(letter), "int"


def _reverse(r):
    s = _gibberish(r, 5)
    return f"Write the string \"{s}\" backwards (reverse the order of its characters). Answer with the reversed string only.", s[::-1], "word"


def _gcd(r):
    g, x, y = r.randint(100, 999), r.randint(100, 999), r.randint(100, 999)
    return f"What is the greatest common divisor of {g * x} and {g * y}?", math.gcd(g * x, g * y), "int"


def _factor(r):
    primes = [p for p in range(100, 1000) if _is_prime(p)]
    n = r.choice(primes) * r.choice(primes) * r.choice(primes)
    return f"What is the largest prime factor of {n}?", _largest_prime_factor(n), "int"


def _binary(r):
    n = r.randint(2_000, 60_000)
    return f"Convert the decimal number {n} to binary. Answer with the binary digits only.", format(n, "b"), "word"


def _hex(r):
    n = r.randint(0x1000, 0xFFFF)
    return f"What is the hexadecimal number 0x{n:X} in decimal?", n, "int"


def _median(r):
    nums = r.sample(range(10, 100), 9)
    return f"What is the median of these numbers: {', '.join(map(str, nums))}?", sorted(nums)[4], "int"


GENERATORS = [_mul, _chain, _mod, _bigmod, _weekday, _datediff, _letters, _reverse, _gcd, _factor, _binary, _hex, _median]


def generate(n: int, seed: int = 1) -> list[dict]:
    """n questions cycling through every task type, deterministic for a given seed."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        gen = GENERATORS[i % len(GENERATORS)]
        text, answer, kind = gen(rng)
        out.append({"id": f"h{seed}-{i + 1:03d}", "category": "hard-" + gen.__name__.lstrip("_"), "question": text,
                    "expect": _int_re(answer) if kind == "int" else _word_re(str(answer)), "gold": str(answer)})
    return out
