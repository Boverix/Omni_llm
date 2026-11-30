"""Generator of hard evaluation questions with machine-computed answers (no hand-written answers to get wrong).

The hand-written set in eval/questions.jsonl is easy for strong models, so every configuration scores ~100% and nothing
can be compared. These tasks are chosen because single LLMs genuinely slip on them (long arithmetic, counting letters,
calendar maths, modular arithmetic) while the correct answer is exact and checkable. Seeded, so runs are reproducible.
"""
from __future__ import annotations

import itertools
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


# ---- non-arithmetic tasks: the verification agent's calculator gives it no edge here -------------------------------

def _run_snippet(src: str) -> str:
    """Run one of OUR OWN fixed code templates (never model output) with a minimal builtin set and return what it prints."""
    out: list[str] = []
    safe = {"print": lambda *a: out.append(" ".join(map(str, a))), "range": range, "len": len, "sum": sum, "max": max, "min": min,
            "sorted": sorted, "str": str, "int": int, "list": list, "dict": dict, "enumerate": enumerate}
    exec(compile(src, "<snippet>", "exec"), {"__builtins__": safe})
    return "\n".join(out)


def _trace(r):
    kind = r.randrange(6)
    if kind == 0:
        nums, k, m = [r.randint(2, 40) for _ in range(7)], r.randint(2, 5), r.choice([2, 3, 4])
        src = f"nums = {nums}\nout = [n * {k} for n in nums if n % {m} != 0]\nprint(sum(out))"
    elif kind == 1:
        src = (f"n = {r.randint(7, 60)}\nsteps = 0\nwhile n != 1:\n    n = n // 2 if n % 2 == 0 else 3 * n + 1\n"
               "    steps += 1\nprint(steps)")
    elif kind == 2:
        s = _gibberish(r, 5)
        src = f's = "{s}"\nt = s[{r.randint(0, 2)}::{r.randint(2, 3)}] + s[::{r.choice([4, 5])}]\nprint(t.upper())'
    elif kind == 3:
        words = " ".join(r.choice(["red", "blue", "green", "pink", "gold"]) for _ in range(r.randint(9, 13)))
        src = (f'words = "{words}"\ncounts = {{}}\nfor w in words.split():\n    counts[w] = counts.get(w, 0) + 1\n'
               "print(max(counts.values()))")
    elif kind == 4:
        src = f"def f(n):\n    if n <= 1:\n        return n\n    return f(n - 1) + f(n - 2) + {r.randint(1, 3)}\nprint(f({r.randint(7, 12)}))"
    else:
        a, b, m = r.randint(5, 9), r.randint(8, 14), r.choice([2, 3, 4, 5])
        src = (f"count = 0\nfor i in range({a}):\n    for j in range(i, {b}):\n        if (i + j) % {m} == 0:\n"
               "            count += 1\nprint(count)")
    answer = _run_snippet(src)
    text = f"What does this Python program print? Answer with the exact output only.\n```python\n{src}\n```"
    is_int = answer.lstrip("-").isdigit()
    return text, (int(answer) if is_int else answer), ("int" if is_int else "word")


NAMES = ["Ada", "Ben", "Cleo", "Dev", "Eli"]
ORDINALS = ["first", "second", "third", "fourth", "fifth"]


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


def _race(r):
    n = r.choice([4, 5])
    order = r.sample(NAMES[:n] if n < 5 else NAMES, n)
    chosen: list[str] = []
    for text, _ in _statements(order, r):
        chosen.append(text)
        if len(_solutions(sorted(order), chosen)) == 1:       # the clues now pin down exactly one finishing order
            break
    k = r.randrange(n)
    clues = " ".join(chosen)
    return (f"{n} runners ({', '.join(sorted(order))}) ran a race with no ties. {clues} Who finished {ORDINALS[k]}? Answer with the name only.",
            order[k], "word")


def _words(r):
    words = []
    while len(words) < 7:
        w = _gibberish(r, r.randint(2, 4))
        if w not in words:
            words.append(w)
    if r.random() < 0.5:
        k = r.randrange(1, 6)
        return (f"Sort these words alphabetically: {', '.join(words)}. What is word number {k + 1} in the sorted list "
                "(counting from 1)? Answer with the word only."), sorted(words)[k], "word"
    letter = r.choice("aeiou")
    return (f"How many of these words contain the letter '{letter}' at least twice: {', '.join(words)}? Answer with a number only.",
            sum(w.count(letter) >= 2 for w in words), "int")


GENERATORS = [_mul, _chain, _mod, _bigmod, _weekday, _datediff, _letters, _reverse, _gcd, _factor, _binary, _hex, _median,
              _trace, _race, _words]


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
