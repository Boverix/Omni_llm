"""Keep the code importable on the oldest supported Python (3.10) even when developed on a newer one.

Python 3.12 relaxed f-string rules (PEP 701): backslashes, comments, newlines and reused quote characters inside
`{...}`. Code using them compiles on 3.12+ and is a SyntaxError on 3.10/3.11, which is easy to miss when developing
on a new interpreter. This test tokenizes every source file (3.12+ only) and rejects those forms.
"""
import io
import sys
import tokenize
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MINIMUM = (3, 10)


def fstring_problems(source: str) -> list[tuple[int, str]]:
    """Return (line, problem) for f-string replacement fields that older Pythons cannot parse."""
    problems: list[tuple[int, str]] = []
    stack: list[dict] = []          # one entry per open f-string: its quote char, triple-ness and brace depth
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = tokenize.tok_name[tok.type]
        top = stack[-1] if stack else None
        in_field = top is not None and top["depth"] > 0
        if in_field and not top["triple"]:
            if kind in ("COMMENT",):
                problems.append((tok.start[0], "comment inside an f-string expression"))
            elif kind in ("NL", "NEWLINE"):
                problems.append((tok.start[0], "line break inside a single-quoted f-string expression"))
            elif kind == "STRING":
                if "\\" in tok.string:
                    problems.append((tok.start[0], "backslash inside an f-string expression"))
                if tok.string[-1] == top["quote"]:
                    problems.append((tok.start[0], "f-string expression reuses the enclosing quote character"))
            elif kind == "FSTRING_START" and tok.string[-1] == top["quote"]:
                problems.append((tok.start[0], "nested f-string reuses the enclosing quote character"))
        elif in_field and kind == "STRING" and "\\" in tok.string:
            problems.append((tok.start[0], "backslash inside an f-string expression"))
        if kind == "FSTRING_START":
            quote = tok.string[-1]
            stack.append({"quote": quote, "triple": tok.string.endswith(quote * 3), "depth": 0})
        elif kind == "FSTRING_END":
            stack.pop()
        elif kind == "OP" and top is not None:
            if tok.string == "{":
                top["depth"] += 1
            elif tok.string == "}":
                top["depth"] = max(0, top["depth"] - 1)
    return problems


@unittest.skipIf(sys.version_info < (3, 12), "only a 3.12+ tokenizer can see inside f-strings")
class FStringCompatibility(unittest.TestCase):
    def test_checker_catches_the_known_bad_forms(self):
        bad = {
            "backslash": 'x = f"{re.sub(r\'\\s+\', \' \', t)}"\n',
            "same quote": 'x = f"{d["key"]}"\n',
            "nested same quote": 'x = f"{f"{a}"}"\n',
            "comment": 'x = f"""{a  # note\n}"""\nx = f"{\n a}"\n',
        }
        for name, src in bad.items():
            self.assertTrue(fstring_problems(src), name)

    def test_checker_accepts_valid_old_style_code(self):
        good = ['x = f"{a} and {b!r:>10}"\n', "x = f\"{d['key']}\"\n", 'x = f"""{d["key"]}"""\n',
                'x = f"{{literal}} {a}"\n', 'x = f"{a:{width}}"\n', 'y = r"\\s+"\nx = f"{y}"\n',
                'x = f"{ {1: 2}[1] }"\n', 'x = "a\\nb" + f"{c}"\n']
        for src in good:
            self.assertEqual(fstring_problems(src), [], src)

    def test_source_tree_is_python_310_compatible(self):
        files = sorted([*ROOT.glob("mie/**/*.py"), *ROOT.glob("tests/**/*.py")])
        self.assertGreater(len(files), 30)
        found = [f"{f.relative_to(ROOT)}:{line}: {why}" for f in files for line, why in fstring_problems(f.read_text())]
        self.assertEqual(found, [], "\n" + "\n".join(found))


class VersionGuard(unittest.TestCase):
    def test_package_refuses_to_run_on_too_old_python(self):
        import subprocess
        code = "import sys; sys.version_info = (3, 8, 0); import mie"
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("Python 3.10 or newer", out.stderr)


if __name__ == "__main__":
    unittest.main()
