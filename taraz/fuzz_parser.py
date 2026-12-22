#!/usr/bin/env python3
"""Seeded parser fuzzer for Taraz (phase 135).

Feeds three families of generated input to ``run_source``:

1. token soup -- random tokens from a safe alphabet (no builtin
   names with side effects, small numbers, so a soup program that
   happens to parse cannot write files or allocate hugely);
2. mutations -- valid seed snippets with random character
   insertions, deletions, replacements and truncations;
3. raw characters -- random printable/unicode soup for the lexer.

The contract under test: every input either runs, or fails with a
language error (LexError / ParseError / EvalError). Any other
exception type is a bug and is reported with the exact input that
caused it. Generation is fully seeded, so a failure reproduces
byte-for-byte from the seed and case index.

    python3 fuzz_parser.py            # 3000 cases, seed 135
    python3 fuzz_parser.py 5000 42    # cases, seed
"""
import random
import sys

from mr import run_source, LexError, ParseError, EvalError

LANGUAGE_ERRORS = (LexError, ParseError, EvalError)

_TOKENS = [
    "x", "y", "A", "B", "=", "1", "2", "3", "0.5", "+", "-", "*",
    "/", "(", ")", "[", "]", "{", "}", ";", ",", ":", "\n", "for",
    "parfor", "end", "if", "elseif", "else", "while", "function",
    "return", "switch", "case", "otherwise", "try", "catch",
    "classdef", "properties", "methods", "arguments", "global",
    "persistent", "import", "'a'", '"s"', ".*", "./", ".^", "<",
    ">", "<=", ">=", "==", "~=", "&", "|", "&&", "||", "~", ".",
    "'", "@", "%note\n", "...\n", "^", "\\", "true", "false",
    "end", ":", "varargin", "varargout",
]

_SEEDS = [
    "A = [1 2; 3 4]; x = A(2, :) * [1; 1];",
    "function y = f(x)\n if x > 1\n  y = f(x - 1) + x;\n else\n"
    "  y = 1;\n end\nend\nz = f(4);",
    "s = 0; for i = 1:10\n s = s + i;\nend",
    "C = {1, 'a'; [1 2], @sqrt}; v = C{2, 1}(2);",
    "st.x = 3; st.y = [1 2 3]; w = st.y(end);",
    "f = @(x, y) x.^2 + y; r = f([1 2], 3);",
    "switch 2\n case 1\n  a = 1;\n case {2, 3}\n  a = 2;\n"
    " otherwise\n  a = 0;\nend",
    "try\n error('boom');\ncatch ME\n m = ME.message;\nend",
    "x = [1 -2 3]; y = x(x > 0); z = sum(y);",
    "while x < 100\n x = x * 2;\nend",
]

_CHARS = "abcxyzABC0123456789 +-*/^=<>()[]{};,:.'\"@%&|~\\\n\t"
_CHARS += "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"


def generate_cases(count, seed):
    """Yield (family, source) deterministically from the seed."""
    rng = random.Random(seed)
    for i in range(count):
        family = i % 3
        if family == 0:
            n = rng.randint(1, 24)
            yield "soup", " ".join(rng.choice(_TOKENS)
                                   for _ in range(n))
        elif family == 1:
            src = list(rng.choice(_SEEDS))
            for _ in range(rng.randint(1, 4)):
                if not src:
                    break
                pos = rng.randrange(len(src) + 1)
                op = rng.randrange(3)
                if op == 0:  # insert
                    src.insert(pos, rng.choice(_CHARS))
                elif op == 1 and pos < len(src):  # delete
                    del src[pos]
                elif pos < len(src):  # replace
                    src[pos] = rng.choice(_CHARS)
            if rng.random() < 0.25 and src:  # truncate
                src = src[:rng.randrange(len(src))]
            yield "mutant", "".join(src)
        else:
            n = rng.randint(1, 40)
            yield "chars", "".join(rng.choice(_CHARS)
                                   for _ in range(n))


def run_fuzz(count=3000, seed=135):
    """Run the fuzzer; return a report dict.

    ``unexpected`` holds (family, index, source, error) for every
    input that raised something other than a language error; an
    empty list is the pass condition."""
    counts = {"ok": 0, "LexError": 0, "ParseError": 0, "EvalError": 0}
    unexpected = []
    for i, (family, src) in enumerate(generate_cases(count, seed)):
        try:
            run_source(src)
            counts["ok"] += 1
        except LANGUAGE_ERRORS as e:
            counts[type(e).__name__] += 1
        except BaseException as e:  # the bug class under test
            unexpected.append((family, i, src,
                               f"{type(e).__name__}: {e}"))
    return {"count": count, "seed": seed, "counts": counts,
            "unexpected": unexpected}


def main(argv):
    count = int(argv[1]) if len(argv) > 1 else 3000
    seed = int(argv[2]) if len(argv) > 2 else 135
    report = run_fuzz(count, seed)
    c = report["counts"]
    print(f"fuzz seed={seed} cases={count} ok={c['ok']} "
          f"lex={c['LexError']} parse={c['ParseError']} "
          f"eval={c['EvalError']} "
          f"unexpected={len(report['unexpected'])}")
    for family, i, src, err in report["unexpected"][:10]:
        print(f"UNEXPECTED {family}#{i}: {err}\n  {src!r}")
    return 1 if report["unexpected"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
