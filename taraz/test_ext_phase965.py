#!/usr/bin/env python3
"""Phase 965 tests: fuzzyhelp.  Scoring tiers checked by hand:
exact 100, prefix 90 minus length gap."""
from mr import run_source, EvalError, BUILTIN_HELP


def run(src):
    env = run_source(src).env
    names = [row[0] for row in env["names"].data]
    return names, env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def scores(info):
    return [float(r[0]) for r in info["scores"]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Exact match wins with a perfect score.
names, info = run("[names, info] = fuzzyhelp('mean', 3);")
assert names[0] == "mean"
assert scores(info)[0] == 100
assert field(info, "bestScore") == 100
assert field(info, "nSearched") == len(BUILTIN_HELP)
# Prefix: zeros is 'zero' plus one letter, score 90 - 1 = 89,
# and it must rank first for that query.
names, info = run("[names, info] = fuzzyhelp('zero', 5);")
assert names[0] == "zeros"
assert scores(info)[0] == 89
# Scores are non-increasing down the list.
assert scores(info) == sorted(scores(info), reverse=True)
# A transposed typo still surfaces zeros near the top.
names, info = run("[names, info] = fuzzyhelp('zeors', 5);")
assert "zeros" in names
# Default k is ten.
names, info = run("[names, info] = fuzzyhelp('sort');")
assert len(names) == 10 and names[0] == "sort"
expect_error("[names, info] = fuzzyhelp('');")
expect_error("[names, info] = fuzzyhelp('zero', 0);")
expect_error("[names, info] = fuzzyhelp('zero', 51);")
print("phase 965 fuzzyhelp: all tests passed")
