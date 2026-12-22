#!/usr/bin/env python3
"""Phase 970 tests: doccoverage.  Subset figures by hand; the
full report is cross-checked against the registry itself."""
from mr import run_source, EvalError, BUILTIN_HELP


def run(src):
    env = run_source(src).env
    return float(env["pct"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def cells(info, name):
    return [row[0] for row in info[name].data]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# zeros and ones both carry signature, description and example.
pct, info = run("[pct, info] = doccoverage({'zeros', 'ones'});")
assert pct == 100
assert field(info, "total") == 2
assert field(info, "nWithExample") == 2
assert field(info, "pctSignature") == 100
assert field(info, "pctThreePart") == 100
assert field(info, "nMissingExample") == 0
assert cells(info, "missingExample") == []
assert field(info, "avgDescChars") > 10
# Duplicates in the subset collapse.
pct, info = run("[pct, info] = doccoverage({'zeros', 'zeros'});")
assert field(info, "total") == 1
# Full registry: totals and percentages are internally exact and
# the example count matches an independent scan of BUILTIN_HELP.
pct, info = run("[pct, info] = doccoverage();")
total = len(BUILTIN_HELP)
assert field(info, "total") == total
independent = sum(
    1 for text in BUILTIN_HELP.values()
    if any(ln.strip().startswith("مثال:")
           for ln in str(text).split("\n")))
assert field(info, "nWithExample") == independent
assert abs(pct - 100.0 * independent / total) < 1e-9
assert field(info, "nMissingExample") == total - independent
assert len(cells(info, "categoryNames")) >= 10
cat_pct = [float(v) for v in info["categoryPctExample"][0]]
assert len(cat_pct) == len(cells(info, "categoryNames"))
assert all(0 <= v <= 100 for v in cat_pct)
expect_error("[pct, info] = doccoverage('nosuchfn123');")
expect_error("[pct, info] = doccoverage({});")
print("phase 970 doccoverage: all tests passed")
