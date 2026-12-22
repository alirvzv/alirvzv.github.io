#!/usr/bin/env python3
"""Phase 985 tests: compatcorpus.  Corpus size, per-category
slices and pass rates by hand."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return bool(env["ok"][0, 0]), env["info"].data[0][0]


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


ok, info = run("[ok, info] = compatcorpus();")
assert ok
assert field(info, "nCases") == 14
assert field(info, "nPass") == 14
assert field(info, "nFail") == 0
assert field(info, "passRate") == 100
assert field(info, "maxAbsErr") < 1e-12
assert cells(info, "category") == ["all"]
assert cells(info, "categoryNames") == [
    "matrix", "syntax", "data", "function", "text"]
assert [float(v) for v in info["categoryPassRate"][0]] == \
    [100.0] * 5
assert [float(v) for v in info["caseOk"][0]] == [1.0] * 14
# Category slices: matrix 4, syntax 5, data 2, function 2,
# text 1 -- summing to the whole corpus.
counts = {}
for cat in ("matrix", "syntax", "data", "function", "text"):
    ok, info = run(f"[ok, info] = compatcorpus('{cat}');")
    assert ok and field(info, "passRate") == 100
    assert set(cells(info, "caseCategories")) == {cat}
    counts[cat] = field(info, "nCases")
assert counts == {"matrix": 4, "syntax": 5, "data": 2,
                  "function": 2, "text": 1}
assert sum(counts.values()) == 14
# Case-insensitive category word.
ok, info = run("[ok, info] = compatcorpus('MATRIX');")
assert ok and field(info, "nCases") == 4
expect_error("[ok, info] = compatcorpus('bogus');")
expect_error("[ok, info] = compatcorpus(3);")
expect_error("[ok, info] = compatcorpus('all', 'x');")
print("phase 985 compatcorpus: all tests passed")
