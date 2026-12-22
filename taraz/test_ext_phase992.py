#!/usr/bin/env python3
"""Phase 992 tests: alphagate.  Margins hand-computed against
the published defaults [98 80 90 0 2 95 5 0.1]."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["verdict"], env["info"].data[0][0]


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


verdict, info = run(
    "[verdict, info] = alphagate([100 85 95 0 1 97 2 0.05]);")
assert verdict == "GO" and field(info, "go") == 1
assert field(info, "score") == 100
assert field(info, "nPassed") == 8 and field(info, "nTotal") == 8
assert cells(info, "failed") == []
margins = [float(v) for v in info["margins"][0]]
expected = [2, 5, 5, 0, 1, 2, 3, 0.05]
assert all(abs(m - e) < 1e-12 for m, e in zip(margins, expected))
# Exactly at every threshold still passes (margin zero).
verdict, info = run(
    "[verdict, info] = alphagate([98 80 90 0 2 95 5 0.1]);")
assert verdict == "GO"
# One open critical fails one gate: 7/8 = 87.5, NO-GO.
verdict, info = run(
    "[verdict, info] = alphagate([100 85 95 1 1 97 2 0.05]);")
assert verdict == "NO-GO" and field(info, "go") == 0
assert field(info, "score") == 87.5
assert cells(info, "failed") == ["openCritical"]
# Custom thresholds: relaxing coverage to 70 lets 75 pass.
verdict, info = run(
    "[verdict, info] = alphagate([100 75 95 0 1 97 2 0.05], "
    "[98 70 90 0 2 95 5 0.1]);")
assert verdict == "GO"
thresholds = [float(v) for v in info["thresholds"][0]]
assert thresholds[1] == 70
expect_error("[verdict, info] = alphagate([100 85 95]);")
expect_error(
    "[verdict, info] = alphagate([101 85 95 0 1 97 2 0.05]);")
expect_error(
    "[verdict, info] = alphagate([100 85 95 0.5 1 97 2 0.05]);")
expect_error(
    "[verdict, info] = alphagate([100 85 95 0 1 97 2 -1]);")
print("phase 992 alphagate: all tests passed")
