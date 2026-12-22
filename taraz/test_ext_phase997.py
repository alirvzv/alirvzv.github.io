#!/usr/bin/env python3
"""Phase 997 tests: codesecurityscan.  Weights: critical 25,
high 15, medium 8, low 3."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["score"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


score, info = run(
    "[score, info] = codesecurityscan({'x = 1', 'y = x + 2'});")
assert score == 100 and field(info, "clean") == 1
assert field(info, "nFindings") == 0 and field(info, "nLines") == 2
# eval (critical 25) + hardcoded password (high 15) = 60.
score, info = run(
    "[score, info] = codesecurityscan({'eval(user_input)', "
    "'password = ''hunter2secret'''});")
assert score == 60 and field(info, "clean") == 0
assert field(info, "nCritical") == 1 and field(info, "nHigh") == 1
findings = [r[0] for r in info["findings"].data]
assert findings == ["1:eval-exec:critical",
                    "2:hardcoded-secret:high"]
# Comment documenting eval is not a finding; placeholder
# password is not a secret; yaml.safe_load is safe.
score, info = run(
    "[score, info] = codesecurityscan({'# never eval(x) here', "
    "'password = ''changeme''', 'cfg = yaml.safe_load(f)'});")
assert score == 100 and field(info, "nFindings") == 0
# pickle critical, weak hash medium, bare except low:
# 100 - 25 - 8 - 3 = 64.
score, info = run(
    "[score, info] = codesecurityscan({'obj = pickle.loads(data)', "
    "'h = hashlib.md5(data)', 'except:'});")
assert score == 64
assert field(info, "nMedium") == 1 and field(info, "nLow") == 1
# Score floors at zero under many criticals.
lines = ", ".join(["'eval(x)'"] * 6)
score, info = run(f"[score, info] = codesecurityscan({{{lines}}});")
assert score == 0 and field(info, "nCritical") == 6
expect_error("[score, info] = codesecurityscan({});")
expect_error("[score, info] = codesecurityscan(42);")
print("phase 997 codesecurityscan: all tests passed")
