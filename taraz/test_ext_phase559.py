#!/usr/bin/env python3
"""Phase 559 tests: safetyrisk. Hand-computed expected values."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Barriers fail with p = 0.1, 0.2: path probs SS .72, SF .18,
# FS .08, FF .02; expected consequence .18*10+.08*100+.02*1000
# = 29.8; risk rate 0.1*29.8 = 2.98; worst path FF (4) with
# risk 0.1*0.02*1000 = 2.0; P(any fail) = 0.28, P(all) = 0.02.
src = "[risk, info] = safetyrisk(0.1, [0.1 0.2], [0 10 100 1000]); "
assert abs(num(src + "x = risk;") - 2.98) < 1e-12
assert abs(num(src + "x = info.expectedConsPerEvent;") - 29.8) < 1e-12
probs = val(src + "x = info.pathProbs;", "x")
assert all(abs(float(probs[0, k]) - v) < 1e-12
           for k, v in enumerate([0.72, 0.18, 0.08, 0.02]))
assert abs(num(src + "x = info.probAnyFailure;") - 0.28) < 1e-12
assert abs(num(src + "x = info.probAllFail;") - 0.02) < 1e-12
assert num(src + "x = info.worstPath;") == 4
assert abs(num(src + "x = info.worstPathRisk;") - 2.0) < 1e-12
# Perfect barriers: all risk vanishes.
assert num("[r, i] = safetyrisk(1, [0 0], [0 10 100 1000]); x = r;") == 0
expect_error("[r, i] = safetyrisk(0.1, [0.1 0.2], [0 10 100]);")
expect_error("[r, i] = safetyrisk(0.1, [0.1 1.2], [0 10 100 1000]);")
print("phase 559 safetyrisk: all tests passed")
