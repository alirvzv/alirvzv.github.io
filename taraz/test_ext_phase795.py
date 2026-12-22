#!/usr/bin/env python3
"""Phase 795 tests: synthcontrol. Exact convex combination."""
import numpy as np

from mr import run_source, EvalError

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAILED: {name}"
    PASS += 1
    print(f"ok {PASS}: {name}")


def err(name, src):
    try:
        run_source(src)
    except EvalError:
        check(name, True)
        return
    check(name, False)


def litm(M):
    return "[" + ";".join(" ".join(f"{v:.12g}" for v in row)
                           for row in np.atleast_2d(M)) + "]"


# treated = 0.3 A + 0.7 B pre, +2 effect post; C is a decoy donor
rng = np.random.default_rng(2)
T, t0 = 30, 21
A = np.cumsum(rng.standard_normal(T)) + 10
B = np.cumsum(rng.standard_normal(T)) + 5
C = np.cumsum(rng.standard_normal(T)) - 20
treated = 0.3 * A + 0.7 * B
treated[t0 - 1:] += 2.0
Y = np.column_stack([treated, A, B, C])
it = run_source(f"[w, st] = synthcontrol({litm(Y)}, {t0});")
w = it.env["w"].ravel()
s = it.env["st"].data[0][0]
check("synth weights exact", np.allclose(w, [0.3, 0.7, 0], atol=1e-6))
check("synth weights simplex", abs(w.sum() - 1) < 1e-12
      and np.all(w >= 0))
check("synth effect = 2", abs(s["effect"][0, 0] - 2) < 1e-6)
check("synth pre rmspe ~ 0", s["rmspepre"][0, 0] < 1e-6)
check("synth gap pre ~ 0, post = 2",
      np.max(np.abs(s["gap"][:t0 - 1])) < 1e-6
      and np.allclose(s["gap"][t0 - 1:], 2, atol=1e-6))
check("synth placebo p smallest possible",
      abs(s["placebop"][0, 0] - 0.25) < 1e-12)
check("synth counts", s["npre"][0, 0] == 20 and s["npost"][0, 0] == 10)

# noisy version: effect recovered approximately
rng = np.random.default_rng(14)
treated2 = 0.5 * A + 0.5 * B + 0.05 * rng.standard_normal(T)
treated2[t0 - 1:] += 1.5
Y2 = np.column_stack([treated2, A, B, C])
it = run_source(f"[w, st] = synthcontrol({litm(Y2)}, {t0});")
s = it.env["st"].data[0][0]
check("synth noisy effect near 1.5", abs(s["effect"][0, 0] - 1.5) < 0.2)
check("synth noisy weights near halves",
      np.allclose(it.env["w"].ravel()[:2], [0.5, 0.5], atol=0.1))

err("synth t0 too early",
    "[w, st] = synthcontrol([sin((1:20)') cos((1:20)')], 2);")
err("synth no donors", "[w, st] = synthcontrol(sin((1:20)'), 11);")

print(f"phase 795: {PASS} checks passed")
