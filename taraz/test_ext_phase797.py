#!/usr/bin/env python3
"""Phase 797 tests: solow. Hand steady state, golden rule."""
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


s, alpha, delta, n, g = 0.2, 1 / 3, 0.05, 0.01, 0.02
be = (1 + n) * (1 + g) - (1 - delta)
kstar = (s / be) ** (1 / (1 - alpha))

it = run_source(f"[path, st] = solow({s}, {alpha:.15g}, {delta}, {n}, "
                f"{g}, 1, 300);")
path, st = it.env["path"], it.env["st"].data[0][0]
check("solow path shape", path.shape == (301, 3))
check("solow kstar hand value", abs(st["kstar"][0, 0] - kstar) < 1e-12)
check("solow ystar/cstar",
      abs(st["ystar"][0, 0] - kstar ** alpha) < 1e-12
      and abs(st["cstar"][0, 0] - (1 - s) * kstar ** alpha) < 1e-12)
check("solow converges from below monotonically",
      np.all(np.diff(path[:, 0]) > 0)
      and abs(path[-1, 0] - kstar) < 0.01 * kstar)
# one-step transition recomputed independently
k1 = (s * 1.0 + (1 - delta) * 1.0) / ((1 + n) * (1 + g))
check("solow first step", abs(path[1, 0] - k1) < 1e-14
      and path[0, 0] == 1 and abs(path[0, 2] - 0.8) < 1e-14)

# starting at kstar stays there
it = run_source(f"[path, st] = solow({s}, {alpha:.15g}, {delta}, {n}, "
                f"{g}, {kstar:.15g}, 10);")
check("solow steady state is fixed point",
      np.allclose(it.env["path"][:, 0], kstar, atol=1e-10))

# golden rule: s = alpha maximises steady consumption
check("solow sgolden = alpha", abs(st["sgolden"][0, 0] - alpha) < 1e-15)
c_gold = st["cgolden"][0, 0]
for s_alt in (alpha - 0.1, alpha + 0.1):
    it = run_source(f"[path, st2] = solow({s_alt:.15g}, "
                    f"{alpha:.15g}, {delta}, {n}, {g}, 1, 5);")
    check(f"solow golden c beats s={s_alt:.3f}",
          c_gold > it.env["st2"].data[0][0]["cstar"][0, 0])
it = run_source(f"[path, st2] = solow({alpha:.15g}, {alpha:.15g}, "
                f"{delta}, {n}, {g}, 1, 5);")
check("solow at s=alpha cstar = cgolden",
      abs(it.env["st2"].data[0][0]["cstar"][0, 0] - c_gold) < 1e-12)
check("solow halflife formula",
      abs(st["halflife"][0, 0]
          - np.log(2) / ((1 - alpha) * (delta + n + g))) < 1e-12)

err("solow s out of range", "[path, st] = solow(1.5);")
err("solow k0 negative", "[path, st] = solow(0.2, 0.33, 0.05, 0.01, "
    "0.02, -1);")

print(f"phase 797: {PASS} checks passed")
