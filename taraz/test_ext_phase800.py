#!/usr/bin/env python3
"""Phase 800 tests: hpfilter + bkfilter. Exact linear cases."""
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


def lit(v):
    return "[" + ";".join(f"{x:.12g}" for x in np.ravel(v)) + "]"


# HP: linear series -> cycle exactly 0, trend = y
t = np.arange(1.0, 51.0)
y = 3 + 0.5 * t
it = run_source(f"[trend, cycle, st] = hpfilter({lit(y)}, 1600);")
check("hp linear cycle zero",
      np.max(np.abs(it.env["cycle"])) < 1e-8)
check("hp linear trend = y",
      np.allclose(it.env["trend"].ravel(), y, atol=1e-8))

# HP lambda=0 -> trend = y; huge lambda -> trend near linear fit
rng = np.random.default_rng(1)
y = np.cumsum(rng.standard_normal(80))
it = run_source(f"[trend, cycle, st] = hpfilter({lit(y)}, 0);")
check("hp lambda=0 trend=y",
      np.allclose(it.env["trend"].ravel(), y, atol=1e-12))
it = run_source(f"[trend, cycle, st] = hpfilter({lit(y)}, 1e10);")
lin = np.polyval(np.polyfit(np.arange(80.0), y, 1), np.arange(80.0))
check("hp huge lambda trend ~ linear fit",
      np.max(np.abs(it.env["trend"].ravel() - lin)) < 0.05)
# HP vs dense normal equations, independent solve
lam = 100.0
n = len(y)
D = np.diff(np.eye(n), 2, axis=0)
trend_ref = np.linalg.solve(np.eye(n) + lam * D.T @ D, y)
it = run_source(f"[trend, cycle, st] = hpfilter({lit(y)}, {lam});")
check("hp matches dense solve",
      np.allclose(it.env["trend"].ravel(), trend_ref, atol=1e-9))
check("hp trend+cycle=y",
      np.allclose(it.env["trend"].ravel() + it.env["cycle"].ravel(),
                  y, atol=1e-12))
check("hp default lambda 1600",
      run_source(f"[trend, cycle, st] = hpfilter({lit(y)});")
      .env["st"].data[0][0]["lambda"][0, 0] == 1600)

# BK: weights sum to zero and are symmetric
t = np.arange(1.0, 121.0)
y = np.sin(2 * np.pi * t / 16)
it = run_source(f"[cycle, st] = bkfilter({lit(y)}, 6, 32, 12);")
s = it.env["st"].data[0][0]
w = s["weights"].ravel()
check("bk weights zero-sum symmetric",
      abs(w.sum()) < 1e-14 and np.allclose(w, w[::-1], atol=1e-15))
cyc = it.env["cycle"].ravel()
check("bk NaN ends", np.all(np.isnan(cyc[:12]))
      and np.all(np.isnan(cyc[-12:]))
      and np.all(np.isfinite(cyc[12:-12])))
check("bk period-16 sine passes through",
      np.max(np.abs(cyc[12:-12] - y[12:-12])) < 0.05)
# trend only -> cycle ~ 0 interior (zero-sum weights kill linear trend)
it = run_source(f"[cycle, st] = bkfilter({lit(5 + 0.1 * t)}, 6, 32, 12);")
cyc = it.env["cycle"].ravel()
check("bk kills linear trend",
      np.max(np.abs(cyc[12:-12])) < 1e-10)
# very slow sine (period 200) is mostly removed
y_slow = np.sin(2 * np.pi * t / 200)
it = run_source(f"[cycle, st] = bkfilter({lit(y_slow)}, 6, 32, 12);")
cyc = it.env["cycle"].ravel()
check("bk removes slow cycle",
      np.max(np.abs(cyc[12:-12])) < 0.25)

err("hp negative lambda", "[trend, cycle, st] = hpfilter((1:20)', -5);")
err("bk pl >= pu", "[cycle, st] = bkfilter(sin((1:60)'), 32, 6);")
err("bk series too short for K",
    "[cycle, st] = bkfilter(sin((1:20)'), 6, 32, 12);")

print(f"phase 800: {PASS} checks passed")
