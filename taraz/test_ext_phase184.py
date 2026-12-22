#!/usr/bin/env python3
"""Phase 184 tests: stepwise, robustfit. Hand-computed values."""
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


# y = 1 + 2 x1 + tiny noise; x2 is unrelated -> only x1 enters
it = run_source(
    "x1 = (1:30)'; x2 = mod((1:30)', 3); x3 = sin((1:30)');"
    "y = 1 + 2*x1 + 0.01*cos(3*(1:30)');"
    "[b, se, pval, inmodel, st] = stepwise([x1 x2 x3], y);")
check("stepwise selects x1 only",
      list(it.env["inmodel"].ravel()) == [True, False, False])
check("stepwise coefficients",
      np.allclose(it.env["b"].ravel()[[0, 1]], [1, 2], atol=0.01)
      and it.env["b"][2, 0] == 0 and it.env["pval"][2, 0] == 1)
check("stepwise stats", it.env["st"].data[0][0]["dfr"][0, 0] == 1
      and it.env["st"].data[0][0]["pval"][0, 0] < 1e-10)

# both predictors matter: y = 3 - x1 + 0.5 x2 + tiny noise
it = run_source(
    "x1 = (1:40)'; x2 = mod((1:40)', 7);"
    "y = 3 - x1 + 0.5*x2 + 0.01*sin(2*(1:40)');"
    "[b, se, pval, inmodel] = stepwise([x1 x2], y);")
check("stepwise selects both",
      list(it.env["inmodel"].ravel()) == [True, True]
      and np.allclose(it.env["b"].ravel(), [3, -1, 0.5], atol=0.02))

# pure noise response: nothing should enter at PEnter = 1e-6
it = run_source(
    "x1 = (1:30)'; y = sin(5*(1:30)');"
    "[b, se, pval, inmodel] = stepwise(x1, y, 'PEnter', 1e-6);")
check("stepwise empty model", list(it.env["inmodel"].ravel()) == [False])

# robustfit: exact line y = 1 + 2x for x=1..9, gross outlier at x=10
it = run_source("[b, st] = robustfit((1:10)', "
                "[3; 5; 7; 9; 11; 13; 15; 17; 19; 100]);")
check("robustfit resists outlier",
      np.allclose(it.env["b"].ravel(), [1, 2], atol=0.05))
w = it.env["st"].data[0][0]["w"].ravel()
check("robustfit outlier weight ~ 0", w[-1] < 0.01 and w[0] > 0.5)
check("robustfit stats fields",
      it.env["st"].data[0][0]["dfe"][0, 0] == 8
      and np.all(it.env["st"].data[0][0]["se"] > 0))

# OLS comparison: slope dragged far from 2
it = run_source("[b, st] = robustfit((1:10)', "
                "[3; 5; 7; 9; 11; 13; 15; 17; 19; 100], 'ols');")
check("robustfit ols dragged", it.env["b"][1, 0] > 4)

# huber on clean data recovers the line; const off through origin
it = run_source("[b, st] = robustfit((1:8)', 3*(1:8)', 'huber', [], 'off');")
check("robustfit huber no const", np.allclose(it.env["b"], [[3]], atol=1e-6))

err("stepwise PEnter > PRemove",
     "[b, se, p, m] = stepwise([(1:20)', mod((1:20)', 3)], (1:20)', "
     "'PEnter', 0.2, 'PRemove', 0.1);")
err("stepwise row mismatch", "[b, se, p, m] = stepwise(rand(10, 2), rand(9, 1));")
err("robustfit bad wfun", "[b, st] = robustfit((1:10)', (1:10)', 'nope');")
err("robustfit bad const",
     "[b, st] = robustfit((1:10)', (1:10)', 'huber', [], 'maybe');")
err("robustfit collinear",
     "x = (1:10)'; [b, st] = robustfit([x, 2*x], x);")

print(f"phase 184: {PASS} checks passed")
