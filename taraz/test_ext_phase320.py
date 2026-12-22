#!/usr/bin/env python3
"""Phase 320 tests: preemptqueue. Closed-form Cobham / PK checks."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Single class = Pollaczek-Khinchine: lambda=0.5, s=1, E[S^2]=2
# (exponential): R = 1 + 0.5*2/(2*(1-0.5)) = 2 = 1/(mu-lambda).
R = val("R = preemptqueue(0.5, 1, 2); x = R;", "x").ravel()
assert abs(R[0] - 2) < 1e-12
# Deterministic service halves the wait: R = 1 + 0.5*1/(2*0.5)=1.5.
R = val("R = preemptqueue(0.5, 1, 1); x = R;", "x").ravel()
assert abs(R[0] - 1.5) < 1e-12
# Two exponential classes, lambda=(0.3,0.4), s=1, svc2=2.
# rho=(0.3,0.4), sigma=(0.3,0.7), W0=(0.3, 0.7).
# Preempt: R1 = 1 + 0.3/0.7 = 1.428571...
# R2 = 1/0.7 + 0.7/(0.7*0.3) = 1.428571 + 3.333333 = 4.761905.
src = "[R, info] = preemptqueue([0.3 0.4], [1 1], [2 2]); "
R = val(src + "x = R;", "x").ravel()
assert abs(R[0] - (1 + 0.3 / 0.7)) < 1e-12
assert abs(R[1] - (1 / 0.7 + 0.7 / 0.21)) < 1e-12
L = val(src + "x = info.L;", "x").ravel()
assert abs(L[0] - 0.3 * R[0]) < 1e-12  # Little's law
# Nonpreemptive: W0_K = 0.7; Wq1 = 0.7/0.7 = 1 -> R1 = 2;
# Wq2 = 0.7/(0.7*0.3) = 3.3333 -> R2 = 4.3333.
# Kleinrock conservation: sum rho_k Wq_k = rho*W0_K/(1-rho)
# = 0.7*0.7/0.3 = 1.63333; check 0.3*1 + 0.4*3.3333 = 1.63333.
srcn = ("[R, info] = preemptqueue([0.3 0.4], [1 1], [2 2], "
        "'nonpreempt'); ")
Rn = val(srcn + "x = R;", "x").ravel()
assert abs(Rn[0] - 2) < 1e-12 and abs(Rn[1] - (1 + 0.7 / 0.21)) < 1e-12
Wq = Rn - 1
assert abs(0.3 * Wq[0] + 0.4 * Wq[1] - 0.7 * 0.7 / 0.3) < 1e-12
# Preemption helps the top class, hurts the bottom one.
assert R[0] < Rn[0] and R[1] > Rn[1]
# Overload in low class only: lambda=(0.3, 0.9): sigma2 = 1.2,
# class 1 stable under preemption, class 2 Inf.
srcu = "[R, info] = preemptqueue([0.3 0.9], [1 1], [2 2]); "
Ru = val(srcu + "x = R;", "x").ravel()
assert math.isfinite(Ru[0]) and math.isinf(Ru[1])
st = val(srcu + "x = info.stable;", "x").ravel()
assert st[0] == 1 and st[1] == 0
expect_error("R = preemptqueue([0.3 0.4], [1 1], [0.5 2]);")
expect_error("R = preemptqueue([0.3 0.4], [1 1 1], [2 2]);")
expect_error("R = preemptqueue(0.5, 1, 2, 'fifo');")
print("phase 320 preemptqueue: all tests passed")
