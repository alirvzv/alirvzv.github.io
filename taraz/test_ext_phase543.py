#!/usr/bin/env python3
"""Phase 543 tests: gametheory. Hand-computed expected values."""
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

# Matching pennies: value 0, both mix 50/50, no pure Nash.
src = "eq = gametheory([1 -1; -1 1]); "
assert abs(num(src + "x = eq.value;")) < 1e-9
row_mix = val(src + "x = eq.rowMix;", "x").ravel()
col_mix = val(src + "x = eq.colMix;", "x").ravel()
assert all(abs(a - 0.5) < 1e-9 for a in row_mix)
assert all(abs(a - 0.5) < 1e-9 for a in col_mix)
assert val(src + "x = eq.pureNash;", "x").size == 0
assert val(src + "x = eq.mode;", "x") == "zero-sum"
# Rock-paper-scissors: value 0, uniform mixes.
src = "eq = gametheory([0 -1 1; 1 0 -1; -1 1 0]); "
assert abs(num(src + "x = eq.value;")) < 1e-9
row_mix = val(src + "x = eq.rowMix;", "x").ravel()
assert all(abs(a - 1 / 3) < 1e-9 for a in row_mix)
# Zero-sum with saddle point: A = [3 5; 1 2], maximin row1 (3),
# minimax col1 (3): value 3, pure strategies, pure Nash (1,1).
src = "eq = gametheory([3 5; 1 2]); "
assert abs(num(src + "x = eq.value;") - 3) < 1e-9
pure = val(src + "x = eq.pureNash;", "x")
assert list(pure.ravel()) == [1.0, 1.0]
# Asymmetric zero-sum: A = [4 1; 2 3].  Row mix p: col payoffs
# 4p+2(1-p) = 2+2p and p+3(1-p) = 3-2p; equal at p=0.25, value 2.5.
# Col mix q: row payoffs 4q+(1-q)=1+3q and 2q+3(1-q)=3-q;
# equal at q=0.5.
src = "eq = gametheory([4 1; 2 3]); "
assert abs(num(src + "x = eq.value;") - 2.5) < 1e-9
row_mix = val(src + "x = eq.rowMix;", "x").ravel()
col_mix = val(src + "x = eq.colMix;", "x").ravel()
assert abs(row_mix[0] - 0.25) < 1e-9
assert abs(col_mix[0] - 0.5) < 1e-9
# Prisoner's dilemma: unique Nash (defect, defect) = (2,2), payoff 1.
src = "eq = gametheory([3 0; 5 1], [3 5; 0 1]); "
assert val(src + "x = eq.mode;", "x") == "bimatrix"
pure = val(src + "x = eq.pureNash;", "x")
assert list(pure.ravel()) == [2.0, 2.0]
assert num(src + "x = eq.equilibriumCount;") == 1
assert abs(num(src + "x = eq.rowPayoffs;") - 1) < 1e-9
# Battle of the sexes: A=[2 0;0 1], B=[1 0;0 2].  Pure (1,1),(2,2)
# plus mixed row [2/3,1/3], col [1/3,2/3]: three equilibria.
src = "eq = gametheory([2 0; 0 1], [1 0; 0 2]); "
assert num(src + "x = eq.equilibriumCount;") == 3
pure = val(src + "x = eq.pureNash;", "x")
assert pure.shape == (2, 2)
rows = val(src + "x = eq.rowStrategies;", "x")
cols = val(src + "x = eq.colStrategies;", "x")
mixed = [i for i in range(3)
         if abs(rows[i, 0] - 2 / 3) < 1e-9
         and abs(cols[i, 0] - 1 / 3) < 1e-9]
assert len(mixed) == 1
# Mixed equilibrium payoffs: row 2*(2/3)*(1/3)+1*(1/3)*(2/3) = 2/3;
# col 1*(2/3)*(1/3)+2*(1/3)*(2/3) = 2/3.
row_pay = val(src + "x = eq.rowPayoffs;", "x").ravel()
assert abs(row_pay[mixed[0]] - 2 / 3) < 1e-9
expect_error("eq = gametheory([1 2; 3 4], [1 2 3]);")
print("phase 543 gametheory: all tests passed")
