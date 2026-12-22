"""Phase 243 tests: npv/irr/xirr. Hand values: [-100,110] -> 10%;
[-100,0,121] -> 10% over 2 periods; npv(0.1,[-100 110]) = 0."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-9):
    assert abs(float(a) - b) < tol, (a, b)


close(env("r = irr([-100 110]);")["r"][0, 0], 0.1)
close(env("r = irr([-100 0 121]);")["r"][0, 0], 0.1)
close(env("v = npv(0.1, [-100 110]);")["v"][0, 0], 0.0)
# Explicit times: 121 at t=2 discounted at 10% is 100.
close(env("v = npv(0.1, [-100 121], [0 2]);")["v"][0, 0], 0.0)
close(env("v = npv(0, [1 2 3]);")["v"][0, 0], 6.0)
# Fractional time: 100*(1.21)^0.5 = 110 at t=0.5, rate 21%.
close(env("v = npv(0.21, [-100 110], [0 0.5]);")["v"][0, 0], 0.0)
close(env("r = xirr([-100 110], [0 365]);")["r"][0, 0], 0.1)
close(env("r = xirr([-100 121], [730000 730730]);")["r"][0, 0], 0.1)
# Half year to +10%: annual rate 1.1^2-1 = 0.21.
close(env("r = xirr([-100 110], [0 182.5]);")["r"][0, 0], 0.21)
# Consistency: npv at the irr is zero for a longer flow.
e = env("cf = [-1000 300 400 500 200]; r = irr(cf); v = npv(r, cf);")
close(e["v"][0, 0], 0.0, 1e-6)
# Two roots (-100, 230, -132: roots 10% and 20%); guess picks nearest.
close(env("r = irr([-100 230 -132], 0.05);")["r"][0, 0], 0.1)
close(env("r = irr([-100 230 -132], 0.3);")["r"][0, 0], 0.2)

for bad in ("irr([100 200 300]);",            # no sign change
            "irr([-100]);",
            "xirr([-100 110], [365 0]);",     # dates not ascending
            "xirr([-100 110 120], [0 365]);",  # length mismatch
            "npv(-1.5, [-100 110]);",
            "npv(0.1, [-100 110], [0 -1]);"):
    try:
        run_source(bad)
    except EvalError:
        pass
    else:
        raise AssertionError(f"expected EvalError: {bad}")
print("PASS phase243 irr/xirr/npv")
