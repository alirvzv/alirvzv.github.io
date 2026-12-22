"""Phase 242 tests: bondprice. Hand values: zero-coupon 100, y=5%, 2y,
annual: price=100/1.05^2=90.70294785, Macaulay=2, modified=2/1.05,
convexity=2*3/1.05^2=5.44217687."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-7):
    assert abs(float(a) - b) < tol, (a, b)


e = env("[p,mac,mod,cvx] = bondprice(100,0,0.05,2,1);")
close(e["p"][0, 0], 90.70294784580599)
close(e["mac"][0, 0], 2.0)
close(e["mod"][0, 0], 1.9047619047619047)
close(e["cvx"][0, 0], 5.442176870748299)
# Par bond: coupon == yield -> price == face (any freq).
close(env("p = bondprice(100,0.08,0.08,5,2);")["p"][0, 0], 100.0, 1e-9)
close(env("p = bondprice(1000,0.06,0.06,10,4);")["p"][0, 0], 1000.0, 1e-7)
# Premium bond hand check, 1y annual 10% coupon, 5% yield:
# price = 110/1.05 = 104.76190476, duration 1.
e = env("[p,mac] = bondprice(100,0.10,0.05,1,1);")
close(e["p"][0, 0], 104.76190476190476)
close(e["mac"][0, 0], 1.0)
# Price falls as yield rises; duration below maturity for coupon bond.
e = env("p1 = bondprice(100,0.08,0.04,5,2);"
        "p2 = bondprice(100,0.08,0.10,5,2);"
        "[p,mac,mod] = bondprice(100,0.08,0.08,5,2);")
assert e["p1"][0, 0] > 100 > e["p2"][0, 0]
assert 0 < e["mod"][0, 0] < e["mac"][0, 0] < 5

for bad in ("bondprice(-100,0.08,0.06,5,2);",
            "bondprice(100,0.08,0.06,5.3,2);",   # non-integer periods
            "bondprice(100,0.08,-3,5,2);",       # yield <= -freq
            "bondprice(100,0.08,0.06,5,0);"):
    try:
        run_source(bad)
    except EvalError:
        pass
    else:
        raise AssertionError(f"expected EvalError: {bad}")
print("PASS phase242 bondprice")
