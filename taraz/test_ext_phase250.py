"""Phase 250 tests: tsp2opt. Hand values: unit square, crossing tour
[1 3 2 4] has length 2+2*sqrt(2); optimum perimeter is 4."""
import math

from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-12):
    assert abs(float(a) - b) < tol, (a, b)


e = env("[t,L] = tsp2opt([0 0;0 1;1 1;1 0],[1 3 2 4]);")
close(e["L"][0, 0], 4.0)
assert sorted(e["t"].ravel().astype(int).tolist()) == [1, 2, 3, 4]
# Already-optimal tour stays at 4; default tour on the square is optimal.
close(env("[t,L] = tsp2opt([0 0;0 1;1 1;1 0],[1 2 3 4]);")["L"][0, 0], 4.0)
close(env("[t,L] = tsp2opt([0 0;0 1;1 1;1 0]);")["L"][0, 0], 4.0)
# Triangle 3-4-5: perimeter 12.
close(env("[t,L] = tsp2opt([0 0;3 0;0 4]);")["L"][0, 0], 12.0)
# 8 points on a circle, scrambled start: 2-opt must not worsen and
# must reach (near) the regular-octagon perimeter 16*sin(pi/8).
pts = ";".join(f"{math.cos(k*math.pi/4):.12f} {math.sin(k*math.pi/4):.12f}"
               for k in range(8))
e = env(f"C = [{pts}]; [t,L] = tsp2opt(C,[1 5 2 6 3 7 4 8]);")
assert sorted(e["t"].ravel().astype(int).tolist()) == list(range(1, 9))
close(e["L"][0, 0], 16 * math.sin(math.pi / 8), 1e-9)

for bad in ("tsp2opt([0 0;0 1;1 1;1 0],[1 1 2 3]);",   # repeated city
            "tsp2opt([0 0;0 1;1 1;1 0],[1 2 3]);",     # wrong length
            "tsp2opt([0 0;1 1]);",                      # fewer than 3 cities
            "tsp2opt([0;1;2]);"):                       # not n x 2
    try:
        run_source(bad)
    except EvalError:
        pass
    else:
        raise AssertionError(f"expected EvalError: {bad}")
print("PASS phase250 tsp2opt")
