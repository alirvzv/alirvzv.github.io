"""Phase 199 tests: lpsens on the classic textbook LP plus
perturbation checks of shadow prices and ranges."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


# max 3x+5y, x<=4, 2y<=12, 3x+2y<=18: opt (2,6), V=36,
# shadow [0, 1.5, 1], b ranges [2,inf] [6,18] [12,24],
# c ranges [0,7.5] [2,inf], reduced costs 0 (both basic)
e = env("[sh, br, info] = lpsens([3;5], [1 0; 0 2; 3 2],"
        "[4;12;18], 'Sense', 'max');")
d = e["info"].data[0][0]
assert np.allclose(d["x"].ravel(), [2, 6], atol=1e-7)
assert abs(d["fval"][0, 0] - 36) < 1e-7
assert np.allclose(e["sh"].ravel(), [0, 1.5, 1], atol=1e-7)
assert np.allclose(e["br"], [[2, np.inf], [6, 18], [12, 24]],
                   atol=1e-6)
assert np.allclose(d["cRanges"], [[0, 7.5], [2, np.inf]], atol=1e-6)
assert np.allclose(d["reducedCosts"].ravel(), [0, 0], atol=1e-7)
assert np.allclose(d["slack"].ravel(), [2, 0, 0], atol=1e-7)

# same LP as min -3x-5y: shadow negated, c ranges negated
e = env("[sh, br, info] = lpsens([-3;-5], [1 0; 0 2; 3 2],"
        "[4;12;18]);")
d = e["info"].data[0][0]
assert abs(d["fval"][0, 0] + 36) < 1e-7
assert np.allclose(e["sh"].ravel(), [0, -1.5, -1], atol=1e-7)
assert np.allclose(d["cRanges"], [[-7.5, 0], [-np.inf, -2]],
                   atol=1e-6)

# perturbation inside the range: b2 12 -> 13 raises V by shadow 1.5
e = env("[sh, br, info] = lpsens([3;5], [1 0; 0 2; 3 2],"
        "[4;13;18], 'Sense', 'max');")
assert abs(e["info"].data[0][0]["fval"][0, 0] - 37.5) < 1e-7
# outside the range (b2 = 20 > 18): constraint 2 slack, V capped by
# 3x+2y<=18 and x<=4 -> vertex (0,9) V=45, not 36+8*1.5=48
e = env("[sh, br, info] = lpsens([3;5], [1 0; 0 2; 3 2],"
        "[4;20;18], 'Sense', 'max');")
assert abs(e["info"].data[0][0]["fval"][0, 0] - 45) < 1e-7
assert abs(e["sh"][1, 0]) < 1e-7

# c perturbation inside range keeps the vertex: c1 = 7 -> (2,6)
e = env("[sh, br, info] = lpsens([7;5], [1 0; 0 2; 3 2],"
        "[4;12;18], 'Sense', 'max');")
assert np.allclose(e["info"].data[0][0]["x"].ravel(), [2, 6],
                   atol=1e-7)
# outside (c1 = 8 > 7.5): vertex moves to (4,3), V = 32+15 = 47
e = env("[sh, br, info] = lpsens([8;5], [1 0; 0 2; 3 2],"
        "[4;12;18], 'Sense', 'max');")
assert np.allclose(e["info"].data[0][0]["x"].ravel(), [4, 3],
                   atol=1e-7)

# min x+y s.t. -x-y <= -4: V=4, shadow -1, b range [-inf, 0]
e = env("[sh, br, info] = lpsens([1;1], [-1 -1], [-4]);")
assert abs(e["info"].data[0][0]["fval"][0, 0] - 4) < 1e-7
assert abs(e["sh"][0, 0] + 1) < 1e-7
assert np.allclose(e["br"], [[-np.inf, 0]], atol=1e-6)

# equality: min x+2y, x+y=10, x,y>=0: x=10, V=10, eqShadow 1,
# reduced cost of y is 1, c ranges (-inf,2] and [1,inf)
e = env("[sh, br, info] = lpsens([1;2], zeros(0,2), zeros(0,1),"
        "'Aeq', [1 1], 'beq', 10);")
d = e["info"].data[0][0]
assert np.allclose(d["x"].ravel(), [10, 0], atol=1e-7)
assert abs(d["eqShadow"][0, 0] - 1) < 1e-7
assert np.allclose(d["reducedCosts"].ravel(), [0, 1], atol=1e-7)
assert np.allclose(d["cRanges"], [[-np.inf, 2], [1, np.inf]],
                   atol=1e-6)
assert np.allclose(d["eqRanges"], [[0, np.inf]], atol=1e-6)

# upper bound active: max x s.t. x <= 10 (row) and ub 3: V=3,
# row shadow 0 (slack), b range [3, inf]
e = env("[sh, br, info] = lpsens(1, 1, 10, 'Sense', 'max',"
        "'ub', 3);")
d = e["info"].data[0][0]
assert abs(d["fval"][0, 0] - 3) < 1e-7
assert abs(e["sh"][0, 0]) < 1e-7
assert np.allclose(e["br"], [[3, np.inf]], atol=1e-6)

errs = 0
for bad in ("[sh, br] = lpsens([1;1], [1 1; -1 -1], [1; -5]);",
            "[sh, br] = lpsens([-1], [-1], [0], 'lb', -inf);",
            "[sh, br] = lpsens([1;2], [1 1], [1;2]);",
            "[sh, br] = lpsens([1], [1], [1], 'Sense', 'sideways');",
            "[sh, br] = lpsens([1], [1], [1], 'lb', 5, 'ub', 2);"):
    try:
        run_source(bad)
    except EvalError:
        errs += 1
assert errs == 5, errs

print("phase199 lpsens: all tests passed")
