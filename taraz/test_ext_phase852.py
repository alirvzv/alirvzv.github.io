#!/usr/bin/env python3
"""Phase 852 tests: poissongoals. Poisson values by hand."""
import math

from mr import run_source, EvalError


def run(src, var="prob"):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def pois(lam, k):
    return math.exp(-lam) * lam ** k / math.factorial(k)


# Independent Poissons, rho = 0: P(0,0) = exp(-2.5) etc.
prob, info = run("[prob, info] = poissongoals(1.5, 1.0, 0, 15);")
assert abs(prob.sum() - 1) < 1e-12
assert abs(prob[0, 0] - math.exp(-2.5)) < 1e-9
assert abs(prob[2, 1] - pois(1.5, 2) * pois(1.0, 1)) < 1e-9
assert abs(info["homeWin"][0, 0] + info["draw"][0, 0]
           + info["awayWin"][0, 0] - 1) < 1e-12
assert info["homeWin"][0, 0] > info["awayWin"][0, 0]
# Draw probability by direct sum.
draw = sum(pois(1.5, k) * pois(1.0, k) for k in range(16))
assert abs(info["draw"][0, 0] - draw) < 1e-9
# Most likely score for 1.5 vs 1.0 is 1-1 (P=0.3347*0.3679=0.1231)
# vs 1-0 (0.1231) -- compare exactly: P(1,1)=P(1,0) since la=1.
assert list(info["mostLikelyScore"][0]) in ([1, 0], [1, 1])
# Dixon-Coles rho<0 lifts 0-0 and 1-1, lowers 1-0 and 0-1.
p0, _ = run("[prob, info] = poissongoals(1.6, 1.1, 0);")
p1, info1 = run("[prob, info] = poissongoals(1.6, 1.1, -0.08);")
assert p1[0, 0] > p0[0, 0] and p1[1, 1] > p0[1, 1]
assert p1[1, 0] < p0[1, 0] and p1[0, 1] < p0[0, 1]
assert abs(p1.sum() - 1) < 1e-12
# over25 + under = 1 via direct sum on the returned grid.
over = sum(p1[h, a] for h in range(11) for a in range(11)
           if h + a >= 3)
assert abs(info1["over25"][0, 0] - over) < 1e-12
# btts for independent case: (1-e^-lh)(1-e^-la).
prob, info = run("[prob, info] = poissongoals(1.5, 1.0, 0, 20);")
assert abs(info["btts"][0, 0]
           - (1 - math.exp(-1.5)) * (1 - math.exp(-1.0))) < 1e-9
# Fit: team 1 strong attack, team 3 weak; repeated fixtures.
matches = []
for _ in range(10):
    matches += [[1, 2, 3, 1], [2, 1, 1, 2], [1, 3, 4, 0],
                [3, 1, 0, 3], [2, 3, 2, 0], [3, 2, 1, 1]]
src_matches = "[" + "; ".join(" ".join(map(str, r))
                              for r in matches) + "]"
strength, info = run(
    f"[strength, info] = poissongoals('fit', {src_matches});",
    var="strength")
att = list(info["attack"][0])
dfn = list(info["defence"][0])
assert att[0] > att[1] > att[2], att
assert dfn[0] > dfn[2], dfn
assert abs(sum(att)) < 1e-9
assert info["homeAdvantage"][0, 0] > 0
assert strength.shape == (3, 2)
expect_error("[prob, info] = poissongoals(0, 1.0);")
expect_error("[prob, info] = poissongoals(1.5, 1.0, 0.9);")
expect_error("[prob, info] = poissongoals(5, 5, -0.4);")
expect_error("[strength, info] = poissongoals('fit', "
             "[1 1 2 0; 1 2 1 1; 2 1 0 0; 2 1 1 2]);")
print("phase 852 poissongoals: all tests passed")
