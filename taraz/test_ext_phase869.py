#!/usr/bin/env python3
"""Phase 869 tests: taxishare + jointcost.  Hand-computed."""
from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def row(arr):
    return [float(v) for v in arr[0]]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Costs [10 20 30]: segments 0-10 shared by 3, 10-20 by 2,
# 20-30 by 1.  Shares: 10/3, 10/3+5, 10/3+5+10.
shares, info = run("[shares, info] = taxishare([10 20 30]);",
                   "shares")
got = row(shares)
assert abs(got[0] - 10 / 3) < 1e-12
assert abs(got[1] - 25 / 3) < 1e-12
assert abs(got[2] - 55 / 3) < 1e-12
assert abs(sum(got) - 30) < 1e-12
assert field(info, "totalFare") == 30
assert row(info["equalSplit"]) == [10, 10, 10]
prop = row(info["proportionalSplit"])
assert abs(prop[0] - 5) < 1e-12 and abs(prop[2] - 15) < 1e-12
# Order of passengers does not matter, shares follow the person.
shares, info = run("[shares, info] = taxishare([30 10 20]);",
                   "shares")
got = row(shares)
assert abs(got[0] - 55 / 3) < 1e-12
assert abs(got[1] - 10 / 3) < 1e-12
# Equal costs split equally; a zero-cost passenger rides free.
shares, info = run("[shares, info] = taxishare([0 12 12]);",
                   "shares")
assert row(shares) == [0, 6, 6]
# Joint cost, two parties: standalone 10 and 12, together 15.
# Shapley: phi1 = (10 + (15-12))/2 = 6.5, phi2 = 8.5; the
# saving 7 is split equally.  Core slack min is 0 (grand
# coalition) against 3.5 for singletons.
shares, info = run("[shares, info] = jointcost([0 10 12 15]);",
                   "shares")
assert row(shares) == [6.5, 8.5]
assert field(info, "totalCost") == 15
assert field(info, "inCore") == 1
assert abs(field(info, "coreMinSlack")) < 1e-12
assert row(info["savings"]) == [3.5, 3.5]
# Three parties sharing a fixed facility: c(S) = 9 if S nonempty
# (masks 1..7 all 9).  Symmetry: each pays 3.  A pair pays 6 < 9,
# so no coalition gains by leaving: in the core.
shares, info = run(
    "[shares, info] = jointcost([0 9 9 9 9 9 9 9]);", "shares")
assert row(shares) == [3, 3, 3]
assert field(info, "inCore") == 1
# A cost game whose Shapley shares leave the core: c({1,2}) = 4
# is cheap, but party 3 is expensive to add.  c by mask:
# 0, {1}=10, {2}=10, {1,2}=4, {3}=10, {1,3}=20, {2,3}=20,
# {1,2,3}=24.  phi1 = phi2 by symmetry; marginals of 1:
# 10 (w 1/3), 4-10=-6 (w 1/6), 20-10=10 (w 1/6), 24-20=4
# (w 1/3) -> 10/3 -1 +5/3 +4/3 = 16/3.  Pair {1,2} pays 32/3
# > c = 4, so outside the core.
shares, info = run(
    "[shares, info] = jointcost([0 10 10 4 10 20 20 24]);",
    "shares")
got = row(shares)
assert abs(got[0] - 16 / 3) < 1e-12
assert abs(got[1] - 16 / 3) < 1e-12
assert abs(sum(got) - 24) < 1e-12
assert field(info, "inCore") == 0
assert field(info, "coreMinSlack") < 0
expect_error("[shares, info] = taxishare([10 -5]);")
expect_error("[shares, info] = jointcost([0 1 2]);")
expect_error("[shares, info] = jointcost([1 10 12 15]);")
print("phase 869 taxishare+jointcost: all tests passed")
