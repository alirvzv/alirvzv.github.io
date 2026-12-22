#!/usr/bin/env python3
"""Phase 838 tests: metaanalysis.  Hand-computed two-study case."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["pooled"][0], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Effects [0 1], se [0.5 0.5]: w=[4 4], FE=0.5, Q=2, df=1,
# tau2=(2-1)/(8-32/8)=0.25, RE weights 1/(0.25+0.25)=2 each,
# RE=0.5, reSE=sqrt(1/4)=0.5, I2=50%.
pooled, info = run("[pooled, info] = metaanalysis([0 1], "
                   "[0.5 0.5]);")
assert abs(pooled[0] - 0.5) < 1e-12
assert abs(pooled[1] - 0.5) < 1e-12
assert abs(field(info, "Q") - 2) < 1e-12
assert field(info, "df") == 1
assert abs(field(info, "tau2") - 0.25) < 1e-12
assert abs(field(info, "iSquared") - 50) < 1e-9
assert abs(field(info, "reSE") - 0.5) < 1e-12
assert abs(field(info, "feSE") - math.sqrt(1 / 8)) < 1e-12
assert list(info["weightsRE"][0]) == [50.0, 50.0]
# Q=2 on 1 df: p = 0.1573.
assert abs(field(info, "qPvalue") - 0.157299) < 1e-5
ci = info["reCI"][0]
assert abs(ci[0] - (0.5 - 1.959964 * 0.5)) < 1e-5
assert abs(ci[1] - (0.5 + 1.959964 * 0.5)) < 1e-5

# Homogeneous studies: tau2 = 0 and RE collapses to FE.
pooled, info = run("[pooled, info] = metaanalysis([0.30 0.31 "
                   "0.29], [0.2 0.2 0.2]);")
assert field(info, "tau2") == 0
assert abs(pooled[0] - pooled[1]) < 1e-12
assert abs(pooled[0] - 0.30) < 1e-12
assert field(info, "iSquared") == 0

# One precise study dominates FE but RE spreads the weights.
pooled, info = run("[pooled, info] = metaanalysis([0 1 1], "
                   "[0.05 0.5 0.5]);")
assert pooled[0] < 0.05
assert pooled[1] > pooled[0] + 0.2
assert info["weightsFE"][0][0] > 95
assert info["weightsRE"][0][0] < 60
assert field(info, "iSquared") > 70

expect_error("[pooled, info] = metaanalysis([0.5], [0.1]);")
expect_error("[pooled, info] = metaanalysis([0.5 0.6], [0.1 0]);")
expect_error("[pooled, info] = metaanalysis([0.5 0.6], [0.1]);")
print("phase 838 metaanalysis: all tests passed")
