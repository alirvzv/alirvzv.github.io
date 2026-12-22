#!/usr/bin/env python3
"""Phase 848 tests: trueskill.

Reference update computed independently from the Herbrich et al.
formulas with math.erf: mu=25, sigma=25/3, beta=25/6, tau=0,
equal players, winner mu = 25 + sigma^2/c * phi(0)/Phi(0),
c = sqrt(2*beta^2 + 2*sigma^2).
"""
import math

from mr import run_source, EvalError


def run(src, var="mu"):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


sig, beta = 25 / 3, 25 / 6
c = math.sqrt(2 * beta ** 2 + 2 * sig ** 2)
v = (1 / math.sqrt(2 * math.pi)) / 0.5
w = v * v
mu_win = 25 + sig ** 2 / c * v
sig_new = sig * math.sqrt(1 - sig ** 2 / c ** 2 * w)
mu, info = run("[mu, info] = trueskill(25, 25/3, [1 2 1], 25/6, 0);")
assert abs(mu[0, 0] - mu_win) < 1e-9, (mu[0, 0], mu_win)
assert abs(mu[0, 1] - (50 - mu_win)) < 1e-9
assert abs(info["sigma"][0, 0] - sig_new) < 1e-9
assert abs(info["sigma"][0, 0] - info["sigma"][0, 1]) < 1e-12
# Conservative skill mu - 3 sigma; win prob of equals is 0.5 diag.
assert abs(info["conservativeSkill"][0, 0]
           - (mu[0, 0] - 3 * sig_new)) < 1e-9
assert info["winProb"][0, 0] == 0.5
assert info["winProb"][0, 1] > 0.5 > info["winProb"][1, 0]
assert abs(info["winProb"][0, 1] + info["winProb"][1, 0] - 1) < 1e-12
# Outcome -1 mirrors outcome 1 with players swapped.
mu2, _ = run("[mu, info] = trueskill(25, 25/3, [2 1 -1], 25/6, 0);")
assert abs(mu2[0, 0] - mu[0, 0]) < 1e-12
# Draw between equals: mu unchanged, sigma shrinks (margin > 0).
mu3, info3 = run("[mu, info] = trueskill(25, 25/3, [1 2 0], "
                 "25/6, 0, 1);")
assert abs(mu3[0, 0] - 25) < 1e-9 and abs(mu3[0, 1] - 25) < 1e-9
assert info3["sigma"][0, 0] < sig
# Upset moves mu more than an expected win.
mu_up, _ = run("[mu, info] = trueskill([20 30], [5 5], [1 2 1], "
               "25/6, 0);")
mu_exp, _ = run("[mu, info] = trueskill([30 20], [5 5], [1 2 1], "
                "25/6, 0);")
assert (mu_up[0, 0] - 20) > (mu_exp[0, 0] - 30) > 0
# Repeated wins: mu strictly increasing, sigma strictly falling.
mu4, info4 = run("[mu, info] = trueskill(25, 25/3, "
                 "[1 2 1; 1 2 1; 1 2 1; 1 2 1], 25/6, 0);")
hist = info4["historyMu"][:, 0]
assert all(hist[k + 1] > hist[k] for k in range(4))
assert info4["sigma"][0, 0] < sig_new
assert list(info4["gamesPlayed"][0]) == [4.0, 4.0]
expect_error("[mu, info] = trueskill(25, 25/3, [1 2 2]);")
expect_error("[mu, info] = trueskill(25, -1, [1 2 1]);")
expect_error("[mu, info] = trueskill([25 25 25], 25/3, [1 4 1]);")
expect_error("[mu, info] = trueskill(25, 25/3, [1 1 1]);")
print("phase 848 trueskill: all tests passed")
