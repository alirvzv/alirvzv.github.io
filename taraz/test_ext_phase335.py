#!/usr/bin/env python3
"""Phase 335 tests: hits / katzCentrality / harmonicCentrality."""
import math

import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


n = 0
# Directed 3-cycle: symmetry -> hub = auth = 1/sqrt3 each.
src = "[hub, auth, info] = hits([0 1 0; 0 0 1; 1 0 0]); "
assert np.allclose(val(src, "hub").ravel(), 1 / math.sqrt(3)); n += 1
assert np.allclose(val(src, "auth").ravel(), 1 / math.sqrt(3)); n += 1
# Single edge 1->2: hub = [1;0], auth = [0;1].
src2 = "[hub, auth] = hits([0 1; 0 0]); "
assert np.allclose(val(src2, "hub").ravel(), [1, 0], atol=1e-12); n += 1
assert np.allclose(val(src2, "auth").ravel(), [0, 1], atol=1e-12); n += 1
# 1->2, 1->3, 2->3.  A'A = [[0,0,0],[0,1,1],[0,1,2]] dominant
# eigenvector for block [[1,1],[1,2]]: lambda=(3+sqrt5)/2, auth
# proportional to (0, 1, (1+sqrt5)/2); hub proportional to A*auth.
src3 = "[hub, auth] = hits([0 1 1; 0 0 1; 0 0 0]); "
phi = (1 + math.sqrt(5)) / 2
auth_exp = np.array([0, 1, phi]); auth_exp /= np.linalg.norm(auth_exp)
assert np.allclose(val(src3, "auth").ravel(), auth_exp, atol=1e-10); n += 1
hub_exp = np.array([auth_exp[1] + auth_exp[2], auth_exp[2], 0])
hub_exp /= np.linalg.norm(hub_exp)
assert np.allclose(val(src3, "hub").ravel(), hub_exp, atol=1e-10); n += 1
# Katz chain 1->2, alpha .5 beta 1: x1=1, x2=1+.5*1=1.5.
assert np.allclose(val("x = katzCentrality([0 1; 0 0], 'Alpha', 0.5);",
                       "x").ravel(), [1, 1.5]); n += 1
# Katz mutual pair alpha .5: x = .5x+1 -> x=2 each.
assert np.allclose(val("x = katzCentrality([0 1; 1 0], 'Alpha', 0.5);",
                       "x").ravel(), [2, 2]); n += 1
# Beta scales linearly.
assert np.allclose(
    val("x = katzCentrality([0 1; 1 0], 'Alpha', 0.5, 'Beta', 3);",
        "x").ravel(), [6, 6]); n += 1
# alpha >= 1/rho (rho=1) is an error.
expect_error("x = katzCentrality([0 1; 1 0], 'Alpha', 1);"); n += 1
expect_error("x = katzCentrality([0 1; 1 0], 'Alpha', -0.1);"); n += 1
# Harmonic out on path 1->2->3: h1=(1+1/2)/2=.75, h2=1/2, h3=0.
assert np.allclose(
    val("h = harmonicCentrality([0 1 0; 0 0 1; 0 0 0]);", "h").ravel(),
    [0.75, 0.5, 0]); n += 1
# Harmonic in reverses.
assert np.allclose(
    val("h = harmonicCentrality([0 1 0; 0 0 1; 0 0 0], "
        "'Direction', 'in');", "h").ravel(), [0, 0.5, 0.75]); n += 1
# Disconnected: 1->2, node3 isolated: h = [1/2, 0, 0].
assert np.allclose(
    val("h = harmonicCentrality([0 1 0; 0 0 0; 0 0 0]);", "h").ravel(),
    [0.5, 0, 0]); n += 1
# Weighted: 1->2 weight 2, 1->3 weight 1, 2->3 weight 1:
# h1 = (1/2 + 1)/2 = .75, h2 = 1/2, h3 = 0.
assert np.allclose(
    val("h = harmonicCentrality([0 2 1; 0 0 1; 0 0 0], "
        "'Weighted', true);", "h").ravel(), [0.75, 0.5, 0]); n += 1
expect_error("[hub, auth] = hits(zeros(3));"); n += 1
expect_error("h = harmonicCentrality([0 -1; 0 0]);"); n += 1
expect_error("h = harmonicCentrality([0 1; 0 0], 'Direction', 'x');")
n += 1
print(f"phase 335 hits/katz/harmonic: {n} tests passed")
