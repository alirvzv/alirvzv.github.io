#!/usr/bin/env python3
"""Phase 856 tests: auctionformats.

Uniform values: revenue without reserve is (n-1)/(n+1);
optimal reserve is 1/2 for any n; n=2 at r=1/2 revenue is 5/12;
first-price bid b(v)=(n-1)/n*v; all-pay bid b(v)=(n-1)/n*v^n.
"""
import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["out"].data[0][0], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


for n in (2, 3, 5, 10):
    out, _ = run(f"[out, info] = auctionformats({n}, 1, 0, 50000, 1);")
    assert abs(out["revenue"][0, 0] - (n - 1) / (n + 1)) < 1e-9, n
    assert abs(out["optimalReserve"][0, 0] - 0.5) < 1e-9
    assert out["saleProb"][0, 0] == 1
    # Monte-Carlo cross-check within 4 standard errors.
    assert abs(out["simRevenue"][0, 0] - out["revenue"][0, 0]) \
        < 4 * out["simStdErr"][0, 0] + 1e-9
    # Revenue equivalence across the five formats.
    assert np.allclose(out["revenuesByFormat"][0],
                       out["revenue"][0, 0])
# n=2, reserve 1/2: revenue 5/12, sale prob 3/4.
out, _ = run("[out, info] = auctionformats(2, 1, 0.5, 50000, 2);")
assert abs(out["revenue"][0, 0] - 5 / 12) < 1e-9
assert abs(out["saleProb"][0, 0] - 0.75) < 1e-12
assert abs(out["revenueAtOptimal"][0, 0] - 5 / 12) < 1e-9
# Optimal reserve beats no reserve; too-high reserve loses.
out0, _ = run("[out, info] = auctionformats(2, 1, 0, 50000, 2);")
out9, _ = run("[out, info] = auctionformats(2, 1, 0.9, 50000, 2);")
assert out["revenue"][0, 0] > out0["revenue"][0, 0]
assert out9["revenue"][0, 0] < out["revenue"][0, 0]
# Bid functions, n=5 uniform, no reserve: b(v) = 0.8 v,
# all-pay b(v) = 0.8 v^5.
out, info = run("[out, info] = auctionformats(5, 1, 0, 50000, 3);")
grid = info["bidValues"][0]
assert np.allclose(info["bidFirstPrice"][0], 0.8 * grid, atol=1e-9)
assert np.allclose(info["bidAllPay"][0], 0.8 * grid ** 5, atol=1e-8)
# Expected winner value n=2 uniform no reserve: E[max] = 2/3,
# winner surplus = 2/3 - 1/3 = 1/3.
out, _ = run("[out, info] = auctionformats(2, 1, 0, 50000, 4);")
assert abs(out["expectedWinnerValue"][0, 0] - 2 / 3) < 1e-9
assert abs(out["winnerSurplus"][0, 0] - 1 / 3) < 1e-9
# Power distribution alpha=2: virtual value zero where
# v = (1-v^2)/(2v) -> 3v^2 = 1 -> r* = 1/sqrt(3).
out, _ = run("[out, info] = auctionformats(3, 2, 0, 50000, 5);")
assert abs(out["optimalReserve"][0, 0] - 1 / np.sqrt(3)) < 1e-9
assert abs(out["simRevenue"][0, 0] - out["revenue"][0, 0]) \
    < 4 * out["simStdErr"][0, 0] + 1e-9
expect_error("[out, info] = auctionformats(0);")
expect_error("[out, info] = auctionformats(5, 1, 1);")
expect_error("[out, info] = auctionformats(5, -1);")
print("phase 856 auctionformats: all tests passed")
