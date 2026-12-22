#!/usr/bin/env python3
"""Phase 544 tests: auction. Hand-computed expected values."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Bids [80 100 90]: bidder 2 wins.
# First price pays 100; second price pays 90; English with increment
# 5 pays 95; Dutch pays own threshold 100.
for kind, price in [("first", 100), ("second", 90), ("dutch", 100)]:
    src = f"[price, info] = auction([80 100 90], '{kind}'); "
    assert num(src + "x = price;") == price, kind
    assert num(src + "x = info.winner;") == 2
src = ("[price, info] = auction([80 100 90], 'english', "
       "'Increment', 5); ")
assert num(src + "x = price;") == 95
# English price capped at winning bid: increment 50 -> min(100, 140).
src = ("[price, info] = auction([80 100 90], 'english', "
       "'Increment', 50); ")
assert num(src + "x = price;") == 100
# Reserve binds in second price: max(90, 95) = 95.
src = "[price, info] = auction([80 100 90], 'second', 'Reserve', 95); "
assert num(src + "x = price;") == 95
# Reserve above all bids: no sale, winner 0, price 0.
src = "[price, info] = auction([80 100 90], 'second', 'Reserve', 110); "
assert num(src + "x = price;") == 0
assert num(src + "x = info.winner;") == 0
assert bool(val(src + "x = info.sold;", "x")[0, 0]) is False
# Tie at the top: lowest index wins, tie reported, second price = 100.
src = "[price, info] = auction([100 100 90], 'second'); "
assert num(src + "x = info.winner;") == 1
assert num(src + "x = price;") == 100
tied = val(src + "x = info.tiedBidders;", "x").ravel()
assert list(tied) == [1.0, 2.0]
# Winner surplus with true values: value 120, pays 90 -> 30.
src = ("[price, info] = auction([80 100 90], 'second', "
       "'Values', [85 120 95]); ")
assert num(src + "x = info.winnerSurplus;") == 30
# VCG: bids [10 0; 9 8].  Optimal assignment bidder1->item1 (10),
# bidder2->item2 (8), welfare 18.  Payment1: others without 1 get
# max(9,8)=9, others with 1 get 8, pays 1.  Payment2: others
# without 2 get 10, others with 2 get 10, pays 0.
src = "[price, info] = auction([10 0; 9 8], 'vcg'); "
assign = val(src + "x = info.assignment;", "x").ravel()
assert list(assign) == [1.0, 2.0]
payments = val(src + "x = info.payments;", "x").ravel()
assert list(payments) == [1.0, 0.0]
assert num(src + "x = info.totalWelfare;") == 18
assert num(src + "x = price;") == 1
# VCG contention: both want item 1 only, bids [10 0; 9 0]:
# bidder 1 wins item 1 and pays externality 9; bidder 2 unassigned.
src = "[price, info] = auction([10 0; 9 0], 'vcg'); "
assign = val(src + "x = info.assignment;", "x").ravel()
payments = val(src + "x = info.payments;", "x").ravel()
assert list(assign) == [1.0, 0.0]
assert list(payments) == [9.0, 0.0]
expect_error("[price, info] = auction([80 -5 90], 'second');")
expect_error("[price, info] = auction([80 100; 90 95], 'second');")
print("phase 544 auction: all tests passed")
