#!/usr/bin/env python3
"""Phase 874 tests: lazyarray/lazyOp/lazyEval.  sqrt then +10
on [1 4 9] is [11 12 13]; the chain defers (nOps grows,
original untouched) and evaluates in one pass."""
import math

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


env = run_source(
    "L = lazyarray([1 4 9]);"
    "L2 = lazyOp(L, 'sqrt');"
    "L3 = lazyOp(L2, 'add', 10);"
    "[Y, info] = lazyEval(L3);").env
assert [float(v) for v in env["Y"][0]] == [11, 12, 13]
info = env["info"].data[0][0]
assert float(info["nOps"][0, 0]) == 2
assert float(info["passes"][0, 0]) == 1
assert float(info["naivePasses"][0, 0]) == 2
assert float(info["opsApplied"][0, 0]) == 6
# Deferred state: original has no ops, chain grows, nothing ran.
assert float(env["L"].data[0][0]["nOps"][0, 0]) == 0
assert float(env["L2"].data[0][0]["nOps"][0, 0]) == 1
assert float(env["L3"].data[0][0]["evaluated"][0, 0]) == 0
assert float(env["L3"].data[0][0]["elements"][0, 0]) == 3
# No ops: identity.  Parametric pow and unary chain.
env = run_source("[Y, info] = lazyEval(lazyarray([2 3]));").env
assert [float(v) for v in env["Y"][0]] == [2, 3]
env = run_source(
    "[Y, info] = lazyEval(lazyOp(lazyOp("
    "lazyarray([0 1]), 'add', 1), 'pow', 3));").env
assert [float(v) for v in env["Y"][0]] == [1, 8]
env = run_source(
    "[Y, info] = lazyEval(lazyOp(lazyarray(0), 'sin'));").env
assert float(env["Y"][0, 0]) == math.sin(0)
# Matrix shape preserved.
env = run_source(
    "[Y, info] = lazyEval(lazyOp("
    "lazyarray([1 2; 3 4]), 'square'));").env
assert [[float(v) for v in r] for r in env["Y"]] == [[1, 4], [9, 16]]
expect_error("L = lazyOp(lazyarray([1]), 'frobnicate');")
expect_error("L = lazyOp(lazyarray([1]), 'add');")
expect_error("[Y, info] = lazyEval([1 2]);")
print("phase 874 lazyarray: all tests passed")
