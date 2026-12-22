#!/usr/bin/env python3
"""Phase 881 tests: tailcall.  Hand values: 5! = 120,
fib(10) = 55, gcd(48,36) = 12, 2^10 = 1024, sum 1..100 =
5050, collatz(27) = 111 steps (well-known)."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["v"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


v, info = run("[v, info] = tailcall('factorial', 5);")
assert v == 120
assert field(info, "maxStack") == 1
assert field(info, "naiveDepth") == 6
assert field(info, "stackSaved") == 5
v, info = run("[v, info] = tailcall('factorial', 0);")
assert v == 1
v, info = run("[v, info] = tailcall('fibonacci', 10);")
assert v == 55
assert field(info, "iterations") == 10
v, info = run("[v, info] = tailcall('gcd', 48, 36);")
assert v == 12
v, info = run("[v, info] = tailcall('power', 2, 10);")
assert v == 1024
assert field(info, "iterations") == 10
v, info = run("[v, info] = tailcall('sum', 100);")
assert v == 5050
v, info = run("[v, info] = tailcall('collatz', 27);")
assert v == 111
assert field(info, "naiveDepth") == 112
# Deep case that would overflow a naive recursive stack.
v, info = run("[v, info] = tailcall('sum', 100000);")
assert v == 100000 * 100001 / 2
assert field(info, "maxStack") == 1
expect_error("[v, info] = tailcall('factorial', -1);")
expect_error("[v, info] = tailcall('frobnicate', 3);")
expect_error("[v, info] = tailcall('gcd', 0, 0);")
print("phase 881 tailcall: all tests passed")
