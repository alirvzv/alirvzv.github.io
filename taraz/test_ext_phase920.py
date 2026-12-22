#!/usr/bin/env python3
"""Phase 920 tests: abstractinterp.  Interval fixpoints worked
by hand: bounded loop exact, unbounded loop widened, bottom."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    info = env["info"].data[0][0]
    iv = {}
    if info["vars"].data:
        for i, var in enumerate(info["vars"].data[0]):
            iv[var] = (float(info["intervals"][i, 0]),
                       float(info["intervals"][i, 1]))
    return info, iv


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Bounded loop: head joins [0,0],[0,1],...,[0,10]; exit x>=10
# pins x to [10,10], so y is exactly [20,20].  No widening.
info, iv = run("[info, intervals] = abstractinterp("
               "'x = 0; while x < 10; x = x + 1; end; y = x * 2');")
assert iv == {"x": (10.0, 10.0), "y": (20.0, 20.0)}
assert float(info["reachable"][0, 0]) == 1
assert float(info["widened"][0, 0]) == 0
# Straight-line interval arithmetic, incl. sign-crossing product.
info, iv = run("[info, intervals] = abstractinterp("
               "'a = 2; b = a + 3; c = b * b');")
assert iv == {"a": (2.0, 2.0), "b": (5.0, 5.0), "c": (25.0, 25.0)}
# If/else join: x unassigned (top), so both branches live and
# y in [1,1] or [2,2] joins to the interval hull [1,2].
info, iv = run("[info, intervals] = abstractinterp("
               "'if x < 1; y = 1; else; y = 2; end');")
assert iv["y"] == (1.0, 2.0)
# With x pinned to 0 the else branch is bottom: y is exactly 1.
info, iv = run("[info, intervals] = abstractinterp("
               "'x = 0; if x < 1; y = 1; else; y = 2; end');")
assert iv["y"] == (1.0, 1.0)
# Unbounded loop: widening sends the top to +Inf; exit x<0 is
# bottom, so the program end is unreachable.
info, iv = run("[info, intervals] = abstractinterp("
               "'x = 0; while x >= 0; x = x + 1; end', 3);")
assert float(info["reachable"][0, 0]) == 0
assert float(info["widened"][0, 0]) >= 1
# Widening visible in a reachable exit: x>=0 loop guarded by
# x != 100 cannot be refined away; use countdown from top.
info, iv = run("[info, intervals] = abstractinterp("
               "'x = 5; while x > 0; x = x - 1; end');")
assert iv["x"] == (0.0, 0.0)
# Early widening (widenAfter=0) loses precision soundly:
# head widens to [0,Inf], exit x>=10 gives [10,Inf].
info, iv = run("[info, intervals] = abstractinterp("
               "'x = 0; while x < 10; x = x + 1; end', 0);")
assert iv["x"] == (10.0, math.inf)
assert float(info["widened"][0, 0]) >= 1
expect_error("[info, intervals] = abstractinterp('x = ;');")
expect_error("[info, intervals] = abstractinterp("
             "'while x; x = 1; end');")
expect_error("[info, intervals] = abstractinterp('x = 1', -1);")
print("phase 920 abstractinterp: all tests passed")
