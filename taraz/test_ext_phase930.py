#!/usr/bin/env python3
"""Phase 930 tests: lrparse.  The classic expression grammar
(12 LR(0) states, no SLR conflicts), ambiguous grammar
conflict, epsilon production, and syntax errors."""
from mr import run_source, EvalError

EXPR = ("{'E -> E + T','E -> T','T -> T * F','T -> F',"
        "'F -> ( E )','F -> id'}")


def run(grammar, tokens):
    env = run_source(
        f"[accepted, info] = lrparse({grammar}, '{tokens}');").env
    return float(env["accepted"][0, 0]), env["info"].data[0][0]


def expect_error(grammar, tokens):
    try:
        run_source(f"[accepted, info] = lrparse({grammar}, "
                   f"'{tokens}');")
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {tokens}")


acc, info = run(EXPR, "id + id * id")
assert acc == 1
# Dragon-book grammar: 12 LR(0) item sets, SLR conflict-free.
assert float(info["nStates"][0, 0]) == 12
assert float(info["nConflicts"][0, 0]) == 0
assert float(info["nShifts"][0, 0]) == 5
reductions = info["reductions"].data[0]
# * binds tighter: T -> T * F reduces before E -> E + T.
assert reductions.index("T -> T * F") < \
    reductions.index("E -> E + T")
assert reductions[-1] == "E -> E + T"
acc, info = run(EXPR, "( id + id ) * id")
assert acc == 1
acc, info = run(EXPR, "id")
assert acc == 1
assert info["reductions"].data[0] == \
    ["F -> id", "T -> F", "E -> T"]
# Ambiguous grammar: shift/reduce conflict, still parses
# (shift preferred, so + associates to the right in reductions:
# the second E -> E + E reduces first).
acc, info = run("{'E -> E + E','E -> id'}", "id + id + id")
assert acc == 1
assert float(info["nConflicts"][0, 0]) >= 1
# Epsilon production: S -> A b, A -> a A | eps accepts b, aab.
acc, info = run("{'S -> A b','A -> a A','A -> eps'}", "b")
assert acc == 1
acc, info = run("{'S -> A b','A -> a A','A -> eps'}", "a a b")
assert acc == 1
# Text grammar form with ';' separators.
acc, info = run("'S -> a S b; S -> a b'", "a a b b")
assert acc == 1
expect_error(EXPR, "id + * id")
expect_error(EXPR, "id id")
expect_error(EXPR, "id +")
expect_error("{'E E + T'}", "id")
expect_error(EXPR, "id + num")
print("phase 930 lrparse: all tests passed")
