#!/usr/bin/env python3
"""Phase 896 tests: pubsubbroker.  Hand-matched wildcard and
exact subscriptions."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["log"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Subscriptions: 1 gets sports.*, 2 gets sports.football,
# 1 gets news, 3 gets everything.
log, info = run(
    "[log, info] = pubsubbroker({'1:sports.*', "
    "'2:sports.football', '1:news', '3:*'}, "
    "{'sports.football:10', 'news:5', 'weather:1'});")
rows = [[float(v) for v in r] for r in log]
assert rows == [[1, 1, 10], [1, 2, 10], [1, 3, 10],
                [2, 1, 5], [2, 3, 5], [3, 3, 1]]
assert float(info["deliveries"][0, 0]) == 6
assert row(info, "subscribers") == [1, 2, 3]
assert row(info, "perSubscriber") == [2, 1, 3]
assert info["undelivered"].shape == (1, 0)
# 'sports.*' does not match bare 'sports': message undelivered.
log, info = run(
    "[log, info] = pubsubbroker({'1:sports.*'}, {'sports:3'});")
assert log.shape == (0, 3)
assert row(info, "undelivered") == [1]
assert row(info, "perSubscriber") == [0]
# Duplicate match through two patterns delivers once.
log, info = run(
    "[log, info] = pubsubbroker({'1:*', '1:news'}, {'news:5'});")
assert [[float(v) for v in r] for r in log] == [[1, 1, 5]]
assert float(info["duplicatesIgnored"][0, 0]) == 1
# Subscriber order in the log is numeric, not subscription order.
log, info = run(
    "[log, info] = pubsubbroker({'9:x', '2:x'}, {'x:1'});")
assert [[float(v) for v in r] for r in log] == [[1, 2, 1],
                                                [1, 9, 1]]
expect_error("[log, info] = pubsubbroker({'x'}, {'news:5'});")
expect_error("[log, info] = pubsubbroker({'1:news'}, {'news'});")
expect_error("[log, info] = pubsubbroker({'0:news'}, {'news:5'});")
print("phase 896 pubsubbroker: all tests passed")
