#!/usr/bin/env python3
"""Phase 929 tests: dfaminimize.  Equivalent-state merge,
already-minimal DFA, sink completion, unreachable removal,
and language preservation checked by simulation here."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    trans = [[float(v) for v in r] for r in env["trans2"]]
    return trans, env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def accepts(trans, accept, word):
    state = 1
    for sym in word:
        state = int(trans[state - 1][sym])
        if state == 0:
            return False
    return accept[state - 1] == 1


# States 2 and 3 are both accepting sinks: merged.
trans, info = run("[trans2, info] = dfaminimize("
                  "[2 3;2 2;3 3], [0 1 1]);")
assert trans == [[2, 2], [2, 2]]
assert [float(v) for v in info["accept"][0]] == [0, 1]
assert [float(v) for v in info["mapping"][0]] == [1, 2, 2]
assert float(info["nMinimized"][0, 0]) == 2
# Ends-with-a over {a,b}: already minimal, unchanged.
trans, info = run("[trans2, info] = dfaminimize("
                  "[2 1;2 1], [0 1]);")
assert trans == [[2, 1], [2, 1]]
assert float(info["nMinimized"][0, 0]) == 2
assert float(info["sinkAdded"][0, 0]) == 0
# Missing transitions completed by a sink: 1-a->2, 2-a->2,
# b missing everywhere.  All three blocks distinct.
trans, info = run("[trans2, info] = dfaminimize("
                  "[2 0;2 0], [0 1]);")
assert float(info["sinkAdded"][0, 0]) == 1
assert trans == [[2, 3], [2, 3], [3, 3]]
assert [float(v) for v in info["accept"][0]] == [0, 1, 0]
# Unreachable state 3 dropped, mapping 0.
trans, info = run("[trans2, info] = dfaminimize("
                  "[2 1;2 1;3 3], [0 1 1]);")
assert float(info["nReachable"][0, 0]) == 2
assert [float(v) for v in info["mapping"][0]] == [1, 2, 0]
# Language preservation on a redundant DFA for "even number
# of a's" with duplicated states: 1,3 even (accept), 2,4 odd.
# a: 1->2,2->3,3->4,4->1 ; b: self loops with 1<->3, 2<->4
# swaps to make duplicates reachable yet equivalent.
orig = [[2, 3], [3, 4], [4, 1], [1, 2]]
trans, info = run("[trans2, info] = dfaminimize("
                  "[2 3;3 4;4 1;1 2], [1 0 1 0]);")
assert float(info["nMinimized"][0, 0]) == 2
accept2 = [float(v) for v in info["accept"][0]]
for length in range(7):
    for bits in range(2 ** length):
        word = [(bits >> i) & 1 for i in range(length)]
        assert accepts(orig, [1, 0, 1, 0], word) == \
            accepts(trans, accept2, word), word
# All-accept single block.
trans, info = run("[trans2, info] = dfaminimize("
                  "[2 1;1 2], [1 1]);")
assert trans == [[1, 1]]
expect_error("[trans2, info] = dfaminimize([3 1;1 2], [0 1]);")
expect_error("[trans2, info] = dfaminimize([2 1;1 2], [0 1 0]);")
expect_error("[trans2, info] = dfaminimize([2 1;1 2], [0 2]);")
print("phase 929 dfaminimize: all tests passed")
