#!/usr/bin/env python3
"""Phase 934 tests: muttest.  Mutant sets and scores are
hand-enumerated."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["score"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def cell_row(info, name):
    return list(info[name].data[0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# x(1) + x(2) on two tests: mutants are x(1)-x(2) (AOR) and the
# two index shifts x(2)+x(2), x(1)+x(2)->x(1)+x(2) is identity
# for the second (x(2) has no shift at dim 2).  Wait: x(1) shifts
# to x(2) giving x(2)+x(2) = 4 and 8, both wrong.  All killed.
score, info = run(
    "[score, info] = muttest('x(1) + x(2)', [1 2; 3 4], [3; 7]);")
assert score == 1
assert field(info, "nMutants") == 2
assert field(info, "nKilled") == 2
assert field(info, "nSurvived") == 0
assert cell_row(info, "survivors") == []
assert [float(v) for v in info["originalOut"].ravel()] == [3, 7]

# x(1)*2 with the single test x=0: mutants x(1)/2, x(1)*3,
# x(1)*1 all give 0 -- the classic weak test, score 0.
score, info = run(
    "[score, info] = muttest('x(1) * 2', [0], [0]);")
assert score == 0
assert field(info, "nMutants") == 3
assert field(info, "nSurvived") == 3
assert len(cell_row(info, "survivors")) == 3

# Adding x=3 kills all three.
score, info = run(
    "[score, info] = muttest('x(1) * 2', [0; 3], [0; 6]);")
assert score == 1 and field(info, "nKilled") == 3
km = [[float(v) for v in row] for row in info["killMatrix"]]
assert km == [[0, 1], [0, 1], [0, 1]]

# Relational mutant x(1) <= 10 survives tests {5, 15} but dies
# once the boundary test x=10 is added.  Constant mutants
# x(1) < 11 and x(1) < 9 die on {5, 15}?  15<11 false, 5<11
# true: same as oracle on both, so they survive too; with 10
# added, x(1)<11 gives 1 at x=10 (killed) and x(1)<9 still
# matches {5:1, 15:0, 10:0} (survivor).
score, info = run(
    "[score, info] = muttest('x(1) < 10', [5; 15], [1; 0]);")
assert field(info, "nMutants") == 3
assert score == 0
score, info = run(
    "[score, info] = muttest('x(1) < 10', [5; 15; 10], "
    "[1; 0; 0]);")
assert field(info, "nKilled") == 2
assert abs(score - 2 / 3) < 1e-12
assert cell_row(info, "survivors") == ["(x(1) < 9)"]

# Help example: every mutant of x(1) + x(2)*2 dies on the suite.
score, info = run(
    "[score, info] = muttest('x(1) + x(2) * 2', "
    "[1 2; 3 4], [5; 11]);")
assert score == 1
# AOR(+), AOR(*), CONST x2, INDEX x(1)->x(2): 5 mutants.
assert field(info, "nMutants") == 5
ops = cell_row(info, "operators")
assert ops.count("AOR") == 2 and ops.count("CONST") == 2
assert ops.count("INDEX") == 1

# No possible mutation: score is NaN, counts zero.
score, info = run("[score, info] = muttest('x(1)', [3], [3]);")
assert math.isnan(score)
assert field(info, "nMutants") == 0

# The original must pass its own suite.
expect_error(
    "[score, info] = muttest('x(1) + 1', [1; 2], [2; 99]);")
expect_error(
    "[score, info] = muttest('y(1) + 1', [1], [2]);")
expect_error(
    "[score, info] = muttest('x(1) +', [1], [2]);")
expect_error(
    "[score, info] = muttest('x(1)', [1; 2], [1]);")
print("phase 934 muttest: all tests passed")
