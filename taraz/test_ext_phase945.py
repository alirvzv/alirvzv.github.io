#!/usr/bin/env python3
"""Phase 945 tests: branchcov.  Coverage fractions and MC/DC
verdicts are hand-derived."""
from mr import run_source, EvalError

IF_PROG = "{'if x1 > 0', 'y = 1', 'else', 'y = -1', 'end'}"
AND_PROG = ("{'if x1 > 0 && x2 > 0', 'y = 1', 'else', "
            "'y = 0', 'end'}")


def run(src):
    env = run_source(src).env
    return float(env["cov"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Both branches taken: full branch and line coverage.
cov, info = run(
    f"[cov, info] = branchcov({IF_PROG}, [1; -1]);")
assert cov == 1
assert field(info, "lineCoverage") == 1
assert row(info, "sites") == [1]
assert row(info, "trueCounts") == [1]
assert row(info, "falseCounts") == [1]
assert info["uncoveredBranches"].data[0] == []
assert row(info, "lineCounts") == [2, 1, 0, 1, 0]

# One side only: half branch coverage, named uncovered branch.
cov, info = run(f"[cov, info] = branchcov({IF_PROG}, [1]);")
assert cov == 0.5
assert info["uncoveredBranches"].data[0] == ["line 1: false"]
assert abs(field(info, "lineCoverage") - 2 / 3) < 1e-12

# While loop: 3 iterations for x1=3, none for x1=0.
cov, info = run(
    "[cov, info] = branchcov({'i = 0', 'while i < x1', "
    "'i = i + 1', 'end', 'y = i'}, [3; 0]);")
assert cov == 1
assert row(info, "trueCounts") == [3]
assert row(info, "falseCounts") == [2]
assert row(info, "lineCounts") == [2, 5, 3, 0, 2]
assert field(info, "lineCoverage") == 1

# MC/DC full: (T,T), (F,T), (T,F) show each condition's
# independent effect on x1>0 && x2>0.
cov, info = run(
    f"[cov, info] = branchcov({AND_PROG}, [1 1; -1 1; 1 -1]);")
assert cov == 1
assert field(info, "mcdcCoverage") == 1
assert row(info, "mcdcPerSite") == [1]

# Branch coverage full but MC/DC zero: (T,T) and (F,F) differ
# in both conditions, so neither independence is shown.
cov, info = run(
    f"[cov, info] = branchcov({AND_PROG}, [1 1; -1 -1]);")
assert cov == 1
assert field(info, "mcdcCoverage") == 0

# Nested decisions: two sites.
cov, info = run(
    "[cov, info] = branchcov({'if x1 > 0', 'if x1 > 10', "
    "'y = 2', 'else', 'y = 1', 'end', 'else', 'y = 0', "
    "'end'}, [20; 5; -1]);")
assert cov == 1
assert row(info, "sites") == [1, 2]
assert row(info, "trueCounts") == [2, 1]
assert row(info, "falseCounts") == [1, 1]

# Assert failures are counted, execution continues.
cov, info = run(
    "[cov, info] = branchcov({'y = x1 * 2', 'assert y > 0'}, "
    "[1; -1; 2]);")
assert field(info, "assertFailures") == 1
assert cov == 1

# Named inputs.
cov, info = run(
    "[cov, info] = branchcov({'if temp > 100', 'y = 1', "
    "'else', 'y = 0', 'end'}, [50; 150], "
    "'Inputs', {'temp'});")
assert cov == 1

expect_error(
    "[cov, info] = branchcov({'if x1 > 0', 'y = 1'}, [1]);")
expect_error(
    "[cov, info] = branchcov({'y = z + 1'}, [1]);")
expect_error("[cov, info] = branchcov('y = 1', [1]);")
print("phase 945 branchcov: all tests passed")
