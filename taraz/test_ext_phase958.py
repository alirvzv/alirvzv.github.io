#!/usr/bin/env python3
"""Phase 958 tests: migrationlint.  Hand-counted findings, lines
and score deductions (high 15, medium 8, low 3)."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["n"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def cells(info, name):
    return [row[0] for row in info[name].data]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Line 1 eval (high), line 2 str2num (medium), line 3 is a comment
# and must not trigger.  Score = 100 - 15 - 8 = 77.
n, info = run(
    "code = ['eval(x);' char(10) 'y = str2num(s);' char(10) "
    "'% eval(z)']; [n, info] = migrationlint(code);")
assert n == 2
assert cells(info, "rules") == ["eval", "str2num"]
assert [float(r[0]) for r in info["lines"]] == [1, 2]
assert cells(info, "severities") == ["high", "medium"]
assert field(info, "nHigh") == 1 and field(info, "nMedium") == 1
assert field(info, "score") == 77
# NaN equality and empty-char equality are both high.
n, info = run("[n, info] = migrationlint('if x == NaN; end');")
assert n == 1 and cells(info, "rules") == ["nan-compare"]
n, info = run("[n, info] = migrationlint('if x == ''''; end');")
assert n == 1 and cells(info, "rules") == ["empty-char-compare"]
# clear all (medium) plus legacy date (low): 100 - 8 - 3 = 89.
n, info = run(
    "[n, info] = migrationlint('clear all; t = datenum(2026,1,1);');")
assert n == 2 and field(info, "score") == 89
# Clean code: no findings, perfect score.
n, info = run("[n, info] = migrationlint('x = zeros(3); y = mean(x);');")
assert n == 0 and field(info, "score") == 100
expect_error("[n, info] = migrationlint('');")
expect_error("[n, info] = migrationlint(3);")
print("phase 958 migrationlint: all tests passed")
