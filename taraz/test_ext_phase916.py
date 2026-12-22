#!/usr/bin/env python3
"""Phase 916 tests: lexgen.  Longest match, tie order, SKIP,
positions and errors, all hand-checked."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["n"], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


n, info = run("[n, info] = lexgen("
              "'NUM:[0-9]+;ID:[a-z]+;OP:[-+]', 'abc 12 + x');")
assert float(n[0, 0]) == 4
assert info["kinds"].data[0] == ["ID", "NUM", "OP", "ID"]
assert info["lexemes"].data[0] == ["abc", "12", "+", "x"]
assert [float(v) for v in info["starts"][0]] == [1, 5, 8, 10]
assert [float(v) for v in info["ends"][0]] == [3, 6, 8, 10]
assert float(info["skippedWhitespace"][0, 0]) == 3
# Longest match beats rule order: '==' over '=' even listed later.
n, info = run("[n, info] = lexgen('EQ:=;EQEQ:==;ID:[a-z]+', 'a==b');")
assert info["kinds"].data[0] == ["ID", "EQEQ", "ID"]
# Tie goes to the earlier rule: keyword before identifier.
n, info = run("[n, info] = lexgen('IF:if;ID:[a-z]+', 'if ifx');")
assert info["kinds"].data[0] == ["IF", "ID"]
assert info["lexemes"].data[0] == ["if", "ifx"]
# SKIP discards comments; float before int by longest match.
n, info = run("[n, info] = lexgen("
              "'SKIP:#[^\\n]*;FLOAT:[0-9]+\\.[0-9]+;NUM:[0-9]+', "
              "'3.5 # note');")
assert info["kinds"].data[0] == ["FLOAT"]
assert float(info["discarded"][0, 0]) == 1
# Empty text: zero tokens.
n, info = run("[n, info] = lexgen('ID:[a-z]+', '   ');")
assert float(n[0, 0]) == 0
assert float(info["skippedWhitespace"][0, 0]) == 3
expect_error("[n, info] = lexgen('ID:[a-z]+', 'ab1');")
expect_error("[n, info] = lexgen('ID:[a-z]*', 'ab');")
expect_error("[n, info] = lexgen('ID[a-z]+', 'ab');")
expect_error("[n, info] = lexgen('ID:[a-z]+;ID:[0-9]+', 'ab');")
expect_error("[n, info] = lexgen('ID:([a-z]+', 'ab');")
print("phase 916 lexgen: all tests passed")
