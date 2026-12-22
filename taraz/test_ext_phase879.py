#!/usr/bin/env python3
"""Phase 879 tests: deadcode.  a=2, b=a+1, c=99, d=c*2, y=b*2
with output y keeps lines 1,2,5; c and d are dead even though
d uses c (nothing live uses d)."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    kept = [row[0] for row in env["kept"].data]
    return kept, env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


kept, info = run(
    "[kept, info] = deadcode({'a=2'; 'b=a+1'; 'c=99'; "
    "'d=c*2'; 'y=b*2'}, 'y');")
assert kept == ["a=2", "b=a+1", "y=b*2"]
assert field(info, "kept") == 3
assert field(info, "removed") == 2
assert [float(v) for v in info["keptLines"][0]] == [1, 2, 5]
assert [float(v) for v in info["removedLines"][0]] == [3, 4]
assert field(info, "total") == 5
# Two outputs keep both chains.
kept, info = run(
    "[kept, info] = deadcode({'a=2'; 'b=a+1'; 'c=99'; "
    "'y=b*2'}, {'y', 'c'});")
assert field(info, "removed") == 0
assert len(kept) == 4
# Side-effect statement is kept and makes its variable live.
kept, info = run(
    "[kept, info] = deadcode({'a=2'; 'disp(a)'; 'y=3'}, 'y');")
assert kept == ["a=2", "disp(a)", "y=3"]
# Assignment with a call is kept for its side effect.
kept, info = run(
    "[kept, info] = deadcode({'a=sqrt(4)'; 'y=3'}, 'y');")
assert field(info, "kept") == 2
# Redefinition: only the last definition feeding y is live.
kept, info = run(
    "[kept, info] = deadcode({'a=1'; 'a=2'; 'y=a'}, 'y');")
assert kept == ["a=2", "y=a"]
expect_error("[kept, info] = deadcode({}, 'y');")
expect_error("[kept, info] = deadcode({'a=1'}, 3);")
print("phase 879 deadcode: all tests passed")
