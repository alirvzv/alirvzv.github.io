#!/usr/bin/env python3
"""Phase 949 tests: sandbox.  Hand-traced stack programs:
sum 1..10 by loop, factorial by loop, and every trap class
(fuel, syscall-denied, div-zero, memory, jump, underflow,
bad-opcode, stack-overflow)."""
from mr import run_source, EvalError


def run(src):
    return run_source(src).env


def struct(env, var):
    return env[var].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def prog(rows):
    return "[" + "; ".join(f"{op} {arg}" for op, arg in rows) + "]"


# 6*7 -> syscall 1 output, halt.  Steps: push,push,mul,sys,halt.
env = run(f"info = sandbox({prog([(1,6),(1,7),(4,0),(11,1),(14,0)])}"
          ", 100, 16, [1]);")
info = struct(env, "info")
assert info["status"] == "ok"
assert info["output"].tolist() == [[42]]
assert float(info["steps"][0, 0]) == 5
assert info["stack"].size == 0

# Sum 1..10: mem[1]=i, mem[2]=sum.
#  1: push 1; store1; push 0; store2
#  5: load1; push 11; lt; jz 16      (loop while i<11)
#  9: load2; load1; add; store2
# 13: load1; push 1; add; store1; jmp 5
# 18: load2; halt
rows = [(1, 1), (9, 1), (1, 0), (9, 2),
        (10, 1), (1, 11), (17, 0), (13, 18),
        (10, 2), (10, 1), (2, 0), (9, 2),
        (10, 1), (1, 1), (2, 0), (9, 1), (12, 5),
        (10, 2), (14, 0)]
env = run(f"info = sandbox({prog(rows)}, 10000, 16, []);")
info = struct(env, "info")
assert info["status"] == "ok"
assert info["stack"].tolist() == [[55]]
assert float(info["memoryUsed"][0, 0]) == 2

# Factorial 5 = 120: mem[1]=i (down), mem[2]=acc.
rows = [(1, 5), (9, 1), (1, 1), (9, 2),
        (10, 1), (13, 16),               # jz end when i==0
        (10, 2), (10, 1), (4, 0), (9, 2),
        (10, 1), (1, 1), (3, 0), (9, 1), (12, 5),
        (10, 2), (14, 0)]
env = run(f"info = sandbox({prog(rows)});")
info = struct(env, "info")
assert info["status"] == "ok"
assert info["stack"].tolist() == [[120]]

# Arithmetic semantics: sub/div/mod/neg/eq/swap/dup/drop.
rows = [(1, 10), (1, 3), (3, 0),          # 7
        (1, 2), (5, 0),                    # 3.5
        (6, 0), (1, 1), (2, 0),            # 3.5, 4.5
        (7, 0), (8, 0),                    # drop 3.5 -> [4.5]
        (16, 0),                           # -4.5
        (1, -4.5), (18, 0),                # eq -> 1
        (1, 17), (1, 5), (15, 0),          # 2
        (14, 0)]
env = run(f"info = sandbox({prog(rows)});")
assert struct(env, "info")["stack"].tolist() == [[1, 2]]

# Traps.
def trap(rows, extra=""):
    env = run(f"info = sandbox({prog(rows)}{extra});")
    info = struct(env, "info")
    assert info["status"] == "trap", rows
    return info["reason"], float(info["steps"][0, 0])


assert trap([(12, 1)], ", 50") == ("fuel", 50)     # infinite loop
assert trap([(1, 1), (11, 99)], ", 100, 16, [1]") == \
    ("syscall-denied", 2)
assert trap([(1, 1), (11, 1)]) == ("syscall-denied", 2)  # none allowed
assert trap([(1, 1), (1, 0), (5, 0)])[0] == "div-zero"
assert trap([(1, 1), (1, 0), (15, 0)])[0] == "div-zero"
assert trap([(1, 1), (9, 17)], ", 100, 16")[0] == "memory"
assert trap([(10, 0)])[0] == "memory"
assert trap([(12, 5)])[0] == "jump"
assert trap([(2, 0)])[0] == "stack-underflow"
assert trap([(99, 0)])[0] == "bad-opcode"
# Stack overflow at cap 1024: 2000 pushes, trap on push 1025.
rows = [(1, 1)] * 2000
reason, steps = trap(rows, ", 100000")
assert reason == "stack-overflow" and steps == 1025
# Output before a trap is preserved.
env = run(f"info = sandbox({prog([(1,7),(11,1),(1,1),(1,0),(5,0)])}"
          ", 100, 16, [1]);")
info = struct(env, "info")
assert info["output"].tolist() == [[7]]
assert info["reason"] == "div-zero"

expect_error("info = sandbox([1 2 3]);")
expect_error("info = sandbox([1.5 0]);")
expect_error("info = sandbox([1 0], 0);")
expect_error("info = sandbox('code');")
print("phase 949 sandbox: all tests passed")
