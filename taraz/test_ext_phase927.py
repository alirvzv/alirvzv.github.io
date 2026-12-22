#!/usr/bin/env python3
"""Phase 927 tests: bytecodevm.  Arithmetic, a loop summing
1..5 with hand-counted steps, PRINT, and error cases."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    stack = [float(v) for v in env["stack"][0]] \
        if env["stack"].size else []
    return stack, env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


stack, info = run("[stack, info] = bytecodevm("
                  "'PUSH 3; PUSH 4; ADD; PUSH 5; MUL');")
assert stack == [35]
assert float(info["steps"][0, 0]) == 5
# SUB order, SWAP, DUP, MOD, comparisons.
stack, _ = run("[stack, info] = bytecodevm('PUSH 10; PUSH 3; SUB');")
assert stack == [7]
stack, _ = run("[stack, info] = bytecodevm("
               "'PUSH 10; PUSH 3; SWAP; SUB');")
assert stack == [-7]
stack, _ = run("[stack, info] = bytecodevm('PUSH 6; DUP; MUL');")
assert stack == [36]
stack, _ = run("[stack, info] = bytecodevm('PUSH 17; PUSH 5; MOD');")
assert stack == [2]
stack, _ = run("[stack, info] = bytecodevm('PUSH 3; PUSH 4; LT');")
assert stack == [1]
# PRINT pops into output; HALT stops early.
stack, info = run("[stack, info] = bytecodevm("
                  "'PUSH 1; PRINT; PUSH 2; PRINT; PUSH 3; HALT; "
                  "PUSH 99');")
assert stack == [3]
assert [float(v) for v in info["output"][0]] == [1, 2]
# Sum 1..5: slot1 sum, slot2 i.  18 instructions; steps:
# 4 init + 5 iterations x (4 test + 9 body) + 4 final test
# + 1 load = 74.
prog = ("PUSH 0; STORE 1; PUSH 1; STORE 2; "
        "LOAD 2; PUSH 6; LT; JZ 18; "
        "LOAD 1; LOAD 2; ADD; STORE 1; "
        "LOAD 2; PUSH 1; ADD; STORE 2; JMP 5; LOAD 1")
stack, info = run(f"[stack, info] = bytecodevm('{prog}');")
assert stack == [15]
assert float(info["steps"][0, 0]) == 74
assert float(info["nInstructions"][0, 0]) == 18
# Factorial 5 via loop: slot1 acc=1, slot2 i=5;
# while i>1: acc*=i; i-=1.  Result 120.
prog = ("PUSH 1; STORE 1; PUSH 5; STORE 2; "
        "LOAD 2; PUSH 1; GT; JZ 18; "
        "LOAD 1; LOAD 2; MUL; STORE 1; "
        "LOAD 2; PUSH 1; SUB; STORE 2; JMP 5; LOAD 1")
stack, _ = run(f"[stack, info] = bytecodevm('{prog}');")
assert stack == [120]
expect_error("[stack, info] = bytecodevm('ADD');")
expect_error("[stack, info] = bytecodevm('PUSH 1; PUSH 0; DIV');")
expect_error("[stack, info] = bytecodevm('LOAD 7');")
expect_error("[stack, info] = bytecodevm('JMP 1', 10);")
expect_error("[stack, info] = bytecodevm('FLY 3');")
expect_error("[stack, info] = bytecodevm('JMP 9');")
print("phase 927 bytecodevm: all tests passed")
