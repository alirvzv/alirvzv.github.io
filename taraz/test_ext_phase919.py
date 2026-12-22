#!/usr/bin/env python3
"""Phase 919 tests: hindleymilner.  Principal types known from
the standard HM examples; occurs check and mismatches error."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["type"], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


t, info = run("[type, info] = hindleymilner("
              "'let id = fun x -> x in id 3');")
assert t == "int"
assert float(info["nTypeVars"][0, 0]) == 0
t, _ = run("[type, info] = hindleymilner('fun x -> x');")
assert t == "'a -> 'a"
t, _ = run("[type, info] = hindleymilner('fun f -> fun x -> f x');")
assert t == "('a -> 'b) -> 'a -> 'b"
t, _ = run("[type, info] = hindleymilner("
           "'fun x -> fun y -> x');")
assert t == "'a -> 'b -> 'a"
# Let-generalization: id used at two types in one body.
t, _ = run("[type, info] = hindleymilner("
           "'let id = fun x -> x in if id true then id 1 else 2');")
assert t == "int"
# Without let, a lambda-bound variable is monomorphic: this
# composition forces f at int only.
t, _ = run("[type, info] = hindleymilner("
           "'fun f -> f 1 + f 2');")
assert t == "(int -> int) -> int"
t, _ = run("[type, info] = hindleymilner("
           "'let const = fun x -> fun y -> x in const 1 true');")
assert t == "int"
t, _ = run("[type, info] = hindleymilner('1 < 2');")
assert t == "bool"
t, _ = run("[type, info] = hindleymilner('fun x -> x == x');")
assert t == "'a -> bool"
# S combinator principal type.
t, _ = run("[type, info] = hindleymilner("
           "'fun f -> fun g -> fun x -> f x (g x)');")
assert t == "('a -> 'b -> 'c) -> ('a -> 'b) -> 'a -> 'c"
expect_error("[type, info] = hindleymilner('fun x -> x x');")
expect_error("[type, info] = hindleymilner('1 + true');")
expect_error("[type, info] = hindleymilner('if 1 then 2 else 3');")
expect_error("[type, info] = hindleymilner('y');")
expect_error("[type, info] = hindleymilner('fun x x');")
print("phase 919 hindleymilner: all tests passed")
