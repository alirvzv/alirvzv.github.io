#!/usr/bin/env python3
"""Phase 937 tests: ctlcheck.  Satisfying sets are hand-derived
on two small Kripke structures."""
from mr import run_source, EvalError

CHAIN = "[0 1 0; 0 0 1; 0 0 1]"          # 1->2->3->3
BRANCH = "[0 1 1; 0 1 0; 0 0 1]"         # 1->{2,3}, 2->2, 3->3


def run(src):
    env = run_source(src).env
    sat = [bool(v) for v in env["sat"].ravel()]
    return sat, env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def check(trans, labels, formula, expected):
    sat, info = run(
        f"[sat, info] = ctlcheck({trans}, {labels}, "
        f"'{formula}');")
    assert sat == expected, (formula, sat, expected)
    assert field(info, "satCount") == sum(expected)
    return info


# Chain, p1 only in state 3.
check(CHAIN, "[0; 0; 1]", "EF p1", [True, True, True])
check(CHAIN, "[0; 0; 1]", "AG (EF p1)", [True, True, True])
check(CHAIN, "[0; 0; 1]", "EG ~p1", [False, False, False])
check(CHAIN, "[0; 0; 1]", "EX p1", [False, True, True])
check(CHAIN, "[0; 0; 1]", "AX p1", [False, True, True])
check(CHAIN, "[0; 0; 1]", "AF p1", [True, True, True])
check(CHAIN, "[0; 0; 1]", "AG ~p1", [False, False, False])
check(CHAIN, "[0; 0; 1]", "E[~p1 U p1]", [True, True, True])
check(CHAIN, "[0; 0; 1]", "p1 -> AG p1",
      [True, True, True])
check(CHAIN, "[0; 0; 1]", "~p1 & EX ~p1",
      [True, False, False])

# Branch, p1 in state 3, p2 in state 2.
check(BRANCH, "[0 0; 0 1; 1 0]", "EF p1",
      [True, False, True])
check(BRANCH, "[0 0; 0 1; 1 0]", "AF p1",
      [False, False, True])
check(BRANCH, "[0 0; 0 1; 1 0]", "EG p2",
      [False, True, False])
check(BRANCH, "[0 0; 0 1; 1 0]", "AG (EF p1)",
      [False, False, True])
check(BRANCH, "[0 0; 0 1; 1 0]", "AX (p1 | p2)",
      [True, True, True])
check(BRANCH, "[0 0; 0 1; 1 0]", "EX p1 & EX p2",
      [True, False, False])
# A[~p1 U p2]: state 2 already p2; state 1 can go to 3 where
# p2 never comes; state 3 never reaches p2.
check(BRANCH, "[0 0; 0 1; 1 0]", "A[~p1 U p2]",
      [False, True, False])

# Named propositions.
sat, info = run(
    f"[sat, info] = ctlcheck({BRANCH}, [0 0; 0 1; 1 0], "
    "'EF crit', 'Props', {'safe', 'crit'});")
assert sat == [True, True, False]

# Witness path for EF from state 1 reaches p1 in state 3.
sat, info = run(
    f"[sat, info] = ctlcheck({CHAIN}, [0; 0; 1], 'EF p1', "
    "'Init', 1);")
assert info["witnessKind"] == "witness"
assert [float(v) for v in info["witnessPath"][0]] == [1, 2, 3]
# Counterexample path for AG ~p1 from state 1.
sat, info = run(
    f"[sat, info] = ctlcheck({CHAIN}, [0; 0; 1], 'AG ~p1', "
    "'Init', 1);")
assert info["witnessKind"] == "counterexample"
assert [float(v) for v in info["witnessPath"][0]] == [1, 2, 3]
# Lasso for EG p2 from state 2: the self-loop.
sat, info = run(
    f"[sat, info] = ctlcheck({BRANCH}, [0 0; 0 1; 1 0], "
    "'EG p2', 'Init', 2);")
assert info["witnessKind"] == "witness"
assert [float(v) for v in info["witnessPath"][0]] == [2, 2]
# Lasso counterexample for AF p1 from state 1 goes through 2.
sat, info = run(
    f"[sat, info] = ctlcheck({BRANCH}, [0 0; 0 1; 1 0], "
    "'AF p1', 'Init', 1);")
assert info["witnessKind"] == "counterexample"
path = [float(v) for v in info["witnessPath"][0]]
assert path[0] == 1 and path[-1] == 2 and path[-2] == 2

expect_error(
    "[sat, info] = ctlcheck([0 1; 0 0], [0; 1], 'EF p1');")
expect_error(
    f"[sat, info] = ctlcheck({CHAIN}, [0; 0; 1], 'EF p9');")
expect_error(
    f"[sat, info] = ctlcheck({CHAIN}, [0; 0; 1], 'E[p1 U');")
expect_error(
    f"[sat, info] = ctlcheck({CHAIN}, [0; 0], 'EF p1');")
print("phase 937 ctlcheck: all tests passed")
