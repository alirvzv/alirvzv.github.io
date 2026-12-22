#!/usr/bin/env python3
"""Phase 936 tests: satsolve.  Verdicts checked against brute
force on small random CNFs and the pigeonhole principle."""
import itertools
import random

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return bool(env["sat"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def matrix_literal(clauses):
    width = max((len(c) for c in clauses), default=1)
    rows = []
    for c in clauses:
        padded = list(c) + [0] * (width - len(c))
        rows.append(" ".join(str(v) for v in padded))
    return "[" + "; ".join(rows) + "]"


def check_assignment(clauses, info):
    signed = [float(v) for v in info["assignment"][0]]
    truth = {i + 1: v > 0 for i, v in enumerate(signed)}
    for clause in clauses:
        assert any(truth[abs(l)] == (l > 0) for l in clause), \
            clause
    return signed


# (x1|x2) & (~x1|x2) & (x1|~x2): only x1 = x2 = true works.
sat, info = run("[sat, info] = satsolve([1 2; -1 2; 1 -2]);")
assert sat and field(info, "sat") == 1
assert [float(v) for v in info["assignment"][0]] == [1, 2]
assert field(info, "nVars") == 2
assert field(info, "nClauses") == 3

# Direct contradiction and empty clause are UNSAT.
sat, info = run("[sat, info] = satsolve([1; -1]);")
assert not sat and info["assignment"].size == 0
sat, info = run("[sat, info] = satsolve({[1 2], []});")
assert not sat
# Tautology and empty formula are SAT.
sat, info = run("[sat, info] = satsolve([1 -1]);")
assert sat
sat, info = run("[sat, info] = satsolve([]);")
assert sat and field(info, "nVars") == 0
# Cell input and declared extra variables.
sat, info = run(
    "[sat, info] = satsolve({[1], [-1 2]}, 'NVars', 3);")
assert sat and field(info, "nVars") == 3
assert [float(v) for v in info["assignment"][0]][:2] == [1, 2]

# Pigeonhole: 5 pigeons, 4 holes is UNSAT; 4 into 4 is SAT.
def php(pigeons, holes):
    def v(p, h):
        return p * holes + h + 1
    clauses = [[v(p, h) for h in range(holes)]
               for p in range(pigeons)]
    for h in range(holes):
        for p in range(pigeons):
            for q in range(p + 1, pigeons):
                clauses.append([-v(p, h), -v(q, h)])
    return clauses


clauses = php(5, 4)
sat, info = run(
    f"[sat, info] = satsolve({matrix_literal(clauses)});")
assert not sat
assert field(info, "conflicts") > 0
assert field(info, "learnedClauses") > 0
clauses = php(4, 4)
sat, info = run(
    f"[sat, info] = satsolve({matrix_literal(clauses)});")
assert sat
check_assignment(clauses, info)

# Brute-force agreement on small random CNFs (fixed seed).
rng = random.Random(42)
for trial in range(40):
    n = rng.randint(1, 8)
    clauses = []
    for _ in range(rng.randint(0, 25)):
        k = min(rng.randint(1, 3), n)
        vs = rng.sample(range(1, n + 1), k)
        clauses.append([v if rng.random() < 0.5 else -v
                        for v in vs])
    if not clauses:
        continue
    sat, info = run(
        f"[sat, info] = satsolve({matrix_literal(clauses)}, "
        f"'NVars', {n});")
    brute = any(
        all(any(assign[abs(l) - 1] == (l > 0) for l in c)
            for c in clauses)
        for assign in itertools.product([False, True],
                                        repeat=n))
    assert sat == brute, (clauses, sat, brute)
    if sat:
        check_assignment(clauses, info)

expect_error("[sat, info] = satsolve([1.5 2]);")
expect_error("[sat, info] = satsolve([1 2], 'NVars', 1);")
expect_error("[sat, info] = satsolve('x');")
print("phase 936 satsolve: all tests passed")
