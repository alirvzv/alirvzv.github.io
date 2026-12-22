#!/usr/bin/env python3
"""Phase 947 tests: rbac + abac, hand-computed matrices.

Roles: 1=admin inherits 2=manager inherits 3=viewer.
Grants: manager -> perm1 (approve), viewer -> perm2 (read).
Users: u1 admin, u2 viewer only, u3 manager.
Effective perms: u1 [1 1], u2 [0 1], u3 [1 1].
SoD pair (1,3): only u1 effectively holds both, via inheritance.
"""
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


SETUP = ("U = [1 0 0; 0 0 1; 0 1 0]; "
         "H = [0 1 0; 0 0 1; 0 0 0]; "
         "G = [0 0; 1 0; 0 1]; ")
env = run(SETUP + "info = rbac('effective', U, H, G);")
info = struct(env, "info")
assert info["perms"].tolist() == [[1, 1], [0, 1], [1, 1]]
assert info["effectiveRoles"].tolist() == [[1, 1, 1],
                                            [0, 0, 1],
                                            [0, 1, 1]]
assert info["roleClosure"].tolist() == [[1, 1, 1],
                                         [0, 1, 1],
                                         [0, 0, 1]]
assert float(info["nUsers"][0, 0]) == 3
assert float(info["nPerms"][0, 0]) == 2

env = run(SETUP + "a = rbac('check', U, H, G, 1, 2); "
          "b = rbac('check', U, H, G, 2, 1); "
          "c = rbac('check', U, H, G, 3, 1);")
assert bool(env["a"][0, 0]) is True    # admin reads via chain
assert bool(env["b"][0, 0]) is False   # viewer cannot approve
assert bool(env["c"][0, 0]) is True

env = run(SETUP + "info = rbac('sod', U, H, [1 3; 2 3]);")
info = struct(env, "info")
# (1,3): u1 only.  (2,3): u1 (inherits both) and u3.
assert info["violations"].tolist() == [[1, 1, 3], [1, 2, 3],
                                        [3, 2, 3]]
assert float(info["count"][0, 0]) == 3
env = run(SETUP + "info = rbac('sod', U, H, [1 2]);")
assert struct(env, "info")["violations"].tolist() == [[1, 1, 2]]

expect_error("info = rbac('effective', [1 0], [0 1; 1 0], "
             "[1; 0]);")                       # hierarchy cycle
expect_error("info = rbac('effective', [2 0], [0 1; 0 0], "
             "[1; 0]);")                       # non-binary U
expect_error("info = rbac('effective', [1 0 0], [0 1; 0 0], "
             "[1; 0]);")                       # dimension clash
expect_error(SETUP + "ok = rbac('check', U, H, G, 4, 1);")
expect_error(SETUP + "info = rbac('sod', U, H, [2 2]);")

# ABAC: attrs = [clearance=3, hour=9, mfa=1]
# rule 1 Permit: clearance>=2 AND mfa==1  -> matches
# rule 2 Deny:   hour>17                  -> no
# rule 3 Deny:   clearance<5              -> matches
RULES = ("rules = [1 1 1 6 2; 1 1 3 1 1; 2 0 2 5 17; "
         "3 0 1 3 5]; attrs = [3 9 1]; ")
env = run(RULES + "info = abac('evaluate', attrs, rules);")
info = struct(env, "info")
assert info["decision"] == "Deny"          # deny-overrides
assert float(info["permit"][0, 0]) == 0
assert info["matchedRules"].tolist() == [[1, 3]]
env = run(RULES + "info = abac('evaluate', attrs, rules, "
          "'permit-overrides');")
assert struct(env, "info")["decision"] == "Permit"
env = run(RULES + "info = abac('evaluate', attrs, rules, "
          "'first-applicable');")
assert struct(env, "info")["decision"] == "Permit"
# First-applicable follows rule order in the matrix.
env = run("attrs = [3 9 1]; rules = [3 0 1 3 5; 1 1 1 6 2]; "
          "info = abac('evaluate', attrs, rules, "
          "'first-applicable');")
assert struct(env, "info")["decision"] == "Deny"
# No rule matches -> NotApplicable, permit 0.
env = run("attrs = [1 9 0]; rules = [1 1 1 6 2]; "
          "info = abac('evaluate', attrs, rules);")
info = struct(env, "info")
assert info["decision"] == "NotApplicable"
assert float(info["permit"][0, 0]) == 0
assert info["matchedRules"].size == 0
# Every operator, one rule each, attrs=[5]: ==5,~ =4,<6,<=5,>4,>=5
for op, val in ((1, 5), (2, 4), (3, 6), (4, 5), (5, 4), (6, 5)):
    env = run(f"info = abac('evaluate', [5], [1 1 1 {op} {val}]);")
    assert struct(env, "info")["decision"] == "Permit", op
for op, val in ((1, 4), (2, 5), (3, 5), (4, 4), (5, 5), (6, 6)):
    env = run(f"info = abac('evaluate', [5], [1 1 1 {op} {val}]);")
    assert struct(env, "info")["decision"] == "NotApplicable", op

expect_error("info = abac('evaluate', [5], [1 1 2 1 5]);")
expect_error("info = abac('evaluate', [5], [1 2 1 1 5]);")
expect_error("info = abac('evaluate', [5], [1 1 1 7 5]);")
expect_error("info = abac('evaluate', [5], [1 1 1 1 5; "
             "1 0 1 1 5]);")                   # mixed effect
expect_error("info = abac('evaluate', [5], [1 1 1 1 5], "
             "'majority');")
print("phase 947 rbac/abac: all tests passed")
