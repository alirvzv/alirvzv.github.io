#!/usr/bin/env python3
"""Phase 839 tests: rocdiag.  Hand-counted Mann-Whitney pairs."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["auc"][0, 0].real), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Pos [0.9 0.8 0.4], neg [0.7 0.3 0.2]: wins 3+3+2 = 8 of 9.
auc, info = run("[auc, info] = rocdiag([0.9 0.8 0.4 0.7 0.3 0.2], "
                "[1 1 1 0 0 0], 0.1);")
assert abs(auc - 8 / 9) < 1e-12
# Youden: thr=0.8 gives sens 2/3, spec 1, J=2/3; thr=0.4 gives
# sens 1, spec 2/3, J=2/3 too -- tie broken by higher specificity.
assert abs(field(info, "threshold") - 0.8) < 1e-12
assert abs(field(info, "sensitivity") - 2 / 3) < 1e-12
assert field(info, "specificity") == 1
assert abs(field(info, "youdenJ") - 2 / 3) < 1e-12
# spec=1 -> PPV=1 whatever the prevalence.
assert field(info, "ppv") == 1
# NPV = 0.9 / (0.9 + (1/3)*0.1) = 0.9643.
assert abs(field(info, "npv") - 0.9 / (0.9 + 0.1 / 3)) < 1e-12
ci = info["aucCI"][0]
assert ci[0] < auc < ci[1] or ci[1] == 1

# Perfect separation and its mirror.
auc, info = run("[auc, info] = rocdiag([5 6 7 1 2 3], "
                "[1 1 1 0 0 0]);")
assert auc == 1 and field(info, "aucSE") == 0
assert field(info, "sensitivity") == 1
assert field(info, "specificity") == 1
auc, info = run("[auc, info] = rocdiag([1 2 3 5 6 7], "
                "[1 1 1 0 0 0]);")
assert auc == 0

# All ties: AUC = 0.5.
auc, info = run("[auc, info] = rocdiag([1 1 1 1], [1 1 0 0]);")
assert auc == 0.5

# PPV collapses at low prevalence even with sens=spec=0.9-ish:
# pos 9/10 above thr, neg 1/10 above -> sens .9 spec .9.
scores = "[10 10 10 10 10 10 10 10 10 0 10 0 0 0 0 0 0 0 0 0]"
labels = "[1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0]"
auc, info = run(f"[auc, info] = rocdiag({scores}, {labels}, "
                "0.01);")
assert abs(field(info, "sensitivity") - 0.9) < 1e-12
assert abs(field(info, "specificity") - 0.9) < 1e-12
# PPV = .9*.01/(.9*.01+.1*.99) = .009/.108 = 1/12.
assert abs(field(info, "ppv") - 1 / 12) < 1e-9

expect_error("[auc, info] = rocdiag([1 2 3], [1 1 1]);")
expect_error("[auc, info] = rocdiag([1 2 3], [1 0 2]);")
expect_error("[auc, info] = rocdiag([1 2], [1 0], 1.5);")
print("phase 839 rocdiag: all tests passed")
