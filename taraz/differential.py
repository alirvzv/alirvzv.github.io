#!/usr/bin/env python3
"""Differential tests against recorded reference values (phase 136).

``reference_cases.json`` holds cases whose expected values were
computed by hand or taken from standard tables -- never by running
Taraz, which would make the comparison circular. Each case is a
Taraz program plus the variable to read afterwards; this runner
executes it and compares shape and values within the case
tolerance (exact for strings/logicals, ``"NaN"``/``"Inf"`` string
sentinels in the JSON match non-finite values).

    python3 differential.py            # all recorded cases
    python3 differential.py other.json # a different case file

Exit code 0 when every case matches, 1 with a per-case diff
otherwise, so a regression names the exact case that moved.
"""
import json
import math
import os
import sys

import numpy as np

from mr import run_source

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(_HERE, "reference_cases.json")


def load_cases(path=DEFAULT_PATH):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    cases = doc["cases"] if isinstance(doc, dict) else doc
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case id in reference file")
    return cases


def _as_nested(value):
    """Interpreter value -> plain nested lists/scalars for compare."""
    if isinstance(value, np.ndarray):
        if value.dtype == bool:
            return value.tolist()
        if np.iscomplexobj(value):
            if np.all(value.imag == 0):
                return value.real.tolist()
            return [[ [float(z.real), float(z.imag)] for z in row]
                    for row in np.atleast_2d(value)]
        return value.tolist()
    return value


def _scalar_match(got, expected, tol):
    if isinstance(expected, str):
        if expected == "NaN":
            return isinstance(got, float) and math.isnan(got)
        if expected in ("Inf", "-Inf"):
            return got == float(expected.replace("Inf", "inf"))
        return got == expected
    if isinstance(expected, bool):
        return got is expected or got == expected
    if isinstance(got, bool) or not isinstance(got, (int, float)):
        return False
    return abs(float(got) - float(expected)) <= tol


def compare(got, expected, tol=1e-9):
    """(ok, max_abs_diff) for nested lists/scalars of equal shape."""
    if isinstance(expected, list):
        if not isinstance(got, list) or len(got) != len(expected):
            return False, float("inf")
        ok, worst = True, 0.0
        for g, e in zip(got, expected):
            sub_ok, sub_diff = compare(g, e, tol)
            ok = ok and sub_ok
            worst = max(worst, sub_diff)
        return ok, worst
    if isinstance(got, list):
        # A 1x1 matrix [[x]] in the interpreter vs scalar x recorded
        if len(got) == 1 and isinstance(got[0], list) \
                and len(got[0]) == 1:
            return compare(got[0][0], expected, tol)
        return False, float("inf")
    if isinstance(expected, (int, float)) \
            and not isinstance(expected, bool) \
            and isinstance(got, (int, float)) \
            and not isinstance(got, bool):
        diff = abs(float(got) - float(expected))
        return diff <= tol, diff
    return _scalar_match(got, expected, tol), 0.0


def run_differential(path=DEFAULT_PATH, cases=None):
    """Run every case; return (passed_ids, failures).

    Each failure is a dict with id, source, expected, got and the
    largest absolute difference (inf on shape/type mismatch), or
    the error text when the program itself raised."""
    if cases is None:
        cases = load_cases(path)
    passed, failures = [], []
    for case in cases:
        tol = float(case.get("tol", 1e-9))
        try:
            env = run_source(case["source"]).env
            got = _as_nested(env[case["var"]])
        except Exception as e:  # reported, not hidden
            failures.append({"id": case["id"],
                             "source": case["source"],
                             "expected": case["expected"],
                             "got": f"{type(e).__name__}: {e}",
                             "max_diff": float("inf")})
            continue
        ok, diff = compare(got, case["expected"], tol)
        if ok:
            passed.append(case["id"])
        else:
            failures.append({"id": case["id"],
                             "source": case["source"],
                             "expected": case["expected"],
                             "got": got, "max_diff": diff})
    return passed, failures


def main(argv):
    path = argv[1] if len(argv) > 1 else DEFAULT_PATH
    passed, failures = run_differential(path)
    total = len(passed) + len(failures)
    print(f"differential: {len(passed)}/{total} reference cases match")
    for f in failures:
        print(f"DIFF {f['id']}: max_diff={f['max_diff']}\n"
              f"  source:   {f['source']}\n"
              f"  expected: {f['expected']}\n"
              f"  got:      {f['got']}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
