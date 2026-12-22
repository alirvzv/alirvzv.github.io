#!/usr/bin/env python3
"""Phase 914 tests: quotientfilter.  No false negatives; final
layout and metadata against an independent materialisation of
the runs; false-positive rate near 2^-rbits."""
import math
import random

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["found"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def row_of(arr):
    return [float(v) for v in arr[0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def fingerprint(key, qbits, rbits):
    h = (key * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    h >>= 64 - (qbits + rbits)
    return h >> rbits, h & ((1 << rbits) - 1)

found, info = run(
    "[found, info] = quotientfilter([10 20 30 40], [20 25 40], 6, 8);")
assert row_of(found)[0] == 1
assert row_of(found)[2] == 1
assert field(info, "capacity") == 64
assert field(info, "falsePositiveRate") == 2 ** -8
assert field(info, "nInserted") == 4
# Layout oracle: runs in quotient order, each sorted, placed at
# max(quotient, end of previous run); metadata from definitions.
# Data chosen so no cluster wraps past the table end.
qbits, rbits = 7, 6
rng = random.Random(12)
keys = [rng.randrange(0, 1000000) for _ in range(50)]
src = ("[found, info] = quotientfilter([%s], [%s], %d, %d);"
       % (" ".join(map(str, keys)), " ".join(map(str, keys)),
          qbits, rbits))
found, info = run(src)
assert row_of(found) == [1.0] * len(keys)  # no false negatives
runs = {}
for key in keys:
    fq, fr = fingerprint(key, qbits, rbits)
    runs.setdefault(fq, set()).add(fr)
n = 1 << qbits
exp_rem = [math.nan] * n
exp_occ = [0.0] * n
exp_cont = [0.0] * n
exp_shift = [0.0] * n
cursor = None
wraps = False
for fq in sorted(runs):
    exp_occ[fq] = 1.0
    start = fq if cursor is None else max(fq, cursor)
    if start + len(runs[fq]) > n:
        wraps = True
        break
    for i, fr in enumerate(sorted(runs[fq])):
        slot = start + i
        exp_rem[slot] = float(fr)
        exp_cont[slot] = 1.0 if i > 0 else 0.0
        exp_shift[slot] = 1.0 if slot != fq else 0.0
    cursor = start + len(runs[fq])
assert not wraps
got_rem = row_of(info["remainders"])
for got, exp in zip(got_rem, exp_rem):
    assert (math.isnan(got) and math.isnan(exp)) or got == exp
assert row_of(info["occupied"]) == exp_occ
assert row_of(info["continuation"]) == exp_cont
assert row_of(info["shifted"]) == exp_shift
assert field(info, "nInserted") == sum(len(v) for v in runs.values())
# Duplicates: same key twice inserts once.
found, info = run(
    "[found, info] = quotientfilter([7 7 7], [7], 6, 8);")
assert field(info, "nInserted") == 1
assert field(info, "nDuplicates") == 2
assert row_of(found) == [1]
# False-positive rate: rbits=4 -> about 1/16 of absent keys pass;
# deterministic key sets, generous band.
keys = list(range(100))
queries = list(range(100000, 104000))
src = ("[found, info] = quotientfilter([%s], [%s], 9, 4);"
       % (" ".join(map(str, keys)), " ".join(map(str, queries))))
found, info = run(src)
rate = sum(row_of(found)) / len(queries)
assert 0.02 < rate < 0.12, rate
expect_error(
    "[found, info] = quotientfilter([1 2 3 4 5], [1], 2, 8);")
expect_error(
    "[found, info] = quotientfilter([-1], [1], 6, 8);")
expect_error(
    "[found, info] = quotientfilter([1], [1], 1, 8);")
print("phase 914 quotientfilter: all tests passed")
