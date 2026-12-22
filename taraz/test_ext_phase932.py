#!/usr/bin/env python3
"""Phase 932 tests: covfuzz.  Edge discovery and AFL hit-count
buckets are checked against hand-known coverage structure."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["corpus"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Four edges: first byte small / medium / large, and length > 1.
# From the single seed [0] the fuzzer must discover all four.
corpus, info = run(
    "[corpus, info] = covfuzz(@(b) [b(1) < 10, "
    "b(1) >= 10 && b(1) < 100, b(1) >= 100, numel(b) > 1], "
    "[0], 'Iters', 2000, 'Seed', 1);")
assert field(info, "coverageCount") == 4
assert [float(v) for v in info["coverage"][0]] == [1, 1, 1, 1]
assert field(info, "corpusSize") >= 4
assert field(info, "nCrashes") == 0
# Every corpus entry is a valid byte vector, and the corpus
# really does witness each edge (independent recheck).
entries = [[float(v) for v in row[0][0]] for row in corpus.data]
assert len(entries) == int(field(info, "corpusSize"))
for e in entries:
    assert 1 <= len(e) <= 64
    assert all(v == int(v) and 0 <= v <= 255 for v in e)
assert any(e[0] < 10 for e in entries)
assert any(10 <= e[0] < 100 for e in entries)
assert any(e[0] >= 100 for e in entries)
assert any(len(e) > 1 for e in entries)
disc = [float(v) for v in info["discoveries"][0]]
assert disc[0] == 0 and disc == sorted(disc)

# Hit-count buckets: one edge whose count is the first byte.
# Buckets 1, 2, 3, 4-7, 8-15, 16-31, 32-63, 64+ give exactly
# eight corpus entries, one per bucket.
corpus, info = run(
    "[corpus, info] = covfuzz(@(b) b(1), [1], "
    "'Iters', 2000, 'Seed', 1);")
assert field(info, "coverageCount") == 1
assert field(info, "corpusSize") == 8
assert float(info["coverage"][0, 0]) >= 64

# Crashes are recorded apart from the corpus: seed [3 0] makes
# b(b(1)) = b(3) throw, seed [1 0] runs.
corpus, info = run(
    "[corpus, info] = covfuzz(@(b) [b(1) == 65, b(b(1))], "
    "[3 0; 1 0], 'Iters', 200, 'Seed', 1);")
assert field(info, "nCrashes") >= 1
crashes = [[float(v) for v in row[0][0]]
           for row in info["crashes"].data]
assert [3.0, 0.0] in crashes
entries = [[float(v) for v in row[0][0]] for row in corpus.data]
assert [3.0, 0.0] not in entries

# Determinism: same seed, same corpus.
src = ("[corpus, info] = covfuzz(@(b) [b(1) < 10, "
       "b(1) >= 100], [0], 'Iters', 500, 'Seed', 7);")
c1, i1 = run(src)
c2, i2 = run(src)
e1 = [[float(v) for v in row[0][0]] for row in c1.data]
e2 = [[float(v) for v in row[0][0]] for row in c2.data]
assert e1 == e2
assert field(i1, "coverageCount") == field(i2, "coverageCount")

expect_error("[corpus, info] = covfuzz(@(b) [1], [300]);")
expect_error("[corpus, info] = covfuzz(@(b) [1], [1.5]);")
expect_error("[corpus, info] = covfuzz(3, [1]);")
expect_error(
    "[corpus, info] = covfuzz(@(b) b(5), [1 2], 'Iters', 10);")
print("phase 932 covfuzz: all tests passed")
