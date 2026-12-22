#!/usr/bin/env python3
"""Phase 633 tests: word2vec skip-gram + queries."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

CORPUS = ("{'king rules the land', 'queen rules the land', "
          "'king wears a crown', 'queen wears a crown', "
          "'man walks home', 'woman walks home', "
          "'man works hard', 'woman works hard', "
          "'cat sleeps all day', 'dog sleeps all day'}")
src = (f"[model, vocab, info] = word2vec({CORPUS}, 'Dim', 20, "
       "'Epochs', 60, 'Window', 3); ")
# 19 distinct words in the corpus, 36 tokens, 10 sentences.
assert num(src + "x = model.vocabSize;") == 19
assert num(src + "x = model.dim;") == 20
assert num(src + "x = info.tokenCount;") == 36
assert val(src + "x = model.vectors;", "x").shape == (19, 20)
# Loss decreases over training.
hist = val(src + "x = info.lossHistory;", "x")[0]
assert hist[-1] < hist[0]
# Shared contexts pull king/queen together, far from cat.
assert num(src + "x = word2vec(model, 'similarity', 'king', "
           "'queen');") > 0.1
assert num(src + "x = word2vec(model, 'similarity', 'king', "
           "'queen');") > num(src + "x = word2vec(model, "
                              "'similarity', 'king', 'cat');")
# Self-similarity is 1; nearest neighbour of king is queen.
assert abs(num(src + "x = word2vec(model, 'similarity', 'king', "
               "'king');") - 1) < 1e-9
nb = val(src + "[nb, sc] = word2vec(model, 'similar', 'king', 3);",
         "nb").flat_column_major()
assert nb[0] == "queen" and len(nb) == 3
scores = val(src + "[nb, sc] = word2vec(model, 'similar', 'king', 3);",
             "sc")[0]
assert scores[0] >= scores[1] >= scores[2]
# Analogy returns five candidates, none of them the inputs.
ana = val(src + "[nb, sc] = word2vec(model, 'analogy', 'king', "
          "'man', 'woman');", "nb").flat_column_major()
assert len(ana) == 5
assert not ({"king", "man", "woman"} & set(ana))
# Deterministic under the fixed seed.
a = val(src + "x = model.vectors;", "x")
b = val(src + "x = model.vectors;", "x")
assert (a == b).all()
expect_error("[m, v] = word2vec({'only one'});")
expect_error("[m, v] = word2vec({'a b', 'c d'}, 'Dim', 1);")
expect_error(src + "x = word2vec(model, 'similarity', 'king', "
             "'zebra');")
expect_error(src + "x = word2vec(model, 'bogus', 'king');")
print("phase 633 word2vec: all tests passed")
