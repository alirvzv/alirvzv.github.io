#!/usr/bin/env python3
"""Phase 636 tests: topicmodel LDA on a two-theme corpus."""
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

DOCS = ("{'cat dog pet cat dog', 'dog puppy pet dog', "
        "'cat kitten pet cat', 'stock bond market stock', "
        "'bond trade market bond', 'stock trade finance market'}")
src = f"[model, theta, phi] = topicmodel({DOCS}, 2, 'Iterations', 300); "
theta = val(src, "theta")
phi = val(src, "phi")
assert theta.shape == (6, 2) and phi.shape == (2, 10)
# Distributions: every row sums to one.
for row in theta:
    assert abs(row.sum() - 1) < 1e-12
for row in phi:
    assert abs(row.sum() - 1) < 1e-12
# Animal docs share a dominant topic, finance docs the other.
animal_topic = int(theta[0].argmax())
for d in (1, 2):
    assert int(theta[d].argmax()) == animal_topic
for d in (3, 4, 5):
    assert int(theta[d].argmax()) == 1 - animal_topic
# Dominance is strong, not marginal.
assert theta[0].max() > 0.8 and theta[3].max() > 0.8
# Top words of the animal topic come from the animal vocabulary.
top = val(src + "x = model.topWords;", "x").data
animal_words = {"cat", "dog", "pet", "puppy", "kitten"}
assert set(top[animal_topic][:3]) <= animal_words
finance_words = {"stock", "bond", "market", "trade", "finance"}
assert set(top[1 - animal_topic][:3]) <= finance_words
assert num(src + "x = model.numTopics;") == 2
assert num(src + "x = model.perplexity;") > 1
# Deterministic under the fixed seed.
theta2 = val(src, "theta")
assert (theta == theta2).all()
expect_error("[m, t, p] = topicmodel({'only one doc'}, 2);")
expect_error(f"[m, t, p] = topicmodel({DOCS}, 0);")
expect_error(f"[m, t, p] = topicmodel({DOCS}, 2, 'Alpha', -1);")
expect_error("[m, t, p] = topicmodel({'a b', ''}, 2);")
print("phase 636 topicmodel: all tests passed")
