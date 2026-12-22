#!/usr/bin/env python3
"""Phase 635 tests: textclass Naive Bayes, hand-computed posterior."""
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

DOCS = ("{'cat dog pet', 'stock bond market', 'dog puppy pet', "
        "'bond trade market'}")
LABELS = "{'animal', 'finance', 'animal', 'finance'}"
src = f"[model, info] = textclass({DOCS}, {LABELS}); "
# Vocab 8 words; each class has 6 tokens.  Query 'cat puppy':
# animal (1+1)/(6+8) * (1+1)/(6+8) = 4/196, finance 1/196,
# equal priors -> posterior 0.8 / 0.2.
assert val(src + "[lab, probs] = textclass(model, 'cat puppy');",
           "lab") == "animal"
probs = val(src + "[lab, probs] = textclass(model, 'cat puppy');",
            "probs")[0]
assert abs(probs[0] - 0.8) < 1e-12
assert abs(probs[1] - 0.2) < 1e-12
# Symmetric finance query flips the posterior.
probs2 = val(src + "[lab, probs] = textclass(model, 'stock trade');",
             "probs")[0]
assert abs(probs2[1] - 0.8) < 1e-12
# Training accuracy is perfect on this separable corpus.
assert num(src + "x = info.accuracy;") == 1
conf = val(src + "x = info.confusion;", "x")
assert conf.tolist() == [[2.0, 0.0], [0.0, 2.0]]
assert num(src + "x = info.vocabSize;") == 8
# Unknown words only: posterior falls back to the prior (0.5/0.5).
probs3 = val(src + "[lab, probs] = textclass(model, 'zebra xylophone');",
             "probs")[0]
assert abs(probs3[0] - 0.5) < 1e-12 and abs(probs3[1] - 0.5) < 1e-12
# Bernoulli variant trains and predicts the obvious class.
srcb = (f"[model, info] = textclass({DOCS}, {LABELS}, 'Method', "
        "'bernoulli'); ")
assert val(srcb + "[lab, probs] = textclass(model, 'cat dog pet');",
           "lab") == "animal"
# Numeric labels round-trip as numbers.
srcn = "[model, info] = textclass({'cat dog', 'stock bond', " \
       "'dog pet', 'bond market'}, [1 0 1 0]); "
assert num(srcn + "[lab, probs] = textclass(model, 'cat pet'); "
           "x = lab;") == 1
# Persian corpus.
srcfa = ("[model, info] = textclass({'گربه سگ حیوان', 'سهام بورس بازار', "
         "'سگ توله حیوان', 'بورس معامله بازار'}, "
         "{'حیوان', 'مالی', 'حیوان', 'مالی'}); ")
assert val(srcfa + "[lab, probs] = textclass(model, 'گربه توله');",
           "lab") == "حیوان"
expect_error("[m, i] = textclass({'a b'}, {'x'});")
expect_error("[m, i] = textclass({'a b', 'c d'}, {'x'});")
expect_error(f"[m, i] = textclass({DOCS}, {LABELS}, 'Alpha', 0);")
expect_error(f"[m, i] = textclass({DOCS}, {LABELS}, 'Method', 'svm');")
print("phase 635 textclass: all tests passed")
