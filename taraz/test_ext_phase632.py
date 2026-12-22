#!/usr/bin/env python3
"""Phase 632 tests: tfidf. Hand-computed sklearn-style weights."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# docs: 'cat dog cat' / 'dog bird'; vocab bird, cat, dog.
# idf(bird)=idf(cat)=ln(3/2)+1, idf(dog)=ln(3/3)+1=1.
idf = math.log(3 / 2) + 1
src = "[X, vocab, info] = tfidf({'cat dog cat', 'dog bird'}); "
assert val(src, "vocab").flat_column_major() == ["bird", "cat", "dog"]
X = val(src, "X")
n1 = math.sqrt((2 * idf) ** 2 + 1)
assert abs(X[0, 0]) < 1e-12
assert abs(X[0, 1] - 2 * idf / n1) < 1e-12
assert abs(X[0, 2] - 1 / n1) < 1e-12
n2 = math.sqrt(idf ** 2 + 1)
assert abs(X[1, 0] - idf / n2) < 1e-12
assert abs(X[1, 2] - 1 / n2) < 1e-12
# Rows are unit length.
for row in X:
    assert abs(math.sqrt(sum(v * v for v in row)) - 1) < 1e-12
idf_row = val(src + "x = info.idf;", "x")[0]
assert abs(idf_row[0] - idf) < 1e-12 and abs(idf_row[2] - 1) < 1e-12
# Sublinear tf: count 2 -> 1 + ln 2.
src2 = "[X, vocab] = tfidf({'cat dog cat', 'dog bird'}, " \
       "'Sublinear', true); "
X2 = val(src2, "X")
tf = 1 + math.log(2)
n = math.sqrt((tf * idf) ** 2 + 1)
assert abs(X2[0, 1] - tf * idf / n) < 1e-12
# MinDF 2 keeps only 'dog'; each row then is [1].
src3 = "[X, vocab] = tfidf({'cat dog', 'dog bird'}, 'MinDF', 2); "
assert val(src3, "vocab").flat_column_major() == ["dog"]
assert val(src3, "X").tolist() == [[1.0], [1.0]]
# StopWords removal and bigrams.
src4 = "[X, vocab] = tfidf({'the cat sat', 'the dog sat'}, " \
       "'StopWords', {'the'}, 'NGram', 2); "
assert "cat sat" in val(src4, "vocab").flat_column_major()
assert "the" not in val(src4, "vocab").flat_column_major()
# A document with no known terms is a zero row, not NaN.
X5 = val("[X, vocab] = tfidf({'cat', '123 !!!'});", "X")
assert X5[1].tolist() == [0.0]
expect_error("[X, vocab] = tfidf({});")
expect_error("[X, vocab] = tfidf({'cat'}, 'MinDF', 5);")
expect_error("[X, vocab] = tfidf({'cat'}, 'NGram', 3);")
expect_error("[X, vocab] = tfidf(42);")
print("phase 632 tfidf: all tests passed")
