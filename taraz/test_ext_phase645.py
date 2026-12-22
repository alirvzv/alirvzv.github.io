#!/usr/bin/env python3
"""Phase 645 tests: stringdist. Textbook reference values."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def pair(a, b, method=None):
    src = f"[d, s] = stringdist('{a}', '{b}'"
    if method:
        src += f", '{method}'"
    src += "); "
    return float(val(src, "d")[0, 0]), float(val(src, "s")[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Levenshtein classics.
assert pair("kitten", "sitting")[0] == 3
assert pair("flaw", "lawn")[0] == 2
assert pair("", "abc")[0] == 3
assert pair("same", "same") == (0.0, 1.0)
assert abs(pair("kitten", "sitting")[1] - (1 - 3 / 7)) < 1e-12
# True Damerau: ca -> abc is 2 (transpose + insert); OSA would be 3.
assert pair("ca", "abc", "damerau")[0] == 2
assert pair("ab", "ba", "damerau")[0] == 1
assert pair("ab", "ba", "levenshtein")[0] == 2
# Jaro / Jaro-Winkler reference pair MARTHA vs MARHTA:
# jaro = 0.944444, jaro-winkler = 0.961111.
d, s = pair("MARTHA", "MARHTA", "jaro")
assert abs(s - 0.944444444444) < 1e-9
assert abs(d - (1 - s)) < 1e-12
d, s = pair("MARTHA", "MARHTA", "jarowinkler")
assert abs(s - 0.961111111111) < 1e-9
# Jaro of DWAYNE/DUANE = 0.822222, winkler 0.84 (textbook values).
assert abs(pair("DWAYNE", "DUANE", "jaro")[1] - 0.822222222222) < 1e-9
assert abs(pair("DWAYNE", "DUANE", "jarowinkler")[1] - 0.84) < 1e-9
# Hamming and LCS distance.
assert pair("karolin", "kathrin", "hamming")[0] == 3
assert pair("abc", "abc", "hamming") == (0.0, 1.0)
# LCS(abcde, ace) = 3 -> distance 5 + 3 - 6 = 2.
assert pair("abcde", "ace", "lcs")[0] == 2
# ignorecase.
assert pair("Cat", "cat")[0] == 1
src = "[d, s] = stringdist('Cat', 'cat', 'ignorecase'); "
assert float(val(src, "d")[0, 0]) == 0
# Pairwise matrix from two cellstr lists.
src2 = "[D, S, info] = stringdist({'cat', 'dog'}, {'cat', 'bird'}); "
assert val(src2, "D").tolist() == [[0.0, 4.0], [3.0, 4.0]]
assert val(src2, "S")[0, 0] == 1
# Persian strings measure by character.
assert pair("سلام", "سلا")[0] == 1
expect_error("[d, s] = stringdist('abc', 'ab', 'hamming');")
expect_error("[d, s] = stringdist('a', 'b', 'cosine');")
expect_error("[d, s] = stringdist({'a'}, 'b');")
print("phase 645 stringdist: all tests passed")
