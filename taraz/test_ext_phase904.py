#!/usr/bin/env python3
"""Phase 904 tests: suffixarray.  'banana' worked by hand; a
longer text checked against naive suffix sorting in the test."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["sa"], env["info"].data[0][0]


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

# banana suffixes sorted: a(6) ana(4) anana(2) banana(1) na(5)
# nana(3).  LCP with previous: 0,1,3,0,0,2.  'ana' occurs at 2,4.
sa, info = run("[sa, info] = suffixarray('banana', 'ana');")
assert row_of(sa) == [6, 4, 2, 1, 5, 3]
assert row_of(info["lcp"]) == [0, 1, 3, 0, 0, 2]
assert row_of(info["occurrences"]) == [2, 4]
assert field(info, "nOccurrences") == 2
assert field(info, "longestRepeat") == 3
assert field(info, "n") == 6
# Pattern absent and pattern = whole text.
sa, info = run("[sa, info] = suffixarray('banana', 'xyz');")
assert field(info, "nOccurrences") == 0
sa, info = run("[sa, info] = suffixarray('banana', 'banana');")
assert row_of(info["occurrences"]) == [1]
# Single character.
sa, info = run("[sa, info] = suffixarray('a', 'a');")
assert row_of(sa) == [1]
assert row_of(info["lcp"]) == [0]
assert row_of(info["occurrences"]) == [1]
# All same character: suffixes sort shortest first.
sa, info = run("[sa, info] = suffixarray('aaaa', 'aa');")
assert row_of(sa) == [4, 3, 2, 1]
assert row_of(info["lcp"]) == [0, 1, 2, 3]
assert row_of(info["occurrences"]) == [1, 2, 3]
# Naive oracle on a fixed longer text.
text = "mississippi river mississippi"
sa, info = run("[sa, info] = suffixarray('%s', 'issi');" % text)
naive = sorted(range(len(text)), key=lambda i: text[i:])
assert row_of(sa) == [i + 1 for i in naive]
naive_lcp = [0]
for j in range(1, len(text)):
    x, y = text[naive[j]:], text[naive[j - 1]:]
    h = 0
    while h < min(len(x), len(y)) and x[h] == y[h]:
        h += 1
    naive_lcp.append(h)
assert row_of(info["lcp"]) == naive_lcp
expected_occ = [i + 1 for i in range(len(text))
                if text.startswith("issi", i)]
assert row_of(info["occurrences"]) == expected_occ
expect_error("[sa, info] = suffixarray('');")
expect_error("[sa, info] = suffixarray('abc', '');")
expect_error("[sa, info] = suffixarray([1 2]);")
print("phase 904 suffixarray: all tests passed")
