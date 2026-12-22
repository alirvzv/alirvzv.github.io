#!/usr/bin/env python3
"""Phase 903 tests: radixtree.  Hand-counted nodes for a small
word set; prefix results against a plain startswith oracle."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["matches"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def matches_list(cell):
    if cell.data == [[]]:
        return []
    return list(cell.data[0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# {'car','card','care','dog'}: root, 'car' (terminal) with children
# 'd' and 'e', and 'dog' -> 5 nodes including the root.
matches, info = run(
    "[matches, info] = radixtree({'car', 'card', 'care', 'dog'}, 'car');")
assert matches_list(matches) == ["car", "card", "care"]
assert field(info, "nodes") == 5
assert field(info, "nWords") == 4
assert field(info, "nMatches") == 3
assert field(info, "prefixIsWord") == 1
# Prefix ending mid-edge still finds the subtree.
matches, info = run(
    "[matches, info] = radixtree({'car', 'card', 'care', 'dog'}, 'ca');")
assert matches_list(matches) == ["car", "card", "care"]
assert field(info, "prefixIsWord") == 0
# Empty prefix returns every word, sorted.
matches, info = run(
    "[matches, info] = radixtree({'dog', 'car', 'card'}, '');")
assert matches_list(matches) == ["car", "card", "dog"]
# No match, and a prefix longer than any word.
matches, info = run(
    "[matches, info] = radixtree({'car', 'dog'}, 'cat');")
assert matches_list(matches) == []
assert field(info, "nMatches") == 0
matches, info = run(
    "[matches, info] = radixtree({'car', 'dog'}, 'card');")
assert matches_list(matches) == []
# Edge split: 'abcd' then 'abce' share 'abc'; nodes = root, 'abc',
# 'd', 'e' = 4.  Adding 'abc' marks the middle node terminal.
matches, info = run(
    "[matches, info] = radixtree({'abcd', 'abce'}, 'abc');")
assert matches_list(matches) == ["abcd", "abce"]
assert field(info, "nodes") == 4
matches, info = run(
    "[matches, info] = radixtree({'abcd', 'abce', 'abc'}, 'abc');")
assert matches_list(matches) == ["abc", "abcd", "abce"]
assert field(info, "nodes") == 4
assert field(info, "prefixIsWord") == 1
# Duplicates counted, stored once.
matches, info = run(
    "[matches, info] = radixtree({'aa', 'aa', 'ab'}, 'a');")
assert matches_list(matches) == ["aa", "ab"]
assert field(info, "nDuplicates") == 1
assert field(info, "nWords") == 2
# Oracle check on a fixed word list for several prefixes.
words = ["apple", "app", "application", "apply", "banana", "band",
         "ban", "can", "cane", "dog"]
cell = "{" + ", ".join("'%s'" % w for w in words) + "}"
for prefix in ("app", "appl", "ban", "b", "can", "z", ""):
    matches, info = run(
        "[matches, info] = radixtree(%s, '%s');" % (cell, prefix))
    expected = sorted(w for w in set(words)
                      if w.startswith(prefix))
    assert matches_list(matches) == expected, prefix
expect_error("[matches, info] = radixtree({'car', ''}, 'c');")
expect_error("[matches, info] = radixtree([1 2], 'c');")
expect_error("[matches, info] = radixtree({'car'});")
print("phase 903 radixtree: all tests passed")
