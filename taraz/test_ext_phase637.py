#!/usr/bin/env python3
"""Phase 637 tests: summarizer TextRank + MMR."""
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

TEXT = ("'Cats are small pets. Dogs are loyal pets. Cats and dogs "
        "are the most common pets in homes. Stocks fell sharply "
        "today. The market closed lower.'")
src = f"[summary, idx, scores, info] = summarizer({TEXT}, " \
      "'Sentences', 2); "
idx = val(src, "idx")[0].tolist()
# The central sentence (3, shares cats/dogs/pets with 1 and 2) is
# picked; the off-topic finance sentences are not.
assert 3.0 in idx
assert 4.0 not in idx and 5.0 not in idx
assert idx == sorted(idx) and len(idx) == 2
scores = val(src, "scores")[0]
assert scores[2] == scores.max()
assert abs(scores.sum() - 1) < 1e-9
summary = val(src, "summary")
assert "common pets" in summary
assert num(src + "x = info.sentenceCount;") == 5
assert abs(num(src + "x = info.compression;") - 0.4) < 1e-12
# Ratio mode: ceil(0.4 * 5) = 2 sentences.
idx_r = val(f"[s, idx] = summarizer({TEXT}, 'Ratio', 0.4);",
            "idx")[0].tolist()
assert len(idx_r) == 2
# Asking for more sentences than exist returns all of them.
idx_all = val(f"[s, idx] = summarizer({TEXT}, 'Sentences', 99);",
              "idx")[0].tolist()
assert idx_all == [1.0, 2.0, 3.0, 4.0, 5.0]
# Single sentence summarizes to itself.
assert val("[s, idx] = summarizer('Only one sentence here.');",
           "s") == "Only one sentence here."
# Persian text works through the same graph.
srcfa = ("[s, idx, scores, info] = summarizer('گربه حیوان خانگی است. "
         "سگ حیوان وفاداری است. گربه و سگ رایج‌ترین حیوان خانگی "
         "هستند. بورس امروز افت کرد.', 'Sentences', 1); ")
assert val(srcfa, "idx")[0].tolist() == [3.0]
expect_error("[s, idx] = summarizer('');")
expect_error(f"[s, idx] = summarizer({TEXT}, 'Sentences', 2, "
             "'Ratio', 0.5);")
expect_error(f"[s, idx] = summarizer({TEXT}, 'Lambda', 2);")
print("phase 637 summarizer: all tests passed")
