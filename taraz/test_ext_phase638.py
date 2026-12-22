#!/usr/bin/env python3
"""Phase 638 tests: ner rule/gazetteer extraction."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def entities(src):
    e = val(src, "e")
    return [(row[0]["text"], row[0]["type"],
             float(row[0]["start"][0, 0]),
             float(row[0]["end"][0, 0])) for row in e.data]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

src = "[e, info] = ner('Dr. Sara Ahmadi paid $500 in Tehran on " \
      "2026-06-21.'); "
ents = entities(src)
assert ("Dr. Sara Ahmadi", "PERSON") in [(t, k) for t, k, _, _ in ents]
assert ("$500", "MONEY") in [(t, k) for t, k, _, _ in ents]
assert ("Tehran", "LOC") in [(t, k) for t, k, _, _ in ents]
assert ("2026-06-21", "DATE") in [(t, k) for t, k, _, _ in ents]
assert num(src + "x = info.count;") == 4
# Positions are 1-based and slice back to the entity text.
text = "Dr. Sara Ahmadi paid $500 in Tehran on 2026-06-21."
for t, k, s, e in ents:
    assert text[int(s) - 1:int(e)] == t
# Email, URL, percent, phone, org.
src2 = "[e, info] = ner('Mail ali@example.com or see " \
       "https://example.com/x, growth was 12.5% at Acme Inc.'); "
kinds = [k for _, k, _, _ in entities(src2)]
assert "EMAIL" in kinds and "URL" in kinds
assert "PERCENT" in kinds and "ORG" in kinds
src3 = "[e, info] = ner('Call 09123456789 tomorrow.'); "
assert entities(src3)[0][1] == "PHONE"
# Persian location, money and org.
srcfa = "[e, info] = ner('او در تهران ۵۰۰ تومان پرداخت کرد.'); "
fa = [(t, k) for t, k, _, _ in entities(srcfa)]
assert ("تهران", "LOC") in fa
assert any(k == "MONEY" for _, k in fa)
# No entities: empty struct array, zero counts.
src0 = "[e, info] = ner('the cat sat quietly'); "
assert num(src0 + "x = info.count;") == 0
assert val(src0, "e").size == 0
expect_error("[e, info] = ner(42);")
expect_error("[e, info] = ner('a', 'b');")
print("phase 638 ner: all tests passed")
