#!/usr/bin/env python3
"""Phase 990 tests: errhelpaudit.  Subset figures by hand;
full audit cross-checked against the registry itself and
the six error probes."""
from mr import run_source, EvalError, BUILTIN_HELP


def run(src):
    env = run_source(src).env
    return float(env["score"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def cells(info, name):
    return [row[0] for row in info[name].data]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# zeros and ones: full three-part help, examples call them.
score, info = run(
    "[score, info] = errhelpaudit({'zeros', 'ones'});")
assert field(info, "total") == 2
assert field(info, "pctSignature") == 100
assert field(info, "pctDescription") == 100
assert field(info, "pctExample") == 100
assert field(info, "pctExampleCallsFn") == 100
assert field(info, "pctThreePart") == 100
assert field(info, "nMissingExample") == 0
assert cells(info, "missingExample") == []
assert field(info, "avgDescChars") > 10
# All six error probes raise non-empty Persian messages.
assert field(info, "nErrorProbes") == 6
assert field(info, "nErrorPersian") == 6
assert field(info, "pctErrorPersian") == 100
messages = cells(info, "errorMessages")
assert len(messages) == 6
assert all(m and any("\u0600" <= ch <= "\u06ff" for ch in m)
           for m in messages)
assert "nosuchfn123" in messages[0]
# Score formula on the perfect subset.
assert score == 100
# Duplicates collapse.
score, info = run("[score, info] = errhelpaudit({'zeros', 'zeros'});")
assert field(info, "total") == 1
# Full registry cross-check with an independent recount.
score, info = run("[score, info] = errhelpaudit();")
total = len(BUILTIN_HELP)
assert field(info, "total") == total
n_three = 0
n_example = 0
for name, text in BUILTIN_HELP.items():
    lines = [ln.strip() for ln in str(text).split("\n")]
    sig = lines[0] if lines else ""
    examples = [ln for ln in lines if ln.startswith("مثال:")]
    desc = " ".join(ln for ln in lines[1:]
                    if ln and not ln.startswith("مثال:"))
    if examples:
        n_example += 1
    if name in sig and "(" in sig and ")" in sig \
            and len(desc) >= 10 \
            and any(name + "(" in ln for ln in examples):
        n_three += 1
assert abs(field(info, "pctThreePart")
           - 100.0 * n_three / total) < 1e-9
assert field(info, "nMissingExample") == total - n_example
assert abs(score - (0.7 * field(info, "pctThreePart")
                    + 0.3 * field(info, "pctErrorPersian"))) < 1e-9
assert 0 <= score <= 100
expect_error("[score, info] = errhelpaudit('nosuchfn123');")
expect_error("[score, info] = errhelpaudit({});")
expect_error("[score, info] = errhelpaudit({'zeros'}, 1);")
print("phase 990 errhelpaudit: all tests passed")
