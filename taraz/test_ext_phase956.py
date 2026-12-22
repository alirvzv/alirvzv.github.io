#!/usr/bin/env python3
"""Phase 956 tests: enreference.  Subset rendering checked against
the registered help text itself; byte count recomputed here."""
from mr import run_source, EvalError, BUILTIN_HELP


def run(src):
    env = run_source(src).env
    return env["md"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


md, info = run("[md, info] = enreference({'zeros', 'ones'});")
assert md.startswith("# Taraz Function Reference (English)")
assert "### `zeros`" in md and "### `ones`" in md
assert "Selected functions" in md
# Signature and example come verbatim from the help registry.
assert BUILTIN_HELP["zeros"].split("\n")[0] in md
assert "A = zeros(2, 3, 4)" in md
assert "Persian description (original help):" in md
assert field(info, "nFunctions") == 2
assert field(info, "nWithExample") == 2
assert field(info, "bytes") == len(md.encode("utf-8"))
# Duplicates collapse, order is preserved.
md, info = run("[md, info] = enreference({'ones', 'ones', 'zeros'});")
assert field(info, "nFunctions") == 2
assert md.index("### `ones`") < md.index("### `zeros`")
# Single name as plain text works too.
md, info = run("[md, info] = enreference('zeros');")
assert field(info, "nFunctions") == 1
# Full reference covers the whole registry exactly once.
md, info = run("[md, info] = enreference();")
assert field(info, "nFunctions") == len(BUILTIN_HELP)
assert md.count("\n### `") == len(BUILTIN_HELP)
assert field(info, "nCategories") >= 10
expect_error("[md, info] = enreference('nosuchfn123');")
expect_error("[md, info] = enreference({});")
print("phase 956 enreference: all tests passed")
