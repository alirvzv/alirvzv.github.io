#!/usr/bin/env python3
"""Phase 641 tests: stemmer. Porter canonical examples + Persian."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Porter (1980) reference pairs.
pairs = {
    "caresses": "caress", "ponies": "poni", "ties": "ti",
    "cats": "cat", "feed": "feed", "agreed": "agre",
    "plastered": "plaster", "motoring": "motor", "sing": "sing",
    "conflated": "conflat", "troubled": "troubl", "sized": "size",
    "hopping": "hop", "tanned": "tan", "falling": "fall",
    "hissing": "hiss", "fizzed": "fizz", "failing": "fail",
    "filing": "file", "happy": "happi", "sky": "sky",
    "relational": "relat", "conditional": "condit",
    "rational": "ration", "valenci": "valenc", "hesitanci": "hesit",
    "digitizer": "digit", "radicalli": "radic",
    "differentli": "differ", "vileli": "vile",
    "analogousli": "analog", "vietnamization": "vietnam",
    "predication": "predic", "operator": "oper",
    "feudalism": "feudal", "decisiveness": "decis",
    "hopefulness": "hope", "callousness": "callous",
    "formaliti": "formal", "sensitiviti": "sensit",
    "sensibiliti": "sensibl", "triplicate": "triplic",
    "formative": "form", "formalize": "formal",
    "electriciti": "electr", "electrical": "electr",
    "hopeful": "hope", "goodness": "good", "revival": "reviv",
    "allowance": "allow", "inference": "infer", "airliner": "airlin",
    "gyroscopic": "gyroscop", "adjustable": "adjust",
    "defensible": "defens", "irritant": "irrit",
    "replacement": "replac", "adjustment": "adjust",
    "dependent": "depend", "adoption": "adopt", "homologou": "homolog",
    "communism": "commun", "activate": "activ", "angulariti": "angular",
    "homologous": "homolog", "effective": "effect",
    "bowdlerize": "bowdler", "probate": "probat", "rate": "rate",
    "cease": "ceas", "controll": "control", "roll": "roll",
    "running": "run",
}
words = " ".join(pairs)
expected = " ".join(pairs.values())
assert val(f"x = stemmer('{words}');", "x") == expected
# Persian light stemmer.
assert val("x = stemmer('کتاب‌ها');", "x") == "کتاب"
assert val("x = stemmer('بزرگ‌ترین');", "x") == "بزرگ"
assert val("x = stemmer('دانشجویان');", "x") == "دانشجو"
assert val("x = stemmer('دختران');", "x") == "دختر"
assert val("x = stemmer('می‌روم');", "x") == "روم"
# Exceptions survive intact.
assert val("x = stemmer('ایران تهران جهان');", "x") == "ایران تهران جهان"
# cellstr in, cellstr out; info counts by script.
src = "[x, info] = stemmer({'running', 'کتاب‌ها'}); "
assert val(src, "x").flat_column_major() == ["run", "کتاب"]
assert float(val(src + "y = info.persianWords;", "y")[0, 0]) == 1
assert float(val(src + "y = info.englishWords;", "y")[0, 0]) == 1
expect_error("x = stemmer(42);")
expect_error("x = stemmer('hello', 'de');")
expect_error("x = stemmer('123 !!!');")
print("phase 641 stemmer: all tests passed")
