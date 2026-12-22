#!/usr/bin/env python3
"""Phase 973 tests: pypimetacheck, hand-computed scores."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["s"][0, 0].real), env["info"].data[0][0]


def issues(info):
    return [r[0] for r in info["issues"].data]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Perfect metadata: 100, ok, 8 distinct fields.
score, info = run(
    "[s, info] = pypimetacheck({'Name: taraz', "
    "'Version: 1.61.0', 'Summary: MATLAB successor for IE', "
    "'Requires-Python: >=3.10', 'License: MIT', "
    "'Classifier: Programming Language :: Python :: 3', "
    "'Description-Content-Type: text/markdown', "
    "'Project-URL: Homepage, https://example.com'});")
assert score == 100 and float(info["ok"][0, 0].real) == 1
assert float(info["nIssues"][0, 0].real) == 0
assert float(info["nFields"][0, 0].real) == 8
assert info["name"] == "taraz" and info["version"] == "1.61.0"
# Missing summary (-25) only.
score, info = run("[s, info] = pypimetacheck("
                  "{'Name: taraz', 'Version: 1.0'});")
assert score == 75 and issues(info) == ["missing summary"]
assert float(info["ok"][0, 0].real) == 0
# Invalid version (-15) + unknown field (-5) + duplicate (-10).
score, info = run(
    "[s, info] = pypimetacheck({'Name: taraz', 'Name: taraz', "
    "'Version: latest', 'Summary: x', 'Bogus: y'});")
assert score == 70, (score, issues(info))
assert float(info["nIssues"][0, 0].real) == 3
# Bad classifier + bad email + bad project-url: 3 x -15 = 55.
score, info = run(
    "[s, info] = pypimetacheck({'Name: taraz', 'Version: 1.0', "
    "'Summary: x', 'Classifier: not a classifier', "
    "'Author-Email: nobody', 'Project-URL: no comma here'});")
assert score == 55 and float(info["nIssues"][0, 0].real) == 3
# Floor at 0: three missing required (-75) + malformed (-15)
# + unknown (-5) + invalid requires-python needs the field...
score, info = run("[s, info] = pypimetacheck("
                  "{'garbage line', 'Bogus: y', "
                  "'Requires-Python: whenever'});")
assert score == 0  # 75+15+5+15 = 110 -> floored
expect_error("[s, info] = pypimetacheck({});")
expect_error("[s, info] = pypimetacheck(42);")
print("phase 973 pypimetacheck: all tests passed")
