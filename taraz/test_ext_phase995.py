#!/usr/bin/env python3
"""Phase 995 tests: contribguidegen."""
from mr import run_source, EvalError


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


md, info = run(
    "[md, info] = contribguidegen('Taraz', "
    "'python3 -m pytest -q');")
assert md.startswith("# مشارکت در Taraz")
assert "```bash\npython3 -m pytest -q\n```" in md
assert "PEP 8" in md  # default style guide
assert field(info, "nSections") == 6
assert field(info, "nChecklist") == 6
assert md.count("- [ ]") == 6
assert info["project"] == "Taraz"
assert info["testCommand"] == "python3 -m pytest -q"
assert info["styleGuide"] == "PEP 8"
sections = [r[0] for r in info["sections"].data]
assert sections[0] == "راه‌اندازی"
assert sections[-1] == "چک‌لیست درخواست ادغام"
for section in sections:
    assert f"## {section}" in md
# Custom style guide replaces the default.
md, info = run(
    "[md, info] = contribguidegen('Taraz', 'make test', "
    "'Google style');")
assert "Google style" in md and "PEP 8" not in md
assert info["styleGuide"] == "Google style"
expect_error("[md, info] = contribguidegen('', 'make test');")
expect_error("[md, info] = contribguidegen('Taraz', '');")
expect_error(
    "[md, info] = contribguidegen('# Taraz', 'make test');")
print("phase 995 contribguidegen: all tests passed")
