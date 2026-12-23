#!/usr/bin/env python3
"""Plan-2 step 12 guard: the wheel must ship every ext_*.py beside
mr.py, or the installed package silently loses extension builtins
(measured: 744 of 1873 builtins before the setup.py glob fix)."""
import glob
import os

here = os.path.dirname(os.path.abspath(__file__))
ext = sorted(os.path.basename(p)[:-3]
             for p in glob.glob(os.path.join(here, "ext_*.py")))
assert len(ext) >= 800, len(ext)

setup_py = open(os.path.join(here, "setup.py")).read()
assert 'glob.glob("ext_*.py")' in setup_py
pyproject = open(os.path.join(here, "pyproject.toml")).read()
assert "py-modules" not in pyproject.split("setup.py")[0].split(
    "[tool.setuptools]")[-1] or "[tool.setuptools]" not in pyproject

import mr  # noqa: E402

# every extension module contributed at least its register() names:
# core-only was 744 builtins, full tree is 1873 at step 12.
assert len(mr.BUILTINS) >= 1800, len(mr.BUILTINS)
assert "spsolve" in mr.BUILTINS
print(f"packaging guard ok: {len(ext)} ext modules, "
      f"{len(mr.BUILTINS)} builtins")

# Plan-2 step 13: publication metadata must stay truthful. The public
# README example once claimed [Q, TC] = eoq(...) although eoq returns
# one output, so the example block is executed here, not eyeballed.
import re  # noqa: E402

readme = open(os.path.join(here, "README-public.md")).read()
assert 'readme = "README-public.md"' in pyproject
assert 'license = {text = "MIT"}' in pyproject
version = re.search(r'version = "([^"]+)"', pyproject).group(1)
assert version == mr.VERSION, (version, mr.VERSION)
changelog = open(os.path.join(here, "CHANGELOG.md")).read()
assert f"## {version}" in changelog
manifest = open(os.path.join(here, "MANIFEST.in")).read()
for name in ("README-public.md", "CHANGELOG.md", "COMPAT-fa.md"):
    assert name in manifest, name
blocks = re.findall(r"```matlab\n(.*?)```", readme, re.S)
assert blocks, "public README has no matlab example"
for block in blocks:
    lines = [ln for ln in block.splitlines()
             if not ln.strip().startswith("help ")]
    mr.run_source("\n".join(lines))
print(f"publication guard ok: version {version}, "
      f"{len(blocks)} README example block(s) executed")

# Plan-2 step 14: "taraz" on PyPI is an unrelated accounting engine
# (pypi.org/pypi/taraz/json, checked 2026-12-22), so the distribution
# is taraz-ie while the console command stays taraz.
assert re.search(r'^name = "taraz-ie"', pyproject, re.M), "dist name"
assert 'taraz = "mr:console_main"' in pyproject, "console script"
print("distribution-name guard ok: taraz-ie, command taraz")

# Plan-2 step 18: aot.py (binary compile + cache) must ship in the
# wheel, or an installed user cannot reach the cache at all.
assert '"aot"' in setup_py, "aot module not shipped"
print("aot-module guard ok: aot ships beside mr")
