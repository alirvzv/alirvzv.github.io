"""Packaging shim: the ext_*.py toolbox modules must ship beside
mr.py, because mr._load_extensions() globs ext_*.py next to itself.
pyproject.toml cannot glob py-modules, so the list is built here.
Without this the installed wheel silently loses every extension
builtin (measured 2026-12-22, Plan-2 step 12). aot.py ships too:
the step-18 binary cache is unreachable for an installed user if
the module that owns it stays in the source tree."""
import glob

from setuptools import setup

setup(py_modules=["mr", "bench", "coverage_report", "aot"]
      + sorted(p[:-3] for p in glob.glob("ext_*.py")))
