#!/usr/bin/env python3
"""Plan-2 step 15 guard: the Taraz-vs-Python benchmark cases must
keep computing the closed-form result on both sides (run() raises
otherwise) and report finite positive timings. No speed ratio is
asserted: ratios are this machine's measurement, not a promise."""
import bench_vs_python

rows = bench_vs_python.run(repeats=1)
assert len(rows) == len(bench_vs_python.CASES) == 5
for row in rows:
    assert row["taraz_ms"] > 0 and row["python_ms"] > 0, row
    assert 0 < row["ratio"] < 1e6, row
print("bench_vs_python guard ok:",
      ", ".join(f"{r['name']} {r['ratio']:.1f}x" for r in rows))

# Step 16 guard: the one-statement scalar-loop fast path reuses its
# fresh 1x1 arrays in place, so pin MATLAB value semantics around it:
# a pre-loop alias keeps its value, the loop variable and a bool
# target keep their types, and an undefined name still errors with
# its line.
from mr import run_source

r = run_source("s=0; a=s; for i=1:10\n s=s+i;\nend\n")
assert r.env["a"].item() == 0 and r.env["s"].item() == 55
r = run_source("function y=f(x)\n s=x; for i=1:10\n s=s+i;\n"
               "end\n y=s;\nend\na=100; b=f(a);\n")
assert r.env["a"].item() == 100 and r.env["b"].item() == 155
r = run_source("for i=1:3\n s=i>1;\nend\n")
assert r.env["s"].dtype == bool and bool(r.env["s"].item())
try:
    run_source("for i=1:3\n s=qq+i;\nend\n")
    raise AssertionError("undefined name did not error")
except Exception as e:
    assert "خط 2" in str(e), e
print("scalar-loop fast-path semantics ok")
