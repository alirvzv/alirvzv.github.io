#!/usr/bin/env python3
"""Plan-2 step 27 guard: sum/mean/trace accumulate in long double.

Differential probing against exact arithmetic found the small
terms beside a large one being lost in both paths, differently:
ones(1,100000) with 1e16 first and -1e16 last (exact sum 99998)
summed to 99982 in the interpreter, 0 in the compiled binary,
0 along the interpreter's non-contiguous axis, and mean gave 0
against the exact 0.99998; a like diagonal traced to 986
against the exact 998. Both paths now accumulate in long
double and round once to double.
"""
import math
import os
import subprocess
import tempfile

import aot
from mr import run_source


def both(src, expected):
    """Interpreter and compiled binary agree on the exact value."""
    interp = float(run_source(src).env["x"].ravel()[0])
    value, path = aot.run_aot(src, "x", use_cache=False)
    assert path == "compiled", (src, path)
    assert interp == expected, (src, interp, expected)
    assert value == expected, (src, value, expected)


ILL = "A=ones(1,100000); A(1)=1e16; A(100000)=-1e16; "
both(ILL + "x=sum(A);", 99998.0)
both(ILL + "x=sum(A,'all');", 99998.0)
both(ILL + "B=sum(A,2); x=B(1);", 99998.0)
both("A=ones(100000,2); A(1,1)=1e16; A(100000,1)=-1e16; "
     "B=sum(A,1); x=B(1);", 99998.0)
both("A=ones(2,100000); A(1,1)=1e16; A(1,100000)=-1e16; "
     "B=sum(A,2); x=B(1);", 99998.0)
both("A=eye(1000); A(1,1)=1e16; A(1000,1000)=-1e16; x=trace(A);",
     998.0)
# In-place dimensional sum (target aliases source) stays exact.
both("A=ones(100000,1); A(1)=1e16; A(100000)=-1e16; "
     "A=sum(A,1); x=A(1);", 99998.0)
# Ordinary sums are unchanged.
both("A=zeros(1,100000); for i=1:100000\n A(i)=i;\nend\nx=sum(A);",
     5000050000.0)
both("A=[1 2 3]; x=sum(A);", 6.0)

# Mean (interpreter-only in the subset) is exact on the same
# data, and a huge equal pair does not overflow.
mean = float(run_source(ILL + "x=mean(A);").env["x"].ravel()[0])
assert mean == 99998.0 / 100000.0, mean
big = float(run_source("x=mean([1e308 1e308]);").env["x"].ravel()[0])
assert big == 1e308, big

# Inf and NaN propagate unchanged in both paths; an overflowing
# finite sum still rounds to inf.
both("A=[1e308 1e308]; x=sum(A);", math.inf)
nan_sum = run_source("x=sum([1 0/0]);").env["x"].ravel()[0]
assert math.isnan(float(nan_sum)), nan_sum
omit = float(run_source("x=sum([1 0/0 2],'omitnan');")
             .env["x"].ravel()[0])
assert omit == 3.0, omit
omit_mean = float(run_source("x=mean([1 0/0 3],'omitnan');")
                  .env["x"].ravel()[0])
assert omit_mean == 2.0, omit_mean

# The standalone binary prints the exact sum.
with tempfile.TemporaryDirectory() as tmp:
    prog = os.path.join(tmp, "prog")
    aot.build_standalone(ILL + "disp(sum(A));", prog)
    out = subprocess.run([prog], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout == "99998\n", out.stdout

print("sum accuracy guard ok: ill-conditioned sum 99998, "
      "mean 0.99998, trace 998, both paths")
