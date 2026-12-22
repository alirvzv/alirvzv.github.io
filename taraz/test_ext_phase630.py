#!/usr/bin/env python3
"""Phase 630 tests: C code generation.  Generated C is compiled
with cc and run; outputs are compared with hand-computed values."""
import os
import shutil
import subprocess
import tempfile

from mr import run_source, EvalError

SRC = """
function y = poly(x)
 y = x^2 + 2*x + 1;
end
function y = series(x, n)
 s = 0;
 for k = 1:n
  s = s + x^k / k;
 end
 y = s;
end
function y = classify(x)
 switch x
  case 1
   y = 10;
  case {2, 3}
   y = 20;
  otherwise
   if x > 100
    y = 30;
   elseif x > 10
    y = 25;
   else
    y = -1;
   end
 end
end
function y = countdown(n)
 y = 0;
 while n > 0
  n = n - 1;
  if n == 3
   continue;
  end
  if n == 1
   break;
  end
  y = y + n;
 end
end
function [a, b] = dm(x)
 a = x + 1;
 b = x - 1;
end
function y = helpers(x)
 y = mod(x, 3) + sign(x);
end
function y = useshelper(x)
 y = poly(x) + 1;
end
function y = matrixy(x)
 y = sum([x x]);
end
"""


def val(src, var="x"):
    return run_source(SRC + src).env[var]


def expect_error(src):
    try:
        run_source(SRC + src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# codegenInfo verdicts
assert bool(val("i = codegenInfo('poly'); x = i.Supported;")[0, 0]) is True
assert not bool(val("i = codegenInfo('matrixy'); x = i.Supported;")[0, 0])
assert val("i = codegenInfo('matrixy'); x = i.Unsupported{1};") != ""
assert val("i = codegenInfo('useshelper'); x = i.ExternalCalls{1};") \
    == "poly"
expect_error("[code, info] = generateC('matrixy');")
expect_error("[code, info] = generateC('nope');")
expect_error("[code, info] = generateC('poly', 'Name', 'not a name');")

code = ""
for fname in ["poly", "series", "classify", "countdown", "dm",
              "helpers", "useshelper"]:
    code += val(f"[c, info] = generateC('{fname}'); x = c;") + "\n"
anon = val("[c, info] = generateC(@(x) sin(x) + 2*x^2, "
           "'Name', 'anonf'); x = c;")
assert "double poly(double x)" in code
assert "void dm(double x, double *a, double *b)" in code

if shutil.which("cc"):
    main = r"""
#include <stdio.h>
int main(void) {
    double a, b;
    dm(10.0, &a, &b);
    printf("%.10g %.10g %.10g %.10g %.10g %.10g %.10g %.10g %.10g\n",
           poly(3.0), series(1.0, 4.0), classify(1.0), classify(3.0),
           classify(50.0), classify(5.0), countdown(6.0),
           helpers(-4.0), useshelper(3.0));
    printf("%.10g %.10g\n", a, b);
    printf("%.10g\n", anonf(0.5));
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        src_path = os.path.join(tmp, "gen.c")
        exe_path = os.path.join(tmp, "gen")
        with open(src_path, "w", encoding="utf-8") as fh:
            fh.write(code + anon + main)
        build = subprocess.run(
            ["cc", "-std=c99", "-Wall", src_path, "-o", exe_path, "-lm"],
            capture_output=True, text=True, timeout=120)
        assert build.returncode == 0, build.stderr
        run = subprocess.run([exe_path], capture_output=True, text=True,
                             timeout=30)
        assert run.returncode == 0, run.stderr
    lines = run.stdout.strip().splitlines()
    got = [float(v) for v in lines[0].split()]
    # hand-computed: poly(3)=16; series=1+1/2+1/3+1/4; classify
    # 1->10, 3->20, 50->25, 5->-1; countdown(6): n=5,4,(3 skip),2,
    # then n=1 break -> 5+4+2=11; helpers(-4)=mod(-4,3)+sign(-4)=2-1=1;
    # useshelper(3)=17
    want = [16.0, 1 + 1/2 + 1/3 + 1/4, 10.0, 20.0, 25.0, -1.0,
            11.0, 1.0, 17.0]
    for g, w in zip(got, want):
        assert abs(g - w) < 1e-9, (got, want)
    assert [float(v) for v in lines[1].split()] == [11.0, 9.0]
    import math
    assert abs(float(lines[2]) - (math.sin(0.5) + 2 * 0.25)) < 1e-9
else:
    print("cc not available: compile check skipped")
print("phase 630 codegen: all tests passed")
