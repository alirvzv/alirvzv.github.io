#!/usr/bin/env python3
"""Tests for the matlab-revival prototype. Hand-computed expected values."""
import contextlib
import io
import os
import tempfile

import numpy as np

from mr import (run_source, ie_eoq, ie_mm1, ie_linprog, ie_cpm, ie_pert,
                ie_rop, ie_epq, ie_movavg, ie_expsmooth, ie_xbarr,
                ascii_plot, read_matrix, EvalError, ParseError, ReplSession,
                repl_incomplete, run_repl, main,
                BUILTINS, BUILTIN_HELP, builtin_help, CellArray, StructArray)

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAILED: {name}"
    PASS += 1
    print(f"ok {PASS}: {name}")


def val(src, var):
    return run_source(src).env[var]


# --- parser / interpreter basics
check("matrix literal", np.allclose(val("A=[1 2;3 4];", "A"), [[1, 2], [3, 4]]))
check("matrix multiply", np.allclose(
    val("A=[1 2;3 4];B=[5 6;7 8];C=A*B;", "C"), [[19, 22], [43, 50]]))
check("element-wise .*", np.allclose(
    val("A=[1 2;3 4];B=[5 6;7 8];C=A.*B;", "C"), [[5, 12], [21, 32]]))
check("transpose", np.allclose(val("A=[1 2;3 4];T=A';", "T"), [[1, 3], [2, 4]]))
check("1-based index A(1,2)=2", val("A=[1 2;3 4];x=A(1,2);", "x")[0, 0] == 2)
check("1-based index A(2,1)=3", val("A=[1 2;3 4];x=A(2,1);", "x")[0, 0] == 3)
check("range 1:5", np.allclose(val("v=1:5;", "v"), [[1, 2, 3, 4, 5]]))
check("range step 1:2:9", np.allclose(val("v=1:2:9;", "v"), [[1, 3, 5, 7, 9]]))
check("zeros/ones/eye", np.allclose(val("Z=zeros(2,3);", "Z"), np.zeros((2, 3)))
      and np.allclose(val("E=eye(2);", "E"), np.eye(2)))
check("size/length/sum/mean",
      np.allclose(val("A=[1 2;3 4];s=size(A);", "s"), [[2, 2]])
      and val("A=[1 2;3 4];t=sum(A);", "t")[0, 0] == 10
      and val("A=[1 2;3 4];m=mean(A);", "m")[0, 0] == 2.5)
check("inv", np.allclose(val("A=[4 7;2 6];I=inv(A);", "I"),
                          [[0.6, -0.7], [-0.2, 0.4]]))
check("for loop sum 1..10=55",
      val("s=0;for i=1:10\n s=s+i;\nend", "s")[0, 0] == 55)
check("if/else branch",
      val("x=3;if x>5\n y=1;\nelse\n y=2;\nend", "y")[0, 0] == 2)
check("while loop",
      val("x=1;while x<100\n x=x*2;\nend", "x")[0, 0] == 128)
check("scalar arithmetic precedence", val("x=2+3*4;", "x")[0, 0] == 14)
check("comments and strings",
      run_source("% comment\ndisp('hi')").output == ["hi"])

# --- IE toolbox, hand-computed
# EOQ: sqrt(2*10000*50/2) = sqrt(500000) = 707.10678...
check("eoq python API", abs(ie_eoq(10000, 50, 2) - 707.1067811865476) < 1e-9)
check("eoq from language",
      abs(val("Q=eoq(10000,50,2);", "Q")[0, 0] - 707.1067811865476) < 1e-9)
# M/M/1 lambda=8 mu=10: rho=.8 L=4 Lq=3.2 W=.5 Wq=.4
check("mm1 python API", np.allclose(ie_mm1(8, 10), [[0.8, 4, 3.2, 0.5, 0.4]]))
check("mm1 from language",
      np.allclose(val("r=mm1(8,10);", "r"), [[0.8, 4, 3.2, 0.5, 0.4]]))
try:
    ie_mm1(10, 8)
    check("mm1 unstable raises", False)
except ValueError:
    check("mm1 unstable raises", True)
# LP: min -3x1-5x2, x1<=4, 2x2<=12, 3x1+2x2<=18 -> x=[2,6], obj=-36
x = ie_linprog([-3, -5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])
check("linprog python API", np.allclose(x, [[2], [6]], atol=1e-6))
check("linprog from language",
      np.allclose(val("x=linprog([-3;-5],[1 0;0 2;3 2],[4;12;18]);", "x"),
                  [[2], [6]], atol=1e-6))

# --- phase 1: user functions, elseif, errors, continuation, builtins
check("user function", val(
    "function y = sq(x)\n y = x*x;\nend\nz = sq(7);", "z")[0, 0] == 49)
check("recursion factorial", val(
    "function y = fact(n)\n if n<=1\n y=1;\n else\n y=n*fact(n-1);\n end\nend\nz=fact(5);",
    "z")[0, 0] == 120)
check("multi-output function", np.allclose(
    val("function [q,r]=dm(a,b)\n q=floor(a/b);\n r=mod(a,b);\nend\n[q,r]=dm(17,5);",
        "q"), [[3]]) and val(
    "function [q,r]=dm(a,b)\n q=floor(a/b);\n r=mod(a,b);\nend\n[q,r]=dm(17,5);",
    "r")[0, 0] == 2)
check("local scope isolation", val(
    "x=10;\nfunction y=f(a)\n x=99;\n y=a+1;\nend\nz=f(1);", "x")[0, 0] == 10)
check("early return", val(
    "function y=f(x)\n y=1;\n return\n y=2;\nend\nz=f(0);", "z")[0, 0] == 1)
check("elseif chain", val(
    "x=2;if x==1\n y=10;\nelseif x==2\n y=20;\nelse\n y=30;\nend",
    "y")[0, 0] == 20)
check("line continuation ...", val("s = 1 + ...\n 2 + 3;", "s")[0, 0] == 6)
check("round/floor/ceil/mod",
      val("a=round(2.6);", "a")[0, 0] == 3
      and val("a=floor(2.6);", "a")[0, 0] == 2
      and val("a=ceil(2.1);", "a")[0, 0] == 3
      and val("a=mod(17,5);", "a")[0, 0] == 2)
try:
    run_source("A=[1 2;3 4];\ny=A(5,1);")
    check("index error has line number", False)
except EvalError as e:
    check("index error has line number", "خط 2" in str(e))
try:
    run_source("x = foo + 1;")
    check("undefined var error in Persian", False)
except EvalError as e:
    check("undefined var error in Persian", "تعریف‌نشده" in str(e))
try:
    run_source("A=[1 2];B=[1;2;3];C=A*B;")
    check("dimension mismatch error", False)
except EvalError as e:
    check("dimension mismatch error", "ابعاد" in str(e))

# --- full indexing: A(2,:), A(:,1), A(end), A(1:2,:), indexed assignment
# A = [1 2 3; 4 5 6; 7 8 9] for the checks below (hand-computed)
A3 = "A=[1 2 3;4 5 6;7 8 9];"
check("row slice A(2,:)", np.allclose(val(A3 + "r=A(2,:);", "r"), [[4, 5, 6]]))
check("column slice A(:,1)",
      np.allclose(val(A3 + "c=A(:,1);", "c"), [[1], [4], [7]]))
check("A(end) last element", val(A3 + "x=A(end);", "x")[0, 0] == 9)
check("linear index column-major A(3)=7",
      val(A3 + "x=A(3);", "x")[0, 0] == 7)
check("range slice A(1:2,:)",
      np.allclose(val(A3 + "r=A(1:2,:);", "r"), [[1, 2, 3], [4, 5, 6]]))
check("range slice A(:,2:3)",
      np.allclose(val(A3 + "r=A(:,2:3);", "r"), [[2, 3], [5, 6], [8, 9]]))
check("A(end,:) and A(:,end)",
      np.allclose(val(A3 + "r=A(end,:);", "r"), [[7, 8, 9]])
      and np.allclose(val(A3 + "c=A(:,end);", "c"), [[3], [6], [9]]))
check("A(end-1,end)=6", val(A3 + "x=A(end-1,end);", "x")[0, 0] == 6)
check("A(2:end,:) open-ended range",
      np.allclose(val(A3 + "r=A(2:end,:);", "r"), [[4, 5, 6], [7, 8, 9]]))
check("A(:) flatten column-major",
      np.allclose(val("A=[1 2;3 4];v=A(:);", "v"), [[1], [3], [2], [4]]))
check("vector slices v(2:end), v(end:-1:1)",
      np.allclose(val("v=[10 20 30 40];r=v(2:end);", "r"), [[20, 30, 40]])
      and np.allclose(val("v=[10 20 30 40];r=v(end:-1:1);", "r"),
                      [[40, 30, 20, 10]]))
check("indexed assignment A(2,:)=[40 50 60]",
      np.allclose(val(A3 + "A(2,:)=[40 50 60];", "A"),
                  [[1, 2, 3], [40, 50, 60], [7, 8, 9]]))
check("indexed assignment A(:,2) column + scalar A(1,1)=99",
      np.allclose(val(A3 + "A(:,2)=[20;50;80];A(1,1)=99;", "A"),
                  [[99, 20, 3], [4, 50, 6], [7, 80, 9]]))
check("assignment grows with zeros v(end+1), A(4,1)",
      np.allclose(val("v=[1 2];v(end+1)=3;", "v"), [[1, 2, 3]])
      and np.allclose(val("A=[1 2;3 4];A(4,1)=7;", "A"),
                      [[1, 2], [3, 4], [0, 0], [7, 0]]))
check("string index s(2:4)",
      val("s='hello';t=s(2:4);", "t") == "ell")
check("matrix times scalar A*2 and 2*A",
      np.allclose(val("A=[1 2;3 4];B=A*2;", "B"), [[2, 4], [6, 8]])
      and np.allclose(val("A=[1 2;3 4];B=2*A;", "B"), [[2, 4], [6, 8]]))
try:
    run_source("A=[1 2;3 4];\ny=A(0,1);")
    check("index 0 rejected (1-based)", False)
except EvalError as e:
    check("index 0 rejected (1-based)", "مثبت" in str(e))
try:
    run_source("A=[1 2;3 4];\ny=A(2,5);")
    check("column out of range error", False)
except EvalError as e:
    check("column out of range error", "محدوده" in str(e))

# --- anonymous functions, handles, nargin/nargout
check("anonymous @(x) x^2", val("f=@(x) x^2; y=f(9);", "y")[0, 0] == 81)
check("anonymous multi-param and zero-param",
      val("f=@(x,y) x+y; z=f(3,4);", "z")[0, 0] == 7
      and val("f=@() 42; z=f();", "z")[0, 0] == 42)
check("anonymous captures by value (a=2 kept after a=3)",
      val("a=2; f=@(x) a*x; a=3; y=f(10);", "y")[0, 0] == 20)
check("anonymous direct call (@(x) x+1)(2)",
      val("y=(@(x) x+1)(2);", "y")[0, 0] == 3)
check("handle passed to user function",
      val("function y=apply(f,x)\n y=f(x);\nend\n"
          "g=@(t) t*t+1; y=apply(g,4);", "y")[0, 0] == 17)
check("named handle @sqrt and alias",
      val("h=@sqrt; y=h(16);", "y")[0, 0] == 4
      and val("f=@(x) x^2; g=f; y=g(5);", "y")[0, 0] == 25)
check("disp of handle", run_source("disp(@(x) x^2)").output == ["@(x) x^2"])
check("nargin default argument",
      val("function y=scale(x,k)\n if nargin<2\n k=10;\n end\n y=x*k;\nend\n"
          "a=scale(3);", "a")[0, 0] == 30
      and val("function y=scale(x,k)\n if nargin<2\n k=10;\n end\n y=x*k;\nend\n"
              "b=scale(3,2);", "b")[0, 0] == 6)
check("nargin() call form and bare nargin",
      val("function y=f(x,k)\n y=nargin();\nend\nz=f(1,2);", "z")[0, 0] == 2
      and val("function y=f(x)\n y=nargin;\nend\nz=f(1);", "z")[0, 0] == 1)
check("nargout branching, second output only when asked",
      val("function [a,b]=dm(x)\n a=x;\n if nargout>1\n b=x*2;\n end\nend\n"
          "p=dm(5);", "p")[0, 0] == 5
      and val("function [a,b]=dm(x)\n a=x;\n if nargout>1\n b=x*2;\n end\nend\n"
              "[p,q]=dm(5);", "q")[0, 0] == 10)
check("nested nargout: inner 1, outer 2",
      val("function y=g(x)\n y=nargout;\nend\n"
          "function [a,b]=f(v)\n a=v; b=nargout;\nend\n[p,q]=f(g(0));",
          "p")[0, 0] == 1
      and val("function y=g(x)\n y=nargout;\nend\n"
              "function [a,b]=f(v)\n a=v; b=nargout;\nend\n[p,q]=f(g(0));",
              "q")[0, 0] == 2)
check("declared nargin/nargout of handle and name",
      val("n=nargin(@(x,y) x+y);", "n")[0, 0] == 2
      and val("function [a,b]=dm(x)\n a=x; b=2;\nend\nm=nargout(@dm);",
              "m")[0, 0] == 2
      and val("function [a,b]=dm(x)\n a=x; b=2;\nend\nn=nargin('dm');",
              "n")[0, 0] == 1
      and val("n=nargin(@sqrt);", "n")[0, 0] == 1)
try:
    run_source("f=@(x) x; y=f(1,2);")
    check("anonymous wrong arg count error", False)
except EvalError as e:
    check("anonymous wrong arg count error", "تابع بی‌نام" in str(e))
try:
    run_source("y=nargin();")
    check("nargin outside function error", False)
except EvalError as e:
    check("nargin outside function error", "درون تابع" in str(e))
try:
    run_source("function y=f(x)\n y=x;\nend\n[a,b]=f(1);")
    check("too many outputs requested error", False)
except EvalError as e:
    check("too many outputs requested error", "خروجی دارد" in str(e))

# --- strings: concatenation with +, sprintf/fprintf, string builtins
check("string concat 'a'+'b' and ['ab' 'cd']",
      val("s='a'+'b';", "s") == "ab"
      and val("s=['ab' 'cd' 'e'];", "s") == "abcde")
check("string + scalar number formats it in",
      val("s='n='+3;", "s") == "n=3"
      and val("s=3+' items';", "s") == "3 items")
check("escaped quotes '' and \"\" (double quotes are string)",
      val("s='it''s';", "s") == "it's"
      and val('s=char("say ""hi""");', "s") == 'say "hi"')
check("transpose then string on one line B=A'; s='hi'",
      np.allclose(val("A=[1 2;3 4]; B=A'; s='hi';", "B"), [[1, 3], [2, 4]])
      and val("A=[1 2;3 4]; B=A'; s='hi';", "s") == "hi")
check("string comparison == and ~=",
      val("x=('abc'=='abc');", "x")[0, 0] == 1
      and val("x=('abc'~='abd');", "x")[0, 0] == 1
      and val("x=('abc'=='abd');", "x")[0, 0] == 0)
check("length/size/isempty/ischar of string",
      val("n=length('hello');", "n")[0, 0] == 5
      and np.allclose(val("z=size('hello');", "z"), [[1, 5]])
      and val("e=isempty('');", "e")[0, 0] == 1
      and val("c=ischar('x');", "c")[0, 0] == 1)
check("sprintf %d %s %c and %%.2f rounding",
      val("s=sprintf('%d-%s-%c',5,'x',65);", "s") == "5-x-A"
      and val("s=sprintf('Q=%.2f',707.10678);", "s") == "Q=707.11"
      and val("s=sprintf('100%%');", "s") == "100%")
check("sprintf width/flags %05d and %-4s",
      val("s=sprintf('%05d|%-4s|',42,'ab');", "s") == "00042|ab  |")
check("sprintf recycles format over a vector",
      val("s=sprintf('%d ',[1 2 3]);", "s") == "1 2 3 ")
check("sprintf escape \\n is a real newline",
      val(r"s=sprintf('a\nb');", "s") == "a\nb")
check("fprintf prints and returns character count",
      run_source(r"n=fprintf('hi %d\n',7);").output == ["hi 7"]
      and val(r"n=fprintf('hi %d\n',7);", "n")[0, 0] == 5)
check("num2str plain and with format, str2double",
      val("s=num2str(3.5);", "s") == "3.5"
      and val("s=num2str(3.14159,'%.2f');", "s") == "3.14"
      and val("x=str2double('2.5');", "x")[0, 0] == 2.5)
check("strcmp/strcmpi/strcat/lower/upper/strtrim",
      val("x=strcmp('a','a');", "x")[0, 0] == 1
      and val("x=strcmpi('A','a');", "x")[0, 0] == 1
      and val("s=strcat('ab ','cd');", "s") == "abcd"
      and val("s=upper('ab');", "s") == "AB"
      and val("s=strtrim('  x  ');", "s") == "x")
check("indexed string assignment s(2)='a', s(end+1)='!'",
      val("s='hello'; s(2)='a';", "s") == "hallo"
      and val("s='hi'; s(end+1)='!';", "s") == "hi!")
check("for over a string iterates characters",
      val("s=''; for c='ab'\n s=s+c;\nend", "s") == "ab")
check("nargin(@sprintf) is -1 (variadic)",
      val("n=nargin(@sprintf);", "n")[0, 0] == -1)
try:
    run_source("s='a'-'b';")
    check("string minus rejected in Persian", False)
except EvalError as e:
    check("string minus rejected in Persian", "روی رشته" in str(e))
try:
    run_source("s=sprintf('%d');")
    check("sprintf missing argument error", False)
except EvalError as e:
    check("sprintf missing argument error", "ورودی کم" in str(e))
try:
    run_source("s=['a' 1];")
    check("mixed string/number matrix rejected", False)
except EvalError as e:
    check("mixed string/number matrix rejected", "نمی‌نشینند" in str(e))

# --- IE toolbox 2: CPM/PERT, hand-computed
# Activities 1..4, durations 3/2/4/2; 2 and 3 after 1, 4 after 2 and 3.
# Forward:  1:0-3  2:3-5  3:3-7  4:7-9   -> project 9
# Backward: 4:7-9  2:5-7 (slack 2)  3:3-7  1:0-3 -> critical path 1-3-4
CPM_TABLE = [[0, 3, 0, 3, 0, 1], [3, 5, 5, 7, 2, 0],
             [3, 7, 3, 7, 0, 1], [7, 9, 7, 9, 0, 1]]
tbl, total, path = ie_cpm([3, 2, 4, 2], [[0, 0], [1, 0], [1, 0], [2, 3]])
check("cpm python API table [ES EF LS LF slack critical]",
      np.allclose(tbl, CPM_TABLE))
check("cpm python API duration and critical path",
      total == 9 and path == [1, 3, 4])
CPM_SRC = "[tbl,T,path]=cpm([3 2 4 2],[0 0;1 0;1 0;2 3]);"
check("cpm from language, three outputs",
      np.allclose(val(CPM_SRC, "tbl"), CPM_TABLE)
      and val(CPM_SRC, "T")[0, 0] == 9
      and np.allclose(val(CPM_SRC, "path"), [[1, 3, 4]]))
check("cpm single output is the table, column durations work",
      np.allclose(val("tbl=cpm([3;2;4;2],[0 0;1 0;1 0;2 3]);", "tbl"),
                  CPM_TABLE))
# two parallel critical paths (1-2 and 1-3 both 5): both marked critical,
# the returned path is one of them
tbl, total, path = ie_cpm([2, 3, 3], [[0], [1], [1]])
check("cpm parallel critical paths all marked",
      total == 5 and np.allclose(tbl[:, 5], [1, 1, 1])
      and path in ([1, 2], [1, 3]))
# zero-duration milestone at the end stays on the path; a lone activity
# with no predecessors is its own critical path
check("cpm milestone and single activity",
      ie_cpm([3, 0], [[0], [1]])[2] == [1, 2]
      and ie_cpm([5], [[0]])[1:] == (5.0, [1])
      and np.allclose(ie_cpm([5], [[0]])[0], [[0, 5, 0, 5, 0, 1]]))
for bad, why in [(([-1, 2], [[0], [1]]), "negative duration"),
                 (([1, 1], [[2], [1]]), "cycle"),
                 (([1, 1], [[0], [2]]), "self predecessor"),
                 (([1, 1], [[0], [3]]), "predecessor out of range"),
                 (([1, 1], [[0]]), "predecessor rows != activities")]:
    try:
        ie_cpm(*bad)
        check(f"cpm rejects {why}", False)
    except ValueError:
        check(f"cpm rejects {why}", True)
# PERT chain 1->2: te1=(1+8+3)/6=2 var1=(2/6)^2=1/9;
# te2=(2+12+10)/6=4 var2=(8/6)^2=16/9; T=6, sigma=sqrt(17/9)
tbl, total, path, sigma = ie_pert([1, 2], [2, 3], [3, 10], [[0], [1]])
check("pert python API table [te var ES EF LS LF slack critical]",
      np.allclose(tbl, [[2, 1 / 9, 0, 2, 0, 2, 0, 1],
                        [4, 16 / 9, 2, 6, 2, 6, 0, 1]]))
check("pert duration, path and sigma=sqrt(17)/3",
      total == 6 and path == [1, 2]
      and abs(sigma - 17 ** 0.5 / 3) < 1e-12)
PERT_SRC = "[tbl,T,path,sigma]=pert([1 2],[2 3],[3 10],[0;1]);"
check("pert from language, four outputs",
      val(PERT_SRC, "T")[0, 0] == 6
      and np.allclose(val(PERT_SRC, "path"), [[1, 2]])
      and abs(val(PERT_SRC, "sigma")[0, 0] - 17 ** 0.5 / 3) < 1e-12)
# PERT with slack: activity 2 (te=1) hangs off 1 beside the critical 3
# (te=4): a=m=b gives te=duration, var=0, so 2 has slack 3, sigma 0
tbl, total, path, sigma = ie_pert([2, 1, 4], [2, 1, 4], [2, 1, 4],
                                  [[0], [1], [1]])
check("pert slack on non-critical branch, sigma 0 when a=m=b",
      total == 6 and path == [1, 3] and sigma == 0
      and tbl[1, 6] == 3 and tbl[1, 7] == 0)
try:
    ie_pert([3], [2], [4], [[0]])
    check("pert rejects a > m", False)
except ValueError:
    check("pert rejects a > m", True)
check("nargin/nargout of cpm and pert, handle with two outputs",
      val("n=nargin(@cpm);", "n")[0, 0] == 2
      and val("n=nargout(@cpm);", "n")[0, 0] == 3
      and val("n=nargout(@pert);", "n")[0, 0] == 4
      and val("h=@cpm; [tbl,T]=h([3 2],[0;1]);", "T")[0, 0] == 5)
try:
    run_source("[a,b,c,d]=cpm([1],[0]);")
    check("cpm too many outputs error", False)
except EvalError as e:
    check("cpm too many outputs error", "خروجی دارد" in str(e))
try:
    run_source("tbl=cpm([1 1],[2;1]);")
    check("cpm cycle error from language in Persian", False)
except EvalError as e:
    check("cpm cycle error from language in Persian", "دور دارد" in str(e))

# --- IE toolbox 3: inventory (ROP, variable demand, EPQ), hand-computed
# ROP deterministic: d=50/day, L=4 days -> 200, no safety stock.
# Variable demand: sigma=10/day, z=1.65 -> safety = 1.65*10*sqrt(4) = 33,
# ROP = 200 + 33 = 233. Quadrupling L to 16 only doubles safety (sqrt),
# while the mean part quadruples: 800 + 66 = 866.
check("rop python API deterministic d*L, zero safety stock",
      ie_rop(50, 4) == (200.0, 0.0))
check("rop python API variable demand 233 = 200 + 33 safety",
      np.allclose(ie_rop(50, 4, 10, 1.65), (233.0, 33.0)))
check("rop safety stock scales with sqrt(L), mean part with L",
      np.allclose(ie_rop(50, 16, 10, 1.65), (866.0, 66.0)))
check("rop from language, two-arg single output and four-arg two outputs",
      val("r=rop(50,4);", "r")[0, 0] == 200
      and val("[r,ss]=rop(50,4,10,1.65);", "r")[0, 0] == 233
      and val("[r,ss]=rop(50,4,10,1.65);", "ss")[0, 0] == 33)
for bad, why in [((-50, 4), "negative demand rate"),
                 ((50, -4), "negative lead time"),
                 ((50, 4, -10, 1.65), "negative sigma"),
                 ((50, 4, 10, -1.65), "negative z"),
                 (([50, 60], 4), "vector demand rate")]:
    try:
        ie_rop(*bad)
        check(f"rop rejects {why}", False)
    except ValueError:
        check(f"rop rejects {why}", True)
try:
    run_source("r=rop(50,4,10);")
    check("rop three inputs error in Persian", False)
except EvalError as e:
    check("rop three inputs error in Persian", "دو یا چهار ورودی" in str(e))
try:
    run_source("[a,b,c]=rop(50,4);")
    check("rop too many outputs error", False)
except EvalError as e:
    check("rop too many outputs error", "خروجی دارد" in str(e))
# EPQ: D=10000/yr, S=15, H=2, p=100/day, d=40/day -> 1-d/p = 0.6,
# Q* = sqrt(2*10000*15/(2*0.6)) = sqrt(250000) = 500,
# Imax = 500*0.6 = 300, cost = (10000/500)*15 + (300/2)*2 = 300+300 = 600.
check("epq python API Q=500 Imax=300 cost=600",
      np.allclose(ie_epq(10000, 15, 2, 100, 40), (500.0, 300.0, 600.0)))
check("epq from language, three outputs and single output is Q",
      val("[Q,Imax,TC]=epq(10000,15,2,100,40);", "Q")[0, 0] == 500
      and val("[Q,Imax,TC]=epq(10000,15,2,100,40);", "Imax")[0, 0] == 300
      and val("[Q,Imax,TC]=epq(10000,15,2,100,40);", "TC")[0, 0] == 600
      and val("Q=epq(10000,15,2,100,40);", "Q")[0, 0] == 500)
# EPQ is EOQ stretched by 1/sqrt(1-d/p); at Q* setup cost = holding cost
_q, _imax, _tc = ie_epq(8000, 50, 4, 90, 30)
check("epq = eoq/sqrt(1-d/p), setup cost equals holding cost at Q*",
      abs(_q - ie_eoq(8000, 50, 4) / (1 - 30 / 90) ** 0.5) < 1e-9
      and abs((8000 / _q) * 50 - (_imax / 2) * 4) < 1e-9)
for bad, why in [((10000, 15, 2, 40, 40), "p == d"),
                 ((10000, 15, 2, 30, 40), "p < d"),
                 ((10000, 15, -2, 100, 40), "negative holding cost"),
                 ((0, 15, 2, 100, 40), "zero annual demand")]:
    try:
        ie_epq(*bad)
        check(f"epq rejects {why}", False)
    except ValueError:
        check(f"epq rejects {why}", True)
try:
    run_source("Q=epq(10000,15,2,40,40);")
    check("epq p<=d error from language in Persian", False)
except EvalError as e:
    check("epq p<=d error from language in Persian",
          "نرخ تولید باید از نرخ تقاضا بزرگ‌تر باشد" in str(e))
check("nargin/nargout of rop and epq, handle with two outputs",
      val("n=nargin(@rop);", "n")[0, 0] == -1
      and val("n=nargout(@rop);", "n")[0, 0] == 2
      and val("n=nargin(@epq);", "n")[0, 0] == 5
      and val("n=nargout(@epq);", "n")[0, 0] == 3
      and val("h=@epq; [Q,Imax]=h(10000,15,2,100,40);", "Imax")[0, 0] == 300)

# --- IE toolbox 4: demand forecasting (moving average, exp. smoothing)
# movavg k=2 on [10 12 14 16]: forecasts for periods 3,4,5 are
# (10+12)/2=11, (12+14)/2=13, (14+16)/2=15; scored errors |14-11|=3 and
# |16-13|=3, so MAE = RMSE = 3.
_f, _mae, _rmse = ie_movavg([10, 12, 14, 16], 2)
check("movavg python API forecasts 11 13 15, MAE=RMSE=3",
      np.allclose(_f, [[11, 13, 15]]) and _mae == 3 and _rmse == 3)
# k=3: forecasts (10+12+14)/3=12 for period 4, (12+14+16)/3=14 next;
# one scored error |16-12|=4.
_f, _mae, _rmse = ie_movavg([10, 12, 14, 16], 3)
check("movavg k=3 forecasts 12 14, MAE=4",
      np.allclose(_f, [[12, 14]]) and _mae == 4 and _rmse == 4)
# k=1 is the naive forecast (next = last actual); k=n averages all
# history and has no scored period, so MAE/RMSE are NaN.
_f, _mae, _rmse = ie_movavg([10, 12, 14], 1)
check("movavg k=1 naive forecast, errors 2 and 2",
      np.allclose(_f, [[10, 12, 14]]) and _mae == 2 and _rmse == 2)
_f, _mae, _rmse = ie_movavg([10, 12, 14, 16], 4)
check("movavg k=n single forecast 13, MAE/RMSE NaN",
      np.allclose(_f, [[13]]) and np.isnan(_mae) and np.isnan(_rmse))
check("movavg column demand gives column forecasts",
      ie_movavg(np.array([[10.0], [12.0], [14.0], [16.0]]), 2)[0].shape
      == (3, 1))
check("movavg from language, three outputs and f(end) is next period",
      np.allclose(val("[f,mae,rmse]=movavg([10 12 14 16],2);", "f"),
                  [[11, 13, 15]])
      and val("[f,mae,rmse]=movavg([10 12 14 16],2);", "mae")[0, 0] == 3
      and val("f=movavg([10 12 14 16],2);x=f(end);", "x")[0, 0] == 15)
for bad, why in [(([10, 12], 0), "zero window"),
                 (([10, 12], 3), "window longer than history"),
                 (([10, 12, 14], 2.5), "fractional window"),
                 (([10, -1, 14], 2), "negative demand"),
                 (([[10, 12], [14, 16]], 2), "matrix demand")]:
    try:
        ie_movavg(*bad)
        check(f"movavg rejects {why}", False)
    except ValueError:
        check(f"movavg rejects {why}", True)
try:
    run_source("f=movavg([10 12]);")
    check("movavg one input error in Persian", False)
except EvalError as e:
    check("movavg one input error in Persian", "دو ورودی" in str(e))
try:
    run_source("[a,b,c,d]=movavg([10 12],2);")
    check("movavg too many outputs error", False)
except EvalError as e:
    check("movavg too many outputs error", "خروجی دارد" in str(e))
# expsmooth alpha=0.5 on [10 12 14]: F2=10 (seed), F3=.5*12+.5*10=11,
# F4=.5*14+.5*11=12.5; scored errors 2 and 3 -> MAE 2.5,
# RMSE sqrt((4+9)/2)=sqrt(6.5).
_f, _mae, _rmse = ie_expsmooth([10, 12, 14], 0.5)
check("expsmooth python API forecasts 10 11 12.5, MAE 2.5 RMSE sqrt(6.5)",
      np.allclose(_f, [[10, 11, 12.5]]) and _mae == 2.5
      and abs(_rmse - 6.5 ** 0.5) < 1e-12)
check("expsmooth alpha=1 is naive, constant demand stays constant",
      np.allclose(ie_expsmooth([10, 12, 14], 1)[0], [[10, 12, 14]])
      and np.allclose(ie_expsmooth([7, 7, 7, 7], 0.3)[0],
                      [[7, 7, 7, 7]])
      and ie_expsmooth([7, 7, 7], 0.3)[1] == 0)
# smaller alpha reacts slower: on a jump 10 -> 20, alpha .2 forecasts
# .2*20+.8*10=12 next, alpha .8 forecasts .8*20+.2*10=18
check("expsmooth smaller alpha reacts slower to a jump",
      ie_expsmooth([10, 20], 0.2)[0][0, -1] == 12
      and ie_expsmooth([10, 20], 0.8)[0][0, -1] == 18)
_f, _mae, _rmse = ie_expsmooth([42], 0.5)
check("expsmooth single period forecasts itself, MAE/RMSE NaN",
      np.allclose(_f, [[42]]) and np.isnan(_mae) and np.isnan(_rmse))
check("expsmooth from language, column in column out",
      np.allclose(val("[f,mae]=expsmooth([10;12;14],0.5);", "f"),
                  [[10], [11], [12.5]])
      and val("[f,mae]=expsmooth([10 12 14],0.5);", "mae")[0, 0] == 2.5)
for bad, why in [(([10, 12], 0), "alpha zero"),
                 (([10, 12], 1.5), "alpha above one"),
                 (([10, 12], -0.2), "negative alpha"),
                 (([10, -1], 0.5), "negative demand")]:
    try:
        ie_expsmooth(*bad)
        check(f"expsmooth rejects {why}", False)
    except ValueError:
        check(f"expsmooth rejects {why}", True)
try:
    run_source("f=expsmooth([10 12],2);")
    check("expsmooth bad alpha error from language in Persian", False)
except EvalError as e:
    check("expsmooth bad alpha error from language in Persian",
          "ضریب هموارسازی" in str(e))
check("nargin/nargout of movavg and expsmooth, handle with two outputs",
      val("n=nargin(@movavg);", "n")[0, 0] == 2
      and val("n=nargout(@movavg);", "n")[0, 0] == 3
      and val("n=nargin(@expsmooth);", "n")[0, 0] == 2
      and val("n=nargout(@expsmooth);", "n")[0, 0] == 3
      and val("h=@expsmooth; [f,mae]=h([10 12 14],0.5);", "mae")[0, 0]
      == 2.5)

# --- IE toolbox 5: quality control (X-bar / R control limits)
# Subgroups [10 12; 11 13; 9 11]: means 11, 12, 10 (grand mean 11),
# ranges all 2 (R-bar 2). n=2 constants A2=1.880, D3=0, D4=3.267,
# d2=1.128, so X-bar limits are 11 +/- 3.76, R limits [0, 6.534] and
# sigma = 2/1.128. Nothing is out of control.
_tbl, _xlim, _rlim, _sigma = ie_xbarr([[10, 12], [11, 13], [9, 11]])
check("xbarr python API table, limits and sigma (n=2)",
      np.allclose(_tbl, [[11, 2, 0, 0], [12, 2, 0, 0], [10, 2, 0, 0]])
      and np.allclose(_xlim, [[7.24, 11, 14.76]])
      and np.allclose(_rlim, [[0, 2, 6.534]])
      and abs(_sigma - 2 / 1.128) < 1e-12)
# n=5 constants A2=0.577, D4=2.114, d2=2.326: two subgroups
# [8 9 10 11 12] have mean 10 and range 4, so X-bar limits are
# 10 +/- 0.577*4 = [7.692, 12.308], R UCL is 2.114*4 = 8.456.
_tbl, _xlim, _rlim, _sigma = ie_xbarr([[8, 9, 10, 11, 12]] * 2)
check("xbarr n=5 constants A2/D4/d2",
      np.allclose(_xlim, [[7.692, 10, 12.308]])
      and np.allclose(_rlim, [[0, 4, 8.456]])
      and abs(_sigma - 4 / 2.326) < 1e-12)
# A shifted subgroup: means 11, 12, 10, 21 give grand mean 13.5 and
# R-bar 2, so X-bar limits are 13.5 +/- 3.76 = [9.74, 17.26]; only
# the last subgroup's mean is out, ranges stay in.
_tbl, _xlim, _rlim, _sigma = ie_xbarr(
    [[10, 12], [11, 13], [9, 11], [20, 22]])
check("xbarr flags out-of-control subgroup mean only",
      np.allclose(_xlim, [[9.74, 13.5, 17.26]])
      and np.allclose(_tbl[:, 2], [0, 0, 0, 1])
      and np.allclose(_tbl[:, 3], [0, 0, 0, 0]))
# A wild range: nine subgroups of range 2 plus [5 25] (range 20,
# mean 15) give R-bar 3.8 and R UCL 3.267*3.8 = 12.4146, so only the
# last range is out; its mean stays inside 11.4 +/- 1.880*3.8.
_tbl, _xlim, _rlim, _sigma = ie_xbarr([[10, 12]] * 9 + [[5, 25]])
check("xbarr flags out-of-control range only",
      abs(_rlim[0, 2] - 12.4146) < 1e-9
      and np.allclose(_tbl[:, 3], [0] * 9 + [1])
      and np.allclose(_tbl[:, 2], [0] * 10))
# Constant process: R-bar 0 collapses every limit onto the centre
# line, points on a limit are not out, sigma is 0.
_tbl, _xlim, _rlim, _sigma = ie_xbarr([[5, 5], [5, 5]])
check("xbarr constant process, on-limit is not out",
      np.allclose(_xlim, [[5, 5, 5]]) and np.allclose(_rlim, [[0, 0, 0]])
      and _sigma == 0 and np.allclose(_tbl[:, 2:], 0))
check("xbarr from language, four outputs and single-output table",
      np.allclose(
          val("[t,xl,rl,s]=xbarr([10 12;11 13;9 11]);", "xl"),
          [[7.24, 11, 14.76]])
      and np.allclose(
          val("[t,xl,rl,s]=xbarr([10 12;11 13;9 11]);", "rl"),
          [[0, 2, 6.534]])
      and abs(val("[t,xl,rl,s]=xbarr([10 12;11 13;9 11]);",
                  "s")[0, 0] - 2 / 1.128) < 1e-12
      and val("t=xbarr([10 12;11 13;9 11]);x=t(2,1);", "x")[0, 0] == 12)
for bad, why in [([[10], [12]], "subgroup size one"),
                 ([[1] * 11, [2] * 11], "subgroup size eleven"),
                 ([[10, 12]], "single subgroup"),
                 ([10, 12, 14], "plain vector"),
                 ([[10, float("inf")], [11, 13]], "non-finite value"),
                 ("abc", "string data")]:
    try:
        ie_xbarr(bad)
        check(f"xbarr rejects {why}", False)
    except ValueError:
        check(f"xbarr rejects {why}", True)
try:
    run_source("t=xbarr([10;12;14]);")
    check("xbarr size-one error from language in Persian", False)
except EvalError as e:
    check("xbarr size-one error from language in Persian",
          "زیرگروه" in str(e))
try:
    run_source("t=xbarr([10 12;11 13],[1 2]);")
    check("xbarr two inputs error in Persian", False)
except EvalError as e:
    check("xbarr two inputs error in Persian", "یک ورودی" in str(e))
try:
    run_source("[a,b,c,d,e]=xbarr([10 12;11 13]);")
    check("xbarr too many outputs error", False)
except EvalError as e:
    check("xbarr too many outputs error", "خروجی دارد" in str(e))
check("nargin/nargout of xbarr, handle with two outputs",
      val("n=nargin(@xbarr);", "n")[0, 0] == 1
      and val("n=nargout(@xbarr);", "n")[0, 0] == 4
      and np.allclose(
          val("h=@xbarr; [t,xl]=h([10 12;11 13;9 11]);", "xl"),
          [[7.24, 11, 14.76]]))

# --- ASCII plotting
# Diagonal (0,0)->(1,1) on an 11x5 canvas: markers at the corners,
# y ticks 1 / 0.5 / 0, x ticks 0 and 1 under the axis ends.
_lines = ascii_plot([([0, 1], [0, 1], "*", "solid")], width=11, height=5)
check("ascii_plot diagonal corners, axis and ticks",
      _lines[0] == "  1 |" + " " * 9 + ".*"
      and _lines[2].startswith("0.5 |")
      and _lines[4].startswith("  0 |*")
      and _lines[5] == "    +" + "-" * 11
      and _lines[6] == "    0" + " " * 10 + "1")
_out = run_source("plot([1 3 2]);").output
check("plot(y) against 1..n with tick labels",
      any(line.startswith("3 |") for line in _out)
      and _out[-1].split() == ["1", "3"]
      and sum(line.count("*") for line in _out) == 3)
_out = run_source(
    "plot([0 1 2],[0 1 4]); title('growth'); xlabel('time');").output
check("title/xlabel after plot, MATLAB order",
      _out[0].strip() == "growth" and _out[-1].strip() == "time")
_out = run_source("plot([1 2]); ylabel('cost');").output
check("ylabel drawn vertically",
      [line[0] for line in _out if line and line[0] in "cost"]
      == list("cost"))
_out = run_source("plot([1 3 2 4],'o');").output
check("marker-only style: o markers, no interpolation dots",
      sum(line.count("o") for line in _out) == 4
      and not any("." in line.split("|", 1)[-1] for line in _out))
_solid = run_source("plot(1:10,(1:10).^2);").output
_dashed = run_source("plot(1:10,(1:10).^2,'--');").output
check("dashed style interpolates sparser than solid",
      0 < sum(line.count(".") for line in _dashed)
      < sum(line.count(".") for line in _solid))
_out = run_source("plot([1 4;2 3;3 2]);").output
check("plot(Y) draws one series per column, cycling markers",
      any("*" in line for line in _out)
      and any("o" in line for line in _out))
_out = run_source("plot([1 2],[1 2],[1 2],[2 1],'o');").output
check("plot x,y pairs with per-pair style",
      any("*" in line for line in _out)
      and any("o" in line for line in _out))
_axes = lambda out: sum("+---" in line for line in out)
check("second plot replaces, hold('on') overlays, clf discards",
      _axes(run_source("plot([1 2]); plot([2 1]);").output) == 2
      and _axes(run_source(
          "plot([1 2]); hold('on'); plot([2 1]);").output) == 1
      and run_source("plot([1 2]); clf();").output == []
      and run_source("title('alone');").output == [])
_out = run_source("plot([1 3 2]); grid('on');").output
check("grid('on') draws dotted gridlines",
      any(line.split("|", 1)[-1].count(".") > 30 for line in _out))
_lines = ascii_plot([([1, 2, 3], [1, float("nan"), 3], "*", "solid")],
                    width=21, height=7)
check("NaN is a gap: two markers, no line across",
      sum(line.count("*") for line in _lines) == 2
      and not any("." in line.split("|", 1)[-1] for line in _lines))
try:
    ascii_plot([([1, 2], [1, float("inf")], "*", "solid")])
    check("ascii_plot rejects infinite value", False)
except ValueError:
    check("ascii_plot rejects infinite value", True)
_out = run_source("plot([5 5 5]);").output
check("constant series expands the y range around the value",
      any(line.startswith("6 |") for line in _out)
      and any(line.startswith("4 |") for line in _out))
check("single point and column vectors plot",
      any("*" in line for line in run_source("plot(3);").output)
      and any("*" in line for line in
              run_source("plot([1;2;3],[3;2;1]);").output))
_out = run_source("plot([-2, -1],[-5 5]);").output
check("negative ranges label their ticks",
      any(line.strip().startswith("5 |") for line in _out)
      and any(line.strip().startswith("-5 |") for line in _out)
      and _out[-1].split() == ["-2", "-1"])
_out = run_source(
    "function draw()\n plot([1 2]);\nend\ndraw(); title('from fn');"
).output
check("plot inside a user function, title outside",
      _out[0].strip() == "from fn"
      and any("*" in line for line in _out))
for _src, _why, _frag in [
        ("plot([1 2],[1 2 3]);", "length mismatch", "باید برابر"),
        ("plot([1 2],[1 2;3 4;5 6]);", "Y rows mismatch", "نمی‌خواند"),
        ("plot();", "no inputs", "دست‌کم یک ورودی"),
        ("plot([1 2],'q');", "bad style", "سبک خط نامعتبر"),
        ("title(3);", "title needs a string", "یک رشته می‌خواهد"),
        ("hold('maybe');", "hold needs on/off", "'on' یا 'off'")]:
    try:
        run_source(_src)
        check(f"plot rejects {_why}", False)
    except EvalError as e:
        check(f"plot rejects {_why}", _frag in str(e))
check("nargin/nargout of plot and title",
      val("n=nargin(@plot);", "n")[0, 0] == -1
      and val("n=nargout(@plot);", "n")[0, 0] == 0
      and val("n=nargin(@title);", "n")[0, 0] == 1)

# --- readmatrix: CSV/text input
_tmp = tempfile.mkdtemp(prefix="taraz-csv-")


def _csv(name, text):
    path = os.path.join(_tmp, name)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return path


_p = _csv("basic.csv", "demand,cost\n10,2.5\n20,3.5\n")
check("readmatrix skips a heading row",
      np.allclose(val(f"A=readmatrix('{_p}');", "A"),
                  [[10, 2.5], [20, 3.5]]))
check("read_matrix python API, no heading",
      np.allclose(read_matrix(_csv("plain.csv", "1,2\n3,4\n")),
                  [[1, 2], [3, 4]]))
check("semicolon file with decimal commas auto-detected",
      np.allclose(read_matrix(_csv("eu.csv", "a;b\n1,5;2,5\n3,5;4\n")),
                  [[1.5, 2.5], [3.5, 4]]))
check("tab and pipe delimiters auto-detected",
      np.allclose(read_matrix(_csv("t.tsv", "1\t2\n3\t4\n")),
                  [[1, 2], [3, 4]])
      and np.allclose(read_matrix(_csv("p.txt", "1|2\n3|4\n")),
                      [[1, 2], [3, 4]]))
_m = read_matrix(_csv("ws.txt", "1 2 3\n4 5\n"))
check("whitespace text, ragged row padded with NaN",
      _m.shape == (2, 3) and _m[1, 0] == 4 and np.isnan(_m[1, 2]))
_m = read_matrix(_csv("holes.csv", '1,,x\n"7",8,9\n'))
check("empty and text cells become NaN, quoted numbers read",
      _m[0, 0] == 1 and np.isnan(_m[0, 1]) and np.isnan(_m[0, 2])
      and np.allclose(_m[1], [7, 8, 9]))
check("BOM and CRLF line endings",
      np.allclose(read_matrix(_csv("bom.csv", "\ufeffh1,h2\r\n5,6\r\n")),
                  [[5, 6]]))
_p = _csv("semi.csv", "1.5;2.5\n3.5;4.5\n")
check("explicit Delimiter and DecimalSeparator options",
      np.allclose(val(
          f"A=readmatrix('{_p}','Delimiter','semicolon',"
          "'DecimalSeparator','.');", "A"), [[1.5, 2.5], [3.5, 4.5]]))
_p = _csv("titled.csv", "999,999\nx,y\n1,2\n")
check("NumHeaderLines skips lines before heading detection",
      np.allclose(val(f"A=readmatrix('{_p}','NumHeaderLines',2);", "A"),
                  [[1, 2]]))
_p = _csv("grid.csv", "1,2,3\n4,5,6\n7,8,9\n")
check("Range option takes a 1-based submatrix",
      np.allclose(val(f"A=readmatrix('{_p}','Range',[2 2 3 3]);", "A"),
                  [[5, 6], [8, 9]]))
check("single column, single row and single value shapes",
      read_matrix(_csv("col.csv", "demand\n5\n6\n")).shape == (2, 1)
      and read_matrix(_csv("row.csv", "5,6,7\n")).shape == (1, 3)
      and read_matrix(_csv("one.csv", "42\n")).shape == (1, 1))
_p = _csv("empty.csv", "")
check("empty and headings-only files give an empty matrix",
      read_matrix(_p).shape == (0, 0)
      and read_matrix(_csv("head.csv", "a,b\n")).shape == (0, 0)
      and val(f"e=isempty(readmatrix('{_p}'));", "e")[0, 0] == 1)
_m = read_matrix(_csv("sci.csv", "1e3,-2.5E-2\nInf,-Inf\nNaN,0\n"))
check("scientific notation, Inf and NaN cells",
      _m[0, 0] == 1000 and _m[0, 1] == -0.025
      and np.isinf(_m[1, 0]) and np.isinf(_m[1, 1]) and _m[1, 1] < 0
      and np.isnan(_m[2, 0]))
check("disp prints NaN and Inf instead of crashing",
      run_source("disp([1 2;3 4])").output == ["1  2\n3  4"]
      and "NaN" in run_source(
          f"disp(readmatrix('{_csv('n.csv', '1,x\n')}'))").output[0])
_p = _csv("demand.csv", "demand\n10\n20\n30\n40\n")
check("read demand feeds movavg: next period is mean of last 2",
      val(f"d=readmatrix('{_p}'); f=movavg(d,2); x=f(end);",
          "x")[0, 0] == 35)
_cwd = os.getcwd()
try:
    os.chdir(_tmp)
    _rel = val("A=readmatrix('basic.csv');", "A")
finally:
    os.chdir(_cwd)
check("relative path resolves against the working directory",
      np.allclose(_rel, [[10, 2.5], [20, 3.5]]))
try:
    run_source("A=readmatrix('/nonexistent-dir/x.csv');")
    check("missing file error in Persian", False)
except EvalError as e:
    check("missing file error in Persian", "فایل پیدا نشد" in str(e))
for _src, _why, _frag in [
        ("A=readmatrix();", "no file name", "نام فایل می‌خواهد"),
        ("A=readmatrix(3);", "numeric file name", "باید رشته باشد"),
        (f"A=readmatrix('{_p}','Delimiter');", "unpaired option",
         "جفت نام-مقدار"),
        (f"A=readmatrix('{_p}','Bogus',1);", "unknown option",
         "گزینهٔ ناشناخته"),
        (f"A=readmatrix('{_p}','Delimiter','::');", "bad delimiter",
         "یک نویسه"),
        (f"A=readmatrix('{_p}','DecimalSeparator',';');",
         "bad decimal separator", "DecimalSeparator"),
        (f"A=readmatrix('{_p}','NumHeaderLines',-1);",
         "negative header lines", "NumHeaderLines"),
        (f"A=readmatrix('{_p}','Range',[3 1 2 2]);", "backwards range",
         "Range باید"),
        (f"A=readmatrix('{_p}','Range',[9 1 9 1]);", "range past data",
         "بیرون از داده")]:
    try:
        run_source(_src)
        check(f"readmatrix rejects {_why}", False)
    except EvalError as e:
        check(f"readmatrix rejects {_why}", _frag in str(e))
check("nargin/nargout of readmatrix, handle reads the file",
      val("n=nargin(@readmatrix);", "n")[0, 0] == -1
      and val("n=nargout(@readmatrix);", "n")[0, 0] == 1
      and np.allclose(val(f"h=@readmatrix; A=h('{_p}');", "A"),
                      [[10], [20], [30], [40]]))

check("semicolon suppresses printed result, newline shows it",
      run_source("sqrt(16);").output == []
      and run_source("sqrt(16)").output == ["4"]
      and run_source(r"fprintf('hi\n');").output == ["hi"])

# --- REPL: interactive session with history
_r = ReplSession()
check("repl assignment echoes, variables persist, ans is set",
      _r.feed("x = 3") == ["x =\n    3"]
      and _r.feed("x + 1") == ["ans =\n    4"]
      and _r.interp.env["ans"][0, 0] == 4
      and _r.interp.env["x"][0, 0] == 3)
check("repl semicolon suppresses echo but ans still updates",
      _r.feed("y = 5;") == [] and _r.feed("y * 2;") == []
      and _r.interp.env["ans"][0, 0] == 10)
_r.feed("A = [1 2; 3 4];")
_out = _r.feed("A(1,1) = 9")
check("repl indexed assignment echoes the whole matrix",
      _out == ["A =\n    9  2\n    3  4"]
      and _r.feed("A(1,1) = 8;") == [])
_out = _r.feed("[r, ss] = rop(10, 2, 3, 1.65)")
check("repl multi-output assignment echoes each output",
      len(_out) == 2 and _out[0].startswith("r =\n")
      and _out[1].startswith("ss =\n")
      and _r.feed("[r, ss] = rop(10, 2, 3, 1.65);") == [])
check("repl string echo is quoted, disp does not touch ans",
      _r.feed("s = 'hi'") == ["s =\n    'hi'"]
      and _r.feed("disp(s)") == ["hi"]
      and _r.interp.env["ans"][0, 0] == 10)
check("repl fprintf text comes before the ans echo",
      _r.feed(r"fprintf('n=%d\n', 7)") == ["n=7", "ans =\n    4"])
_out = _r.feed("z = 7; undefined_thing")
check("repl error is reported and the session survives it",
      _out[-1].startswith("خطا:") and "تعریف‌نشده" in _out[-1]
      and _r.interp.env["z"][0, 0] == 7
      and _r.feed("z + 1") == ["ans =\n    8"]
      and _r.feed("x = * 2")[-1].startswith("خطا:")
      and _r.feed("return")[-1].startswith("خطا:")
      and _r.feed("z") == ["ans =\n    7"])
try:
    run_source("return")
    check("top-level return is a readable error, not a crash", False)
except EvalError as e:
    check("top-level return is a readable error, not a crash",
          "return" in str(e))

_r = ReplSession()
_r.feed("total = 0;")
check("repl multi-line for waits for end, then runs",
      _r.feed("for i = 1:4") == [] and _r.waiting
      and _r.feed("    total = total + i;") == [] and _r.waiting
      and _r.feed("end") == [] and not _r.waiting
      and _r.feed("total") == ["ans =\n    10"])
check("repl multi-line if/else and function definition",
      _r.feed("if total > 5") == [] and _r.feed("msg = 'big';") == []
      and _r.feed("else") == [] and _r.feed("msg = 'small';") == []
      and _r.feed("end") == []
      and _r.feed("msg") == ["ans =\n    'big'"]
      and _r.feed("function y = dbl(v)") == []
      and _r.feed("y = 2 * v;") == [] and _r.feed("end") == []
      and _r.feed("dbl(21)") == ["ans =\n    42"])
check("repl zero-output user function called bare still works",
      _r.feed("function greet()") == []
      and _r.feed("disp('hi')") == [] and _r.feed("end") == []
      and _r.feed("greet()") == ["hi"]
      and _r.interp.env["ans"][0, 0] == 42)
check("repl nested blocks need both ends",
      _r.feed("c = 0;") == [] and _r.feed("for i = 1:3") == []
      and _r.feed("if i > 1") == [] and _r.feed("c = c + i;") == []
      and _r.feed("end") == [] and _r.waiting
      and _r.feed("end") == [] and not _r.waiting
      and _r.feed("c") == ["ans =\n    5"])
check("repl_incomplete: blocks, brackets, operators, strings",
      all(repl_incomplete(s) for s in
          ["A = [1 2", "x = 1 +", "x = 1 + ...", "s = 'abc", "if x",
           "function y = f(x)", "@(x)", "disp('hi'", "for i = 1:3"]))
check("repl_incomplete: complete input is not held back",
      not any(repl_incomplete(s) for s in
              ["A(end)", "A(1:end)", "x = A';", "end", "else",
               "x = 1 % comment", "s = 'it''s'", "", "x = 1;"]))
_r = ReplSession()
check("repl matrix, continuation and string across lines",
      _r.feed("A = [1 2") == [] and _r.waiting
      and _r.feed("3 4]") == ["A =\n    1  2\n    3  4"]
      and _r.feed("x = 1 + ...") == [] and _r.waiting
      and _r.feed("2") == ["x =\n    3"]
      and _r.feed("s = 'ab") == [] and _r.waiting
      and _r.feed("c'") == ["s =\n    'abc'"])
check("repl stray end errors at once instead of hanging",
      _r.feed("end")[-1].startswith("خطا:") and not _r.waiting)

_r = ReplSession()
_r.feed("demand = 5;")
_r.feed("A = [1 2; 3 4];")
check("repl who and whos list user variables only",
      _r.feed("who") == ["A  demand"]
      and _r.feed("whos") == ["A            2x2      double",
                              "demand       1x1      double"])
check("repl clear one, clear all, constants come back",
      _r.feed("clear demand") == [] and _r.feed("who") == ["A"]
      and _r.feed("pi = 3;") == [] and _r.feed("clear pi") == []
      and abs(_r.interp.env["pi"][0, 0] - np.pi) < 1e-12
      and _r.feed("clear") == [] and _r.feed("who") == ["متغیری نیست"])
_r.feed("function y = dbl(v)")
_r.feed("y = 2 * v;")
_r.feed("end")
check("repl clear all also drops user functions",
      _r.feed("dbl(2)") == ["ans =\n    4"]
      and _r.feed("clear all") == []
      and _r.feed("dbl(2)")[-1].startswith("خطا:"))
check("repl clc sets the clear flag, completion knows names",
      _r.feed("clc") == [] and _r.clear_screen
      and _r.feed("demand = 5;") == [] and not _r.clear_screen
      and _r.complete("dem", 0) == "demand"
      and _r.complete("sq", 0) == "sqrt"
      and _r.complete("zzz", 0) is None)

_hist_path = os.path.join(_tmp, "taraz_history")
_r = ReplSession(history_path=_hist_path)
_r.feed("x = 1;")
_r.feed("x = 1;")          # consecutive duplicate: recorded once
_r.feed("for i = 1:2")
_r.feed("disp(i)")
_r.feed("end")
check("repl history: entries, dedupe, multi-line as one entry",
      _r.history == ["x = 1;", "for i = 1:2\ndisp(i)\nend"]
      and _r.feed("history")[0].strip() == "1  x = 1;")
_r2 = ReplSession(history_path=_hist_path)
check("repl history survives into the next session",
      _r2.history == _r.history)
_r3 = ReplSession(history_limit=3)
for _line in ["a = 1;", "b = 2;", "c = 3;", "d = 4;"]:
    _r3.feed(_line)
check("repl history is capped at the limit",
      _r3.history == ["b = 2;", "c = 3;", "d = 4;"])

_r = ReplSession()
_r.feed("plot([1 4 2]);")
_r.feed("title('demand');")
_out = _r.feed("x = 1")
check("repl plot waits for title, figure prints before next entry",
      _out[0].strip() == "demand" and _out[-1] == "x =\n    1")
_r = ReplSession()
_r.feed("plot([1 2]);")
_out = _r.feed("drawnow();")
check("drawnow prints the pending figure at once",
      any("*" in line for line in _out)
      and _r.feed("x = 1") == ["x =\n    1"]
      and val("n = nargin(@drawnow);", "n")[0, 0] == 0)
_out = run_source("plot([1 2]); drawnow(); disp('mid')").output
check("drawnow also works inside a script",
      _out[-1] == "mid" and any("*" in line for line in _out[:-1]))
_r = ReplSession()
_r.feed("plot([1 2]);")
_out = _r.feed("exit")
check("repl exit flushes the figure and ends the session",
      _r.done and any("*" in line for line in _out))
_r = ReplSession()
check("repl quit ends the session too",
      _r.feed("quit") == [] and _r.done)


def _fake_input(items, prompts):
    it = iter(items)

    def read(prompt):
        prompts.append(prompt)
        item = next(it, EOFError())
        if isinstance(item, BaseException):
            raise item
        return item
    return read


_prompts, _printed = [], []
_rc = run_repl(input_fn=_fake_input(["x = 2", "x * 3", "exit"], _prompts),
               print_fn=_printed.append, interactive=True)
check("run_repl interactive: banner, >> prompts, echo, exit",
      _rc == 0 and "تراز" in _printed[0]
      and _prompts == [">> ", ">> ", ">> "]
      and _printed[1:] == ["x =\n    2", "ans =\n    6"])
_prompts, _printed = [], []
_rc = run_repl(input_fn=_fake_input(
    [KeyboardInterrupt(), "for i = 1:3", KeyboardInterrupt(),
     "x = 2"], _prompts), print_fn=_printed.append, interactive=False)
check("run_repl piped: no banner or prompts, Ctrl-C cancels entry",
      _rc == 0 and _prompts == ["", "", "", "", ""]
      and _printed == ["", "", "x =\n    2"])
_printed = []
_rc = run_repl(input_fn=_fake_input(["for i = 1:3"], []),
               print_fn=_printed.append, interactive=False)
check("run_repl EOF inside a block reports the unfinished entry",
      _rc == 1 and _printed and "ناتمام" in _printed[-1])

_err = io.StringIO()
with contextlib.redirect_stderr(_err):
    _rc_missing = main(["mr.py", "/nonexistent-dir/x.m"])
    _rc_bogus = main(["mr.py", "--bogus"])
_script = _csv("script.m", "disp(6 * 7)\n")
_out_buf = io.StringIO()
with contextlib.redirect_stdout(_out_buf):
    _rc_script = main(["mr.py", _script])
check("main: missing file and bad flag fail cleanly, script runs",
      _rc_missing == 1 and "پیدا نشد" in _err.getvalue()
      and _rc_bogus == 2 and _rc_script == 0
      and _out_buf.getvalue() == "42\n")

# --- loop speed: fast paths must keep exact semantics, tic/toc, bench
check("fast scalar loop sum 1..1000",
      val("s=0; for i=1:1000\n s=s+i;\nend", "s")[0, 0] == 500500)
check("fast loop: negative step, float step, loop var survives",
      val("s=0; for i=10:-3:1\n s=s+i;\nend", "s")[0, 0] == 22
      and val("s=0; for x=0:0.5:2\n s=s+x;\nend", "s")[0, 0] == 5
      and val("for i=1:3\nend", "i")[0, 0] == 3)
check("empty range loop leaves the variable alone",
      val("i=7; s=0; for i=1:0\n s=s+1;\nend", "i")[0, 0] == 7
      and val("i=7; s=0; for i=5:1\n s=s+1;\nend", "s")[0, 0] == 0)
check("range bounds are evaluated once, before the loop",
      val("n=3; s=0; for i=1:n\n n=100; s=s+1;\nend", "s")[0, 0] == 3)
check("nested loops and return inside a loop",
      val("s=0; for i=1:3\n for j=1:3\n s=s+i*j;\nend\nend",
          "s")[0, 0] == 36
      and val("function y=f(n)\n y=0;\n for i=1:n\n y=y+i;\n"
              " if y>10\n return;\n end\n end\nend\nz=f(100);",
              "z")[0, 0] == 15)
check("while/if fast conditions, matrix condition still errors",
      val("i=1; s=0; while i<=4\n s=s+i; i=i+1;\nend", "s")[0, 0] == 10
      and val("x=3; if x>2 && x<5\n y=1;\nelse\n y=2;\nend",
              "y")[0, 0] == 1)
# MATLAB vector condition: true iff nonempty and all elements nonzero
# (this replaced the old "matrix condition errors" behaviour in the
# logical/mask phase; the old behaviour was not MATLAB's)
check("vector if condition means all nonzero, empty is false",
      val("if [1 2]\n y=1;\nelse\n y=2;\nend", "y")[0, 0] == 1
      and val("if [1 0]\n y=1;\nelse\n y=2;\nend", "y")[0, 0] == 2
      and val("if []\n y=1;\nelse\n y=2;\nend", "y")[0, 0] == 2)
check("scalar edge semantics: Inf and NaN like MATLAB",
      np.isinf(val("x=1/0;", "x")[0, 0])
      and val("x=-1/0;", "x")[0, 0] == -np.inf
      and np.isnan(val("x=0/0;", "x")[0, 0])
      # (-1)^0.5 is i in MATLAB (phase 30 replaced the old NaN)
      and abs(val("x=(-1)^0.5;", "x")[0, 0] - 1j) < 1e-12
      and np.isinf(val("x=0^-1;", "x")[0, 0])
      and val("x=(0/0)~=(0/0);", "x")[0, 0] == 1)
check("short-circuit never touches the other side",
      val("x=0 && undefined_var;", "x")[0, 0] == 0
      and val("x=1 || undefined_var;", "x")[0, 0] == 1)
check("matrix and string assignment bypass the scalar fast path",
      np.allclose(val("A=[1 2;3 4]; B=A+A;", "B"), [[2, 4], [6, 8]])
      and val("s='ab'; t=s+'c';", "t") == "abc"
      and np.allclose(val("A=[1 2;3 4]; B=A^2;", "B"),
                      [[7, 10], [15, 22]]))
check("indexed read in a loop, column-major scalar index",
      val("a=[10 20 30]; s=0; for i=1:3\n s=s+a(i);\nend",
          "s")[0, 0] == 60
      and val("A=[1 2;3 4]; x=A(3); y=A(end-1,end);", "x")[0, 0] == 2
      and val("A=[1 2;3 4]; y=A(end-1,end);", "y")[0, 0] == 2)
try:
    run_source("a=[1 2];\nx=a(5);")
    check("scalar index out of range keeps its line number", False)
except EvalError as _e:
    check("scalar index out of range keeps its line number",
          "خط 2" in str(_e))
try:
    run_source("a=[1 2]; x=a(1.5);")
    check("non-integer scalar index errors", False)
except EvalError:
    check("non-integer scalar index errors", True)
check("index call side effect runs exactly once",
      run_source("function y=f(x)\n disp('hit');\n y=[1 2];\nend\n"
                 "a=[10 20]; z=a(f(0));").output == ["hit"]
      and np.allclose(val("function y=f(x)\n y=[1 2];\nend\n"
                          "a=[10 20]; z=a(f(0));", "z"), [[10, 20]]))
# in-place indexed assignment must not break value semantics
check("alias b=a is not changed by a(1)=...",
      np.allclose(val("a=[1 2 3]; b=a; a(1)=99;", "b"), [[1, 2, 3]])
      and np.allclose(val("a=[1 2 3]; b=a; a(1)=99;", "a"),
                      [[99, 2, 3]]))
check("transpose view is not changed by writing the original",
      np.allclose(val("A=[1 2;3 4]; B=A'; A(1,1)=99;", "B"),
                      [[1, 3], [2, 4]]))
check("function argument array is not changed by the callee",
      np.allclose(val("function y=f(a)\n a(1)=99;\n y=a(1);\nend\n"
                      "v=[1 2]; z=f(v);", "v"), [[1, 2]]))
check("captured array is not changed by later indexed assignment",
      val("a=[1 2]; f=@(x) a(1)+x; a(1)=99; y=f(0);", "y")[0, 0] == 1)
_out = run_source("y=[1 100]; plot(y); y(2)=2; drawnow();").output
check("pending figure keeps the data it was plotted with",
      any("100" in line for line in _out))
check("slice assign in place, growth and pi constant stay correct",
      np.allclose(val("A=zeros(2,3); for i=1:2\n A(i,:)=[i i i];\nend",
                      "A"), [[1, 1, 1], [2, 2, 2]])
      and np.allclose(val("v=[]; for i=1:4\n v(end+1)=i*i;\nend", "v"),
                      [[1, 4, 9, 16]])
      and abs(val("pi(1)=3; x=pi;", "x")[0, 0] - 3) < 1e-12
      and abs(val("x=pi;", "x")[0, 0] - np.pi) < 1e-12)
check("tic/toc measure, bare tic prints nothing",
      val("tic; x=toc;", "x")[0, 0] >= 0
      and val("tic(); x=toc();", "x")[0, 0] >= 0
      and val("t=tic; x=toc(t);", "x")[0, 0] >= 0
      and run_source("tic;\ndisp('done')").output == ["done"]
      and ReplSession().feed("tic") == []
      and val("n=nargin(@tic); m=nargout(@toc);", "n")[0, 0] == 0
      and val("m=nargout(@toc);", "m")[0, 0] == 1)
try:
    run_source("x=toc;")
    check("toc before tic is a Persian error", False)
except EvalError as _e:
    check("toc before tic is a Persian error", "tic" in str(_e))

import bench as _bench
_rows = _bench.run_benchmarks(repeats=1, scale=0.01)
check("bench cases verify their results and report times",
      len(_rows) == 11
      and all(r["median_ms"] >= 0 and r["min_ms"] >= 0 for r in _rows)
      and _rows[0]["result"] == 1000 * 1001 / 2)
_out_buf, _err_buf = io.StringIO(), io.StringIO()
with contextlib.redirect_stdout(_out_buf), \
        contextlib.redirect_stderr(_err_buf):
    _rc_bench = _bench.main(["bench.py", "1", "--scale", "0.01"])
    _rc_bad = _bench.main(["bench.py", "0"])
check("bench CLI prints a table and rejects bad repeats",
      _rc_bench == 0 and "scalar for loop" in _out_buf.getvalue()
      and _rc_bad == 2 and "usage" in _err_buf.getvalue())

# --- help: every builtin documented, examples runnable
check("help covers exactly the builtin set",
      set(BUILTIN_HELP) == set(BUILTINS) and len(BUILTINS) >= 744
      and all(name in text and len(text) > 30
              for name, text in BUILTIN_HELP.items()))
_listing = builtin_help()
_listed = [w for line in _listing.splitlines()
           if line.startswith("  ") for w in line.split()]
check("help listing names every builtin once, grouped",
      sorted(_listed) == sorted(BUILTINS)
      and "جعبه‌ابزار مهندسی صنایع" in _listing
      and run_source("help").output == [_listing]
      and run_source("help()").output == [_listing])
check("help('sqrt') prints, s = help('sqrt') returns without printing",
      run_source("help('sqrt')").output == [BUILTIN_HELP["sqrt"]]
      and val("s = help('sqrt');", "s") == BUILTIN_HELP["sqrt"]
      and run_source("s = help('sqrt');").output == [])
check("command syntax help sqrt, also inside a function body",
      run_source("help sqrt").output == [BUILTIN_HELP["sqrt"]]
      and run_source("function y = f(x)\n help eoq\n y = x;\nend\n"
                     "z = f(1);").output == [BUILTIN_HELP["eoq"]])
check("help takes a handle and reports declared arity",
      val("s = help(@cpm);", "s") == BUILTIN_HELP["cpm"]
      and val("n = nargin(@help);", "n")[0, 0] == -1
      and val("n = nargout(@help);", "n")[0, 0] == 1)
check("help of a user function shows its signature",
      val("function [a, b] = dm(x, y)\n a = x;\n b = y;\nend\n"
          "s = help('dm');", "s").startswith(
              "function [a, b] = dm(x, y)"))
try:
    run_source("help('sqrtt')")
    check("unknown help topic errors with a suggestion", False)
except EvalError as _e:
    check("unknown help topic errors with a suggestion",
          "ناشناخته" in str(_e) and "sqrt" in str(_e))
for _bad_help in ("help(3)", "help('a', 'b')", "[a, b] = help('sqrt')",
                  "help(@(x) x)"):
    try:
        run_source(_bad_help)
        check(f"help rejects {_bad_help}", False)
    except EvalError:
        check(f"help rejects {_bad_help}", True)
# every example in the help texts must actually run (file builtins
# have none: they need a real file, covered by their own tests)
_examples = [(name, line[len("مثال: "):])
             for name, text in BUILTIN_HELP.items()
             for line in text.splitlines()
             if line.startswith("مثال: ")]
check("every help example runs",
      len(_examples) == len(BUILTINS) - 41
      and {n for n, t in BUILTIN_HELP.items()
           if "مثال: " not in t}
          == {"readmatrix", "saveas", "exportgraphics", "print",
              "writematrix", "readcell", "writecell",
              "fopen", "fclose", "fgetl", "fgets", "feof",
              "frewind", "ftell", "fseek", "fread", "fwrite",
              "cd", "mkdir", "rmdir", "delete", "run",
              "save", "load", "whos", "diary",
              "dbcont", "dbstep", "dbquit", "publish",
              "profileflame", "openfig", "savefig", "mlxcode",
              "imread", "imwrite", "xmlwrite", "readstruct",
              "writestruct", "webread", "webwrite"}
      and all(run_source(src) is not None for _name, src in _examples))
_r = ReplSession()
_out = _r.feed("help sqrt")
check("repl help prints without setting ans",
      _out == [BUILTIN_HELP["sqrt"]] and "ans" not in _r.interp.env
      and _r.feed("help").__len__() == 1
      and "ans" not in _r.interp.env)
check("ie help texts carry the formulas",
      "sqrt(2DS/H)" in BUILTIN_HELP["eoq"]
      and "z*sigma*sqrt(L)" in BUILTIN_HELP["rop"]
      and "[ES EF LS LF slack critical]" in BUILTIN_HELP["cpm"]
      and "f(end)" in BUILTIN_HELP["movavg"])

# --- logical operators and boolean masks (phase 13)
def _log(src, var="x"):
    v = val(src, var)
    return v.dtype == bool and v.tolist()


check("comparisons return logical, arithmetic converts to double",
      _log("x=[1 2;3 4]>2;") == [[False, False], [True, True]]
      and _log("x=2>1;") == [[True]]
      and val("x=(2>1)+5;", "x")[0, 0] == 6
      and val("x=sum([1 2 3]>1);", "x")[0, 0] == 2)
check("element-wise & | ~ with scalar broadcast",
      _log("x=[1 0 3] & [1 1 0];") == [[True, False, False]]
      and _log("x=[1 0] | 0;") == [[True, False]]
      and _log("x=~[1 0 3];") == [[False, True, False]]
      and _log("x=~0;") == [[True]])
check("logical precedence: relational > & > | > && > ||",
      _log("x=1 | 0 & 0;") == [[True]]
      and _log("x=[1 2 3]>1 & [1 2 3]<3;") == [[False, True, False]]
      and val("x=1; if x>0 & x<2 | x>5\n y=1;\nelse\n y=2;\nend",
              "y")[0, 0] == 1)
check("&& and || short-circuit and stay logical",
      _log("x=0 && undefinedvar;") == [[False]]
      and _log("x=1 || undefinedvar;") == [[True]]
      and _log("x=2 && 3;") == [[True]])
check("mask indexing A(A>2) returns a column vector",
      val("A=[1 2 3 4]; x=A(A>2);", "x").tolist() == [[3.0], [4.0]]
      and val("A=[1 2;3 4]; x=A(A>2);", "x").tolist() == [[3.0], [4.0]]
      and val("A=[1 2 3]; x=A(A>9);", "x").shape == (0, 1))
check("row and column masks A(mask,:) and A(:,mask)",
      val("A=[1 2;3 4;5 6]; x=A([true;false;true],:);", "x").tolist()
      == [[1.0, 2.0], [5.0, 6.0]]
      and val("A=[1 2;3 4]; x=A(:,[false true]);", "x").tolist()
      == [[2.0], [4.0]]
      and val("A=[1 2;3 4]; x=A([true false],[false true]);",
              "x").tolist() == [[2.0]])
check("mask assignment: scalar, vector, and self-referential",
      val("A=[1 2 3 4]; A(A>2)=0; x=A;", "x").tolist()
      == [[1.0, 2.0, 0.0, 0.0]]
      and val("A=[1 2 3 4]; A(A>2)=[30 40]; x=A;", "x").tolist()
      == [[1.0, 2.0, 30.0, 40.0]]
      and val("A=[1 2;3 4]; A(A>2)=A(A>2)*10; x=A;", "x").tolist()
      == [[1.0, 2.0], [30.0, 40.0]])
check("logical literal, transpose keeps the type, string mask",
      _log("x=[true false];") == [[True, False]]
      and _log("m=[true false]; x=m';") == [[True], [False]]
      and val("s='abcd'; x=s([true false true false]);", "x") == "ac"
      and _log("m=[true false]; x=m(1);") == [[True]])
check("logical() / islogical / nnz, NaN refused by logical()",
      _log("x=logical([2,0,-1]);") == [[True, False, True]]
      and _log("x=islogical(1>0);") == [[True]]
      and _log("x=islogical([1 0]);") == [[False]]
      and val("x=nnz([0 5 0 7]);", "x")[0, 0] == 2)
try:
    run_source("x=logical(0/0);")
    check("logical(NaN) errors", False)
except EvalError:
    check("logical(NaN) errors", True)
check("any/all: vector scalar, matrix column-wise, dim, empty",
      _log("x=any([0 0 5]);") == [[True]]
      and _log("x=any([0 1;0 0]);") == [[False, True]]
      and _log("x=all([1 2;3 0],2);") == [[True], [False]]
      and _log("x=any([]);") == [[False]]
      and _log("x=all([]);") == [[True]])
check("and/or/xor/not functions and true/false constructors",
      _log("x=xor([1 1 0],[1 0 0]);") == [[False, True, False]]
      and _log("x=and([1 0],[1 1]);") == [[True, False]]
      and _log("x=or([1 0],0);") == [[True, False]]
      and _log("x=not([1 0]);") == [[False, True]]
      and _log("x=true(2,3);") == [[True] * 3, [True] * 3]
      and _log("x=false(2);") == [[False, False], [False, False]]
      and _log("x=true;") == [[True]])
for _bad_mask in ("A=[1 2 3]; x=A([true false]);",
                  "A=[1 2;3 4]; x=A([true false true],:);",
                  "A=[1 2 3]; A([true false])=0;",
                  "x=[1 2] & [1 2 3];"):
    try:
        run_source(_bad_mask)
        check(f"bad mask/shape rejected: {_bad_mask}", False)
    except EvalError:
        check(f"bad mask/shape rejected: {_bad_mask}", True)
check("mask idiom: count, filter, clamp in one script",
      val("d=[10 25 8 40 15]; big=d(d>20); n=nnz(d>20);"
          "d(d>30)=30; x=[n sum(big) max(d)];", "x").tolist()
      == [[2.0, 65.0, 30.0]])

# --- cell arrays and cellfun (phase 14)
def _cell(src, var="C"):
    v = val(src, var)
    assert isinstance(v, CellArray), f"not a cell: {src}"
    return v


check("cell literal holds mixed types, {} reads contents",
      val("C={1,'a';[1 2],@sqrt}; x=C{1,2};", "x") == "a"
      and val("C={1,'a';[1 2],@sqrt}; x=C{2,1};", "x").tolist()
      == [[1.0, 2.0]]
      and val("C={1,'a';[1 2],@sqrt}; x=C{2,2}(81);", "x")[0, 0] == 9
      and val("C={10 20 30}; x=C{end};", "x")[0, 0] == 30
      and _cell("C={};").shape == (0, 0))
check("() reads a sub-cell, transpose and mask keep the type",
      _cell("C={1 2;3 4}; D=C(:,2);", "D").shape == (2, 1)
      and val("C={1 2;3 4}; D=C(:,2); x=D{2};", "x")[0, 0] == 4
      and _cell("C={1 2 3}; D=C';", "D").shape == (3, 1)
      and val("C={1 2 3}; D=C([true false true]); x=D{2};", "x")[0, 0] == 3
      and _cell("C={1 2;3 4}; D=C(:);", "D").shape == (4, 1)
      and val("C={1 2;3 4}; D=C(:); x=D{2};", "x")[0, 0] == 3)
check("cell() grid, growth with [] cells, fresh variable",
      val("C=cell(2,3); x=[size(C) isempty(C{2,3}) iscell(C) length(C)];",
          "x").tolist() == [[2.0, 3.0, 1.0, 1.0, 3.0]]
      and _cell("C{3}=7;").shape == (1, 3)
      and val("C{3}=7; x=isempty(C{1})+C{3};", "x")[0, 0] == 8
      and _cell("C={1;2}; C{4}=4;").shape == (4, 1)
      and _cell("C={1 2;3 4}; C{2,3}=9;").shape == (2, 3))
check("value semantics: writing through a copy never touches the original",
      val("C={1,2}; D=C; D{1}=9; x=C{1};", "x")[0, 0] == 1
      and val("C={[1 2]}; v=C{1}; v(1)=9; x=C{1}(1);", "x")[0, 0] == 1
      and val("function y=f(C)\n C{1}=9; y=C{1};\nend\n"
              "C={1}; z=f(C); x=C{1}+z;", "x")[0, 0] == 10)
check("comma-separated list: [a,b]=C{:}, f(C{:}), [C{:}], {C{:}}",
      val("C={3,4}; [a,b]=C{:}; x=a*10+b;", "x")[0, 0] == 34
      and val("C={3,4}; x=sprintf('%d%d',C{:});", "x") == "34"
      and val("C={[1 2],[3]}; x=[C{:}];", "x").tolist() == [[1.0, 2.0, 3.0]]
      and _cell("C={1,2}; D={0,C{:},3};", "D").shape == (1, 4)
      and val("C={1,2;3,4}; [a,b]=C{1:2,2}; x=a*10+b;", "x")[0, 0] == 24)
check("cell concatenation [C1 C2] / [C;{x}] / mixed element",
      val("C={1,2}; D=[C {3}]; x=D{3};", "x")[0, 0] == 3
      and _cell("C={1,2}; D=[C;{3,4}];", "D").shape == (2, 2)
      and val("D=[{1} 2]; x=D{2};", "x")[0, 0] == 2
      and val("C={{1,2},3}; x=C{1}{2};", "x")[0, 0] == 2)
check("() assignment: cell right side, broadcast, deletion",
      val("C={1,2,3}; C(2)={9}; x=C{2};", "x")[0, 0] == 9
      and val("C={1,2,3}; C(1:2)={0}; x=C{1}+C{2}+C{3};", "x")[0, 0] == 3
      and _cell("C={1,2,3}; C(2)=[];").shape == (1, 2)
      and _cell("C={1,2;3,4}; C(:,1)=[];").shape == (2, 1)
      and _cell("C(2,2)={5};").shape == (2, 2))
check("cellfun: handle, two cells, name string, logical result",
      val("x=cellfun(@(v) v^2,{1,2,3});", "x").tolist() == [[1.0, 4.0, 9.0]]
      and val("x=cellfun(@(a,b) a+b,{1,2},{10,20});", "x").tolist()
      == [[11.0, 22.0]]
      and val("x=cellfun('length',{'abc','d'});", "x").tolist() == [[3.0, 1.0]]
      and _log("x=cellfun(@(v) v>1,{1,2});") == [[False, True]]
      and val("x=cellfun(@sqrt,{});", "x").size == 0)
check("cellfun UniformOutput false returns a cell of any shape",
      val("C=cellfun(@(v) [v v],{1,2},'UniformOutput',false); x=C{2};",
          "x").tolist() == [[2.0, 2.0]]
      and val("C=cellfun(@num2str,{7,8},'UniformOutput',false); x=C{1};",
              "x") == "7")
check("cell2mat tiles contents, num2cell splits, round trip",
      val("x=cell2mat({[1 2],[3 4]});", "x").tolist() == [[1.0, 2.0, 3.0, 4.0]]
      and val("x=cell2mat({1,2;[],[3 4]});", "x").tolist()
      == [[1.0, 2.0], [3.0, 4.0]]
      and val("x=cell2mat({'ab','c'});", "x") == "abc"
      and val("C=num2cell([1 2;3 4]); x=C{2,1};", "x")[0, 0] == 3
      and val("C=num2cell([1 2;3 4],1); x=C{2};", "x").tolist()
      == [[2.0], [4.0]]
      and val("C=num2cell([1 2;3 4],2); x=C{2};", "x").tolist()
      == [[3.0, 4.0]]
      and val("x=cell2mat(num2cell([1 2;3 4]));", "x").tolist()
      == [[1.0, 2.0], [3.0, 4.0]])
check("for over a row cell, disp format, sprintf over cellstr",
      val("s=0; for c={10,20,30}\n s=s+c{1};\nend\nx=s;", "x")[0, 0] == 60
      and run_source("C={1,'a'}; disp(C)").output
      == ["1x2 cell array\n    {[1]}    {'a'}"]
      and val("x=sprintf('%s-%s',{'a','b'});", "x") == "a-b"
      and val("C={@(x) x+1}; x=C{1}(41);", "x")[0, 0] == 42)
_r = ReplSession()
check("repl: multi-line cell entry, echo and whos class",
      _r.feed("C={1,") == [] and _r.waiting
      and _r.feed("'a'}") == ["C =\n    1x2 cell array\n"
                              "        {[1]}    {'a'}"]
      and _r.feed("whos") == ["C            1x2      cell"])
for _bad_cell in ("C={1,2;3};", "C={1}; x=C{5};", "C={1,2}; x=C{:};",
                  "C={1}; x=C+1;", "C={1,2}; C(1)=5;", "A=[1 2]; x=A{1};",
                  "x=cellfun(@(v) [v v],{1,2});",
                  "x=cellfun(@sqrt,{1,2},{3});", "C={1}; C{1:2}=0;"):
    try:
        run_source(_bad_cell)
        check(f"bad cell use rejected: {_bad_cell}", False)
    except EvalError:
        check(f"bad cell use rejected: {_bad_cell}", True)
check("cell idiom: names and scores through cellfun",
      val("names={'ali','sara'}; scores={10,14}; "
          "big=cellfun(@(s) s>=12,scores); "
          "x=[nnz(big) sum(cell2mat(scores)) length(names{2})];",
          "x").tolist() == [[1.0, 24.0, 4.0]])


# --- structs, fields and structfun (phase 15)
def _struct(src, var="S"):
    v = val(src, var)
    assert isinstance(v, StructArray), f"not a struct: {src}"
    return v


check("field assignment creates a struct, fields keep order and type",
      val("s.name='ali'; s.score=14; x=s.score;", "x")[0, 0] == 14
      and val("s.name='ali'; s.score=14; x=s.name;", "x") == "ali"
      and _struct("s.b=2; s.a=1;", "s").fields == ["b", "a"]
      and val("s.x=1; s.x=2; x=s.x;", "x")[0, 0] == 2)
check("struct() pairs, empty struct, 0x0 with fields",
      val("S=struct('a',1,'b','x'); x=S.a;", "x")[0, 0] == 1
      and _struct("S=struct();").shape == (1, 1)
      and _struct("S=struct();").fields == []
      and _struct("S=struct([]);").shape == (0, 0)
      and _struct("S=struct('a',{});").shape == (0, 0)
      and _struct("S=struct('a',{});").fields == ["a"]
      and val("x=isstruct(struct('a',1))+isstruct({1});", "x")[0, 0] == 1)
check("cell values distribute, plain values replicate, nested cell stays",
      val("S=struct('a',{1,2,3},'b',10); x=[S.a];", "x").tolist()
      == [[1.0, 2.0, 3.0]]
      and val("S=struct('a',{1,2},'b',10); x=S(2).b;", "x")[0, 0] == 10
      and _struct("S=struct('a',{1;2});").shape == (2, 1)
      and val("s=struct('a',{{1,2}}); x=s.a{2};", "x")[0, 0] == 2)
check("struct array growth, sub-array, transpose, deletion",
      val("S(3).x=9; x=[size(S) isempty(S(1).x) S(3).x];", "x").tolist()
      == [[1.0, 3.0, 1.0, 9.0]]
      and val("S=struct('a',{1,2;3,4}); T=S(:,2); x=T(2).a;", "x")[0, 0] == 4
      and val("S=struct('a',{1,2;3,4}); T=S'; x=T(2,1).a;", "x")[0, 0] == 2
      and _struct("S=struct('a',{1,2,3}); S(2)=[];").shape == (1, 2)
      and val("S=struct('a',1); S(end+1)=struct('a',2); x=S(2).a;",
              "x")[0, 0] == 2)
check("S.x is a comma-separated list: [a,b]=S.x, [S.x], {S.x}, f(S.x)",
      val("S=struct('a',{3,4}); [p,q]=S.a; x=p*10+q;", "x")[0, 0] == 34
      and val("S=struct('a',{1,2,3}); x=sum([S.a]);", "x")[0, 0] == 6
      and val("S=struct('n',{'ali','sara'}); x=sprintf('%s-%s',S.n);",
              "x") == "ali-sara"
      and val("S=struct('a',{1,2}); C={S.a}; x=C{2};", "x")[0, 0] == 2)
check("nested fields, dynamic field, field of cell content",
      val("s.a.b.c=1; x=s.a.b.c;", "x")[0, 0] == 1
      and val("f='score'; s.(f)=14; x=s.score;", "x")[0, 0] == 14
      and val("s=struct('score',14); f='score'; x=s.(f);", "x")[0, 0] == 14
      and val("C{2}.x=5; x=C{2}.x;", "x")[0, 0] == 5
      and val("s.a=struct('b',2); x=s.a.b;", "x")[0, 0] == 2)
check("indexed field targets: s.x(3), s.c{2}, s(2).x, new field on array",
      val("s.x=[1 2]; s.x(3)=3; x=s.x;", "x").tolist() == [[1.0, 2.0, 3.0]]
      and val("s.c={1}; s.c{2}=2; x=s.c{2};", "x")[0, 0] == 2
      and val("S=struct('a',{1,2}); S(2).b=9; x=[isempty(S(1).b) S(2).b];",
              "x").tolist() == [[1.0, 9.0]])
check("value semantics: copy, field matrix, function argument, capture",
      val("s.x=1; t=s; t.x=9; x=s.x;", "x")[0, 0] == 1
      and val("s.x=[1 2]; v=s.x; v(1)=9; x=s.x(1);", "x")[0, 0] == 1
      and val("A=[1 2]; s.x=A; A(1)=9; x=s.x(1);", "x")[0, 0] == 1
      and val("function y=f(s)\n s.x=9; y=s.x;\nend\n"
              "s.x=1; z=f(s); x=s.x+z;", "x")[0, 0] == 10
      and val("s.x=1; g=@() s.x; s.x=9; x=g();", "x")[0, 0] == 1)
check("struct concatenation [S S] / [S;S], field order may differ",
      val("S=struct('a',{1,2}); T=[S S]; x=[size(T) T(4).a];",
          "x").tolist() == [[1.0, 4.0, 2.0]]
      and val("S=struct('a',1,'b',2); T=struct('b',4,'a',3);"
              "U=[S T]; x=U(2).a+U(2).b;", "x")[0, 0] == 7
      and _struct("S=struct('a',{1,2}); T=[S;S];", "T").shape == (2, 2))
check("fieldnames/isfield/rmfield/orderfields keep the original",
      val("f=fieldnames(struct('b',2,'a',1)); x=f{1};", "x") == "b"
      and _log("x=isfield(struct('a',1),{'a','b'});") == [[True, False]]
      and val("S=struct('a',1,'b',2); T=rmfield(S,'b');"
              "x=isfield(S,'b')+isfield(T,'b');", "x")[0, 0] == 1
      and val("f=fieldnames(orderfields(struct('b',2,'a',1))); x=f{1};",
              "x") == "a"
      and val("f=fieldnames(orderfields(struct('a',1,'b',2),[2 1]));"
              "x=f{1};", "x") == "b")
check("structfun: uniform row, name string, UniformOutput false",
      val("x=structfun(@(v) v^2,struct('a',3,'b',4));", "x").tolist()
      == [[9.0, 16.0]]
      and val("x=structfun('length',struct('a','abc','b','d'));",
              "x").tolist() == [[3.0, 1.0]]
      and val("T=structfun(@(v) [v v],struct('a',1,'b',2),"
              "'UniformOutput',false); x=T.b;", "x").tolist() == [[2.0, 2.0]]
      and val("S=struct('a',{1,2});"
              "T=structfun(@(v) v*10,S,'UniformOutput',false); x=T(2).a;",
              "x")[0, 0] == 20
      and _log("x=structfun(@(v) v>1,struct('a',1,'b',2));")
      == [[False, True]])
check("getfield/setfield by name, element index and nesting",
      val("x=getfield(struct('a',7),'a');", "x")[0, 0] == 7
      and val("S=struct('a',{1,2}); x=getfield(S,2,'a');", "x")[0, 0] == 2
      and val("x=getfield(struct('a',struct('b',7)),'a','b');",
              "x")[0, 0] == 7
      and val("S=struct('a',1); T=setfield(S,'b',2);"
              "x=T.b+isfield(S,'b');", "x")[0, 0] == 2
      and val("S=struct('a',{1,2}); T=setfield(S,2,'a',9);"
              "x=T(2).a+S(2).a;", "x")[0, 0] == 11)
check("deal replicates and distributes; [S.x]=deal writes every element",
      val("[a,b]=deal(5); [c,d]=deal(1,2); x=a+b+c+d;", "x")[0, 0] == 13
      and val("S=struct('a',{1,2,3}); [S.a]=deal(0); x=sum([S.a]);",
              "x")[0, 0] == 0
      and val("S=struct('a',{1,2}); [S.a]=deal(10,20); x=S(2).a;",
              "x")[0, 0] == 20
      and val("s.x=1; [s.y,t]=deal(2,3); x=s.x+s.y+t;", "x")[0, 0] == 6)
check("for over a struct row, size/length/isempty, handle reading a field",
      val("S=struct('a',{10,20,30}); tot=0; for e=S\n tot=tot+e.a;\nend\n"
          "x=tot;", "x")[0, 0] == 60
      and val("x=length(struct('a',{1,2,3}))+isempty(struct('a',{}));",
              "x")[0, 0] == 4
      and val("g=@(v) v.x; x=g(struct('x',7));", "x")[0, 0] == 7)
check("disp format: scalar fields, struct array, no fields, cell of struct",
      run_source("s.name='ali'; s.score=14; disp(s)").output
      == ["struct with fields:\n    name: 'ali'\n    score: 14"]
      and run_source("disp(struct('a',{1,2}))").output
      == ["1x2 struct array with fields:\n    a"]
      and run_source("disp(struct())").output == ["struct with no fields"]
      and run_source("C={struct('a',1)}; disp(C)").output
      == ["1x1 cell array\n    {1x1 struct}"])
_r2 = ReplSession()
check("repl: field assignment echoes the struct, whos class struct",
      _r2.feed("s.x=1") == ["s =\n    struct with fields:\n        x: 1"]
      and _r2.feed("whos") == ["s            1x1      struct"])
for _bad_struct in ("s.x=1; y=s.y;", "S=struct('a',{1,2}); S.x=1;",
                    "x=struct('1a',1);", "x=struct('a');",
                    "S=struct('a',{1,2},'b',{1,2,3});",
                    "x=rmfield(struct('a',1),'b');", "A=[1 2]; x=A.x;",
                    "s.x=1; y=s+1;", "s.x=1; if s\n y=1;\nend",
                    "S=struct('a',{1,2}); y=S.a+1;",
                    "x=structfun(@(v) v,struct('a',{1,2}));",
                    "S=struct('a',1); T=[S struct('b',2)];",
                    "x=orderfields(struct('a',1),{'b'});"):
    try:
        run_source(_bad_struct)
        check(f"bad struct use rejected: {_bad_struct}", False)
    except EvalError:
        check(f"bad struct use rejected: {_bad_struct}", True)
check("struct idiom: students, scores and the class average",
      val("st=struct('name',{'ali','sara','reza'},'score',{10,14,18});"
          "avg=mean([st.score]); best=max([st.score]);"
          "x=[avg best length(st)];", "x").tolist() == [[14.0, 18.0, 3.0]])

# --- phase 16: ND arrays, reshape/permute/squeeze
# reshape(1:24,2,3,4) fills column-major: page k holds
# 6k-5..6k as [6k-5 6k-3 6k-1; 6k-4 6k-2 6k]
check("ND constructors zeros/ones/true with size vector, trailing 1 trimmed",
      val("x=size(zeros(2,3,4));", "x").tolist() == [[2.0, 3.0, 4.0]]
      and val("x=size(ones([2 3 4]));", "x").tolist() == [[2.0, 3.0, 4.0]]
      and val("x=nnz(true(2,2,2));", "x")[0, 0] == 8
      and val("x=size(zeros(2,3,1));", "x").tolist() == [[2.0, 3.0]]
      and val("x=ndims(zeros(2,3,1));", "x")[0, 0] == 2)
check("reshape column-major, [] inference, size vector, round trip",
      val("A=reshape(1:24,2,3,4); x=A(:,:,2);", "x").tolist()
      == [[7.0, 9.0, 11.0], [8.0, 10.0, 12.0]]
      and val("x=reshape(1:6,2,[]);", "x").tolist()
      == [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
      and val("x=reshape(1:6,[3 2]);", "x").tolist()
      == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
      and val("A=reshape(1:24,2,3,4); x=reshape(A,1,24);", "x").tolist()
      == [[float(i) for i in range(1, 25)]])
check("ND indexing: element, page, end, linear, collapsed trailing dims",
      val("A=reshape(1:24,2,3,4); x=A(2,3,4);", "x")[0, 0] == 24
      and val("A=reshape(1:24,2,3,4); x=A(end,end,end);", "x")[0, 0] == 24
      and val("A=reshape(1:24,2,3,4); x=A(7);", "x")[0, 0] == 7
      and val("A=reshape(1:24,2,3,4); x=A(1,:);", "x").tolist()
      == [[1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0,
           21.0, 23.0]]
      and val("A=reshape(1:24,2,3,4); x=A(:,7);", "x").tolist()
      == [[13.0], [14.0]]
      and val("A=reshape(1:24,2,3,4); x=A(:); s=sum(x); x=s;", "x")[0, 0]
      == 300)
check("size ND: vector, dim past end, multi-output absorbing remainder",
      val("A=zeros(2,3,4); x=size(A,3);", "x")[0, 0] == 4
      and val("A=zeros(2,3); x=size(A,5);", "x")[0, 0] == 1
      and val("A=zeros(2,3,4); [m,n]=size(A); x=[m n];", "x").tolist()
      == [[2.0, 12.0]]
      and val("A=zeros(2,3,4); [m,n,p,q]=size(A); x=[m n p q];",
              "x").tolist() == [[2.0, 3.0, 4.0, 1.0]]
      and val("A=zeros(2,3,4); x=size(A,[3 1]);", "x").tolist()
      == [[4.0, 2.0]])
check("ndims/numel/length and shape predicates on ND",
      val("A=zeros(2,3,4); x=[ndims(A) numel(A) length(A)];",
          "x").tolist() == [[3.0, 24.0, 4.0]]
      and val("x=ismatrix(zeros(2,3,4))+isvector([1 2 3])"
              "+isscalar(5)+isrow([1 2])+iscolumn([1;2]);", "x")[0, 0] == 4)
check("permute/ipermute round trip and element mapping",
      val("A=reshape(1:24,2,3,4); B=permute(A,[2 3 1]); x=size(B);",
          "x").tolist() == [[3.0, 4.0, 2.0]]
      and val("A=reshape(1:24,2,3,4); B=permute(A,[3 1 2]);"
              " x=B(4,2,3);", "x")[0, 0] == 24
      and val("A=reshape(1:24,2,3,4);"
              " B=ipermute(permute(A,[2 3 1]),[2 3 1]); x=B(2,3,4);",
              "x")[0, 0] == 24
      and val("A=[1 2;3 4]; B=permute(A,[2 1]); x=B;", "x").tolist()
      == [[1.0, 3.0], [2.0, 4.0]])
check("squeeze drops singletons, row becomes column",
      val("x=size(squeeze(ones(2,1,3)));", "x").tolist() == [[2.0, 3.0]]
      and val("x=squeeze([1 2 3]);", "x").tolist()
      == [[1.0], [2.0], [3.0]]
      and val("x=size(squeeze(ones(1,1,3)));", "x").tolist()
      == [[3.0, 1.0]]
      and val("x=squeeze(5);", "x")[0, 0] == 5)
check("ND assignment: fresh pages, growth, scalar, value semantics",
      val("A(:,:,2)=[5 6;7 8]; x=A(:,:,1);", "x").tolist()
      == [[0.0, 0.0], [0.0, 0.0]]
      and val("A=zeros(2,2); A(:,:,2)=[5 6;7 8]; x=A(1,2,2);",
              "x")[0, 0] == 6
      and val("A=reshape(1:8,2,2,2); B=A; B(:,:,1)=0; x=A(1,1,1);",
              "x")[0, 0] == 1
      and val("A=reshape(1:24,2,3,4); A(2,3,5)=99; x=size(A);",
              "x").tolist() == [[2.0, 3.0, 5.0]]
      and val("A=reshape(1:24,2,3,4); A(1,:)=0; x=A(2,3,4);",
              "x")[0, 0] == 24)
check("deletion: page, column, linear into row, column vector keeps shape",
      val("A=reshape(1:24,2,3,4); A(:,:,1)=[]; x=size(A);",
          "x").tolist() == [[2.0, 3.0, 3.0]]
      and val("A=reshape(1:24,2,3,4); A(:,:,1)=[]; x=A(1,1,1);",
              "x")[0, 0] == 7
      and val("A=[1 2;3 4]; A(:,1)=[]; x=A;", "x").tolist()
      == [[2.0], [4.0]]
      and val("A=[1 2;3 4]; A(2)=[]; x=A;", "x").tolist()
      == [[1.0, 2.0, 4.0]]
      and val("v=[1;2;3]; v(2)=[]; x=v;", "x").tolist()
      == [[1.0], [3.0]])
check("cat/horzcat/vertcat/repmat ND, empty cat input ignored",
      val("C=cat(3,[1 2;3 4],[5 6;7 8]); x=C(:,:,2);", "x").tolist()
      == [[5.0, 6.0], [7.0, 8.0]]
      and val("C=cat(3,[],[1 2]); x=size(C);", "x").tolist()
      == [[1.0, 2.0]]
      and val("x=horzcat([1 2],[3]);", "x").tolist() == [[1.0, 2.0, 3.0]]
      and val("x=vertcat([1 2],[3 4]);", "x").tolist()
      == [[1.0, 2.0], [3.0, 4.0]]
      and val("x=size(repmat([1 2],1,1,3));", "x").tolist()
      == [[1.0, 2.0, 3.0]]
      and val("x=repmat([1 2],2);", "x").tolist()
      == [[1.0, 2.0, 1.0, 2.0], [1.0, 2.0, 1.0, 2.0]])
check("ND arithmetic: implicit expansion, transpose swaps dims 1-2, mask",
      val("A=cat(3,[1 2;3 4],[10 20;30 40]);"
          " C=A+[100 200;300 400]; x=C(:,:,2);", "x").tolist()
      == [[110.0, 220.0], [330.0, 440.0]]
      and val("A=reshape(1:24,2,3,4); B=A'; x=size(B);", "x").tolist()
      == [[3.0, 2.0, 4.0]]
      and val("A=reshape(1:24,2,3,4); B=A'; x=B(3,2,4);", "x")[0, 0]
      == 24
      and val("A=reshape(1:24,2,3,4); x=A(A>21);", "x").tolist()
      == [[22.0], [23.0], [24.0]]
      and val("A=reshape(1:8,2,2,2); B=[A A]; x=size(B);",
              "x").tolist() == [[2.0, 4.0, 2.0]])
check("sum/mean/any/all along ND dim",
      val("A=reshape(1:24,2,3,4); x=sum(A,3);", "x").tolist()
      == [[40.0, 48.0, 56.0], [44.0, 52.0, 60.0]]
      and val("A=reshape(1:8,2,2,2); x=mean(A,3);", "x").tolist()
      == [[3.0, 5.0], [4.0, 6.0]]
      and val("x=any(reshape([0 0 0 5],2,1,2),3);", "x").tolist()
      == [[False], [True]]
      and val("A=zeros(2,3,4); x=sum(A,5);", "x").shape == (2, 3, 4))
check("reshape/permute/squeeze/repmat on cell and struct (2-D)",
      val("C={1,2,3,4}; D=reshape(C,2,2); x=D{2,1};", "x")[0, 0] == 2
      and val("S=struct('a',{1,2,3,4}); T=reshape(S,2,2); x=T(2,1).a;",
              "x")[0, 0] == 2
      and val("C={1,2;3,4}; D=permute(C,[2 1]); x=D{1,2};", "x")[0, 0]
      == 3
      and val("C={1,2,3}; D=squeeze(C); x=size(D);", "x").tolist()
      == [[3.0, 1.0]]
      and val("C=repmat({1,2},2,1); x=C{2,2};", "x")[0, 0] == 2
      and val("C=cat(1,{1,2},{3,4}); x=C{2,1};", "x")[0, 0] == 3)
check("ND inside struct field, cell content and user function",
      val("s.x=reshape(1:8,2,2,2); x=s.x(2,2,2);", "x")[0, 0] == 8
      and val("C={reshape(1:8,2,2,2)}; x=C{1}(1,1,2);", "x")[0, 0] == 5
      and val("function y=f(A)\n y=A(2,2,2);\nend\n"
              "x=f(reshape(1:8,2,2,2));", "x")[0, 0] == 8)
check("disp ND page format and whos size",
      run_source("disp(reshape(1:8,2,2,2))").output
      == ["(:,:,1) =\n1  3\n2  4\n\n(:,:,2) =\n5  7\n6  8"])
_r3 = ReplSession()
_r3.feed("A = zeros(2,3,4);")
check("repl whos shows ND size", _r3.feed("whos")
      == ["A            2x3x4    double"])
for _bad_nd in ("x=reshape(1:5,2,2);", "x=reshape(1:6,[],[]);",
                "A=zeros(2,3,4); x=permute(A,[2 1]);",
                "A=zeros(2,3,4); x=permute(A,[1 1 2]);",
                "x=cat(3,[1 2],[1 2 3]);", "x=zeros(2,-1);",
                "A=zeros(2,2,2); B=A*A;", "A=zeros(2,2,2); x=inv(A);",
                "A=zeros(2,3,4); x=A(1,1,5);",
                "C={1,2}; x=reshape(C,1,1,2);"):
    try:
        run_source(_bad_nd)
        check(f"bad ND use rejected: {_bad_nd}", False)
    except EvalError:
        check(f"bad ND use rejected: {_bad_nd}", True)
check("ND idiom: monthly demand cube, page sums and squeeze",
      val("D=reshape(1:24,2,3,4); tot=squeeze(sum(sum(D,1),2));"
          " x=tot;", "x").tolist() == [[21.0], [57.0], [93.0], [129.0]])

# --- phase 17: switch/case, try/catch, error/warning
check("switch numeric: first match only, no fall-through",
      val("x=2; y=0; switch x\n case 1\n  y=10;\n case 2\n  y=20;\n"
          " case 2\n  y=99;\n otherwise\n  y=30;\nend", "y")[0, 0] == 20)
check("switch cell case and otherwise",
      val("x=3; switch x\n case {1,2}\n  y=1;\n case {3,4}\n  y=2;\n"
          " otherwise\n  y=9;\nend", "y")[0, 0] == 2
      and val("x=7; switch x\n case {1,2}\n  y=1;\n otherwise\n"
              "  y=9;\nend", "y")[0, 0] == 9
      and val("x=7; y=5; switch x\n case 1\n  y=1;\nend", "y")[0, 0] == 5)
check("switch string, logical and NaN matches nothing",
      val("s='b'; switch s\n case 'a'\n  y=1;\n case 'b'\n  y=2;\n"
          " otherwise\n  y=9;\nend", "y")[0, 0] == 2
      and val("switch true\n case false\n  y=1;\n case true\n  y=2;\n"
              "end", "y")[0, 0] == 2
      and val("x=0/0; switch x\n case x\n  y=1;\n otherwise\n  y=2;\n"
              "end", "y")[0, 0] == 2)
check("switch cases evaluated lazily until the match",
      val("x=1; switch x\n case 1\n  y=1;\n case undefinedvar\n"
          "  y=2;\nend", "y")[0, 0] == 1)
check("switch inside function with return, nested switch",
      val("function y=f(x)\n switch x\n  case 1\n   y=10; return;\n"
          "  otherwise\n   y=20; return;\n end\n y=99;\nend\na=f(1); b=f(5);"
          " x=[a b];", "x").tolist() == [[10.0, 20.0]]
      and val("x=1; z=2; switch x\n case 1\n  switch z\n   case 2\n"
              "    y=12;\n   otherwise\n    y=10;\n  end\n otherwise\n"
              "  y=0;\nend", "y")[0, 0] == 12)
check("try success skips catch; catch without identifier",
      val("try\n y=1;\ncatch\n y=2;\nend", "y")[0, 0] == 1
      and val("try\n error('boom');\ncatch\n y=2;\nend", "y")[0, 0] == 2)
check("catch ME: message, identifier, stack line",
      val("try\n error('taraz:bad', 'x = %d', 3);\ncatch ME\n"
          " s=ME.message; i=ME.identifier; ln=ME.stack.line;\nend", "s")
      == "x = 3"
      and val("try\n error('taraz:bad', 'x = %d', 3);\ncatch ME\n"
              " i=ME.identifier;\nend", "i") == "taraz:bad"
      and val("try\n error('boom');\ncatch ME\n ln=ME.stack.line;\n"
              "end", "ln")[0, 0] == 2)
check("runtime error caught with taraz:runtimeError identifier",
      val("try\n y=undefinedvar+1;\ncatch ME\n i=ME.identifier;\nend",
          "i") == "taraz:runtimeError"
      and "undefinedvar" in val(
          "try\n y=undefinedvar+1;\ncatch ME\n s=ME.message;\nend", "s"))
check("error plain message, percent escape, uncaught keeps line",
      val("try\n error('100%% done');\ncatch ME\n s=ME.message;\nend",
          "s") == "100% done")
try:
    run_source("x=1;\nerror('taraz:bad', 'boom %d', 7);")
    check("uncaught error raises with line and message", False)
except EvalError as _e:
    check("uncaught error raises with line and message",
          str(_e) == "خط 2: boom 7" and _e.identifier == "taraz:bad")
check("rethrow reaches the outer catch unchanged",
      val("try\n try\n  error('taraz:bad', 'deep');\n catch ME\n"
          "  rethrow(ME);\n end\ncatch ME\n s=ME.message;"
          " i=ME.identifier;\nend", "s") == "deep"
      and val("try\n try\n  error('taraz:bad', 'deep');\n catch ME\n"
              "  rethrow(ME);\n end\ncatch ME\n i=ME.identifier;\nend",
              "i") == "taraz:bad")
check("error inside user function caught by caller; return not caught",
      val("function y=f(x)\n if x<0\n  error('taraz:neg', 'neg');\n end\n"
          " y=sqrt(x);\nend\ntry\n y=f(-1);\ncatch ME\n y=-1;\nend",
          "y")[0, 0] == -1
      and val("function y=f(x)\n try\n  y=x; return;\n catch\n  y=0;\n"
              " end\n y=99;\nend\ny=f(5);", "y")[0, 0] == 5)
check("try inside loop recovers each iteration",
      val("s=0; for i=1:4\n try\n  if i==3\n   error('skip');\n  end\n"
          "  s=s+i;\n catch\n  s=s+100;\n end\nend", "s")[0, 0] == 107)
check("MException builds without throwing; error(ME) throws it",
      val("ME=MException('taraz:bad', 'n=%d', 4); s=ME.message;", "s")
      == "n=4"
      and val("ME=MException('taraz:bad', 'n=%d', 4); try\n error(ME);\n"
              "catch E\n i=E.identifier;\nend", "i") == "taraz:bad")
check("warning prints, lastwarn reads and clears",
      run_source("warning('taraz:slow', 'slow %d', 2);").output
      == ["Warning: slow 2"]
      and val("warning('taraz:slow', 'slow'); [m, i]=lastwarn; x=m;",
              "x") == "slow"
      and val("warning('taraz:slow', 'slow'); [m, i]=lastwarn; x=i;",
              "x") == "taraz:slow"
      and val("warning('slow'); lastwarn(''); m=lastwarn; x=m;", "x") == "")
check("warning off/on by identifier and all, query state",
      run_source("warning('off', 'taraz:slow');"
                 " warning('taraz:slow', 'hidden');"
                 " warning('taraz:other', 'shown');").output
      == ["Warning: shown"]
      and run_source("warning('off', 'all'); warning('on', 'taraz:x');"
                     " warning('taraz:x', 'shown'); warning('other');"
                     ).output == ["Warning: shown"]
      and val("s=warning('query', 'taraz:slow'); x=s.state;", "x") == "on"
      and val("warning('off', 'taraz:slow');"
              " s=warning('query', 'taraz:slow'); x=s.state;", "x") == "off")
check("warning state save and restore",
      run_source("s=warning('off', 'taraz:slow');"
                 " warning('taraz:slow', 'hidden'); warning(s);"
                 " warning('taraz:slow', 'shown again');").output
      == ["Warning: shown again"]
      and val("s=warning('off', 'taraz:slow'); x=s.state;", "x") == "on")
check("lasterror empty, then after a caught error",
      val("ME=lasterror; x=ME.message;", "x") == ""
      and val("try\n error('taraz:bad', 'boom');\ncatch\nend\n"
              "ME=lasterror; x=ME.identifier;", "x") == "taraz:bad")
check("assert passes silently, fails with identifier and message",
      run_source("assert(1<2); assert([1 2]>0, 'ok');").output == []
      and val("try\n assert(2<1, 'taraz:bad', 'n=%d', 5);\ncatch ME\n"
              " s=ME.message; i=ME.identifier;\nend", "s") == "n=5")
check("repl multi-line switch and try stay incomplete until end",
      repl_incomplete("switch x\n case 1\n  y=1;")
      and not repl_incomplete("switch x\n case 1\n  y=1;\nend")
      and repl_incomplete("try\n error('x');\ncatch ME")
      and not repl_incomplete("try\n y=1;\ncatch\n y=2;\nend"))
_r17 = ReplSession()
_r17.feed("x = 2;")
_r17.feed("switch x")
_r17.feed("case 2")
_r17.feed("y = 20;")
check("repl switch entry executes at end",
      _r17.feed("end") is not None and _r17.interp.env["y"][0, 0] == 20)
for _bad17 in ("case 1\n y=1;\nend", "otherwise\n y=1;\nend",
               "catch\n y=1;\nend",
               "switch 1\n y=1;\n case 1\n  y=2;\nend",
               "switch [1 2]\n case 1\n  y=1;\nend",
               "error();", "error(5);", "rethrow('x');",
               "warning('off', 5, 6);", "assert();",
               "switch 1\n case 1\n  y=1;"):
    try:
        run_source(_bad17)
        check(f"bad switch/try use rejected: {_bad17[:28]}", False)
    except (EvalError, ParseError):
        check(f"bad switch/try use rejected: {_bad17[:28]}", True)
check("switch/try idiom: grade bands with guarded division",
      val("g=85; switch true\n case g>=90\n  s='A';\n case g>=80\n"
          "  s='B';\n otherwise\n  s='C';\nend\ntry\n assert(g<=100,"
          " 'taraz:range', 'grade');\ncatch ME\n s='?';\nend", "s") == "B")

# --- phase 18: nested functions and closures
def _nested(src):
    return val(src, "r")[0, 0]


check("nested reads and writes the parent workspace",
      _nested("function r = outer()\n x = 1;\n function bump()\n"
              "  x = x + 10;\n end\n bump(); bump();\n r = x;\nend\n"
              "r = outer();") == 21)
check("nested sibling sees the shared write",
      _nested("function r = outer()\n x = 1;\n function bump()\n"
              "  x = x + 10;\n end\n function y = get()\n  y = x;\n"
              " end\n bump();\n r = get() + x;\nend\nr = outer();") == 22)
check("counter closure keeps state after the parent returns",
      _nested("function f = mk()\n x = 0;\n function y = inc()\n"
              "  x = x + 1; y = x;\n end\n f = @inc;\nend\n"
              "c = mk(); a = c(); b = c(); r = a*10 + b;") == 12)
check("two closures from one parent shape are independent",
      _nested("function f = mk(s)\n x = s;\n function y = inc()\n"
              "  x = x + 1; y = x;\n end\n f = @inc;\nend\n"
              "c1 = mk(0); c2 = mk(100); c1(); c1();\n"
              "r = c1()*1000 + c2();") == 3101)
check("nested parameter shadows the parent variable",
      _nested("function r = outer()\n x = 5;\n function y = f(x)\n"
              "  x = x + 1; y = x;\n end\n r = f(10)*100 + x;\nend\n"
              "r = outer();") == 1105)
check("nested new variable stays local to each call",
      _nested("function r = outer()\n function y = f(v)\n"
              "  z = v * 2; y = z;\n end\n"
              " r = f(3)*10 + f(4);\nend\nr = outer();") == 68)
check("nested recursion",
      _nested("function r = outer(n)\n function y = fact(k)\n"
              "  if k <= 1\n   y = 1;\n  else\n"
              "   y = k * fact(k-1);\n  end\n end\n r = fact(n);\n"
              "end\nr = outer(6);") == 720)
check("sibling defined later is still callable (forward reference)",
      _nested("function r = outer()\n function y = a()\n"
              "  y = b() + 1;\n end\n function y = b()\n  y = 10;\n"
              " end\n r = a();\nend\nr = outer();") == 11)
check("grand-nested shares a grandparent variable",
      _nested("function f = outer()\n x = 0;\n function g = middle()\n"
              "  function y = inc()\n   x = x + 1; y = x;\n  end\n"
              "  g = @inc;\n end\n f = middle();\nend\n"
              "c = outer(); c(); r = c();") == 2)
check("inner function calls an uncle",
      _nested("function r = outer()\n x = 3;\n function y = uncle()\n"
              "  y = x * 2;\n end\n function y = middle()\n"
              "  function z = inner()\n   z = uncle() + 1;\n  end\n"
              "  y = inner();\n end\n r = middle();\nend\n"
              "r = outer();") == 7)
check("nested shadows a same-named top-level function inside only",
      _nested("function y = helper()\n y = 1;\nend\n"
              "function r = outer()\n function y = helper()\n"
              "  y = 2;\n end\n r = helper();\nend\n"
              "r = outer()*10 + helper();") == 21)
check("anonymous handle calling a nested function stays a closure",
      _nested("function f = outer()\n x = 0;\n function y = inc()\n"
              "  x = x + 1; y = x;\n end\n f = @(d) inc() + d;\nend\n"
              "g = outer(); r = g(10)*10 + g(10);") == 122)
check("anonymous capture stays by value beside a nested closure",
      _nested("function [f,g] = outer()\n x = 1;\n f = @() x;\n"
              " function y = inc()\n  x = x + 1; y = x;\n end\n"
              " g = @inc;\n inc();\nend\n[f,g] = outer();\n"
              "g(); r = f()*10 + g();") == 14)
check("nested multi-output with its own nargin/nargout",
      _nested("function r = outer()\n function [a,b] = pair(x)\n"
              "  a = x + nargin; b = nargout;\n end\n"
              " [p,q] = pair(10);\n r = p*10 + q;\nend\n"
              "r = outer();") == 112)
check("nargin/nargout of a nested handle",
      _nested("function r = outer()\n function [a,b] = pair(x,y)\n"
              "  a = x; b = y;\n end\n"
              " r = nargin(@pair)*10 + nargout(@pair);\nend\n"
              "r = outer();") == 22)
check("shared indexed/struct/cell writes reach the parent",
      _nested("function r = outer()\n A = [1 2 3]; s.x = 1;\n"
              " C = {1};\n function touch()\n"
              "  A(2) = 20; s.x = 7; C{1} = 9;\n end\n touch();\n"
              " r = A(2) + s.x + C{1};\nend\nr = outer();") == 36)
check("nested assigns a shared variable before the parent does",
      _nested("function r = outer()\n function setx()\n  x = 42;\n"
              " end\n setx();\n r = x;\nend\nr = outer();") == 42)
check("nested handle works through cellfun",
      _nested("function r = outer()\n x = 100;\n"
              " function y = addx(v)\n  y = v + x;\n end\n"
              " r = sum(cell2mat(cellfun(@addx, {1,2},"
              " 'UniformOutput', false)));\nend\nr = outer();") == 203)
check("nested name is not visible outside the parent",
      _nested("function r = outer()\n function y = inner()\n"
              "  y = 1;\n end\n r = inner();\nend\nouter();\n"
              "try\n r = inner();\ncatch\n r = 9;\nend") == 9)
for _bad18 in (
        # output name is local: the parent's y does not fill it
        "function r = outer()\n y = 5;\n function y = inner()\n"
        "  x = 1;\n end\n r = inner();\nend\nr = outer();",
        # too many inputs to a nested function
        "function r = outer()\n function y = f(x)\n  y = x;\n end\n"
        " r = f(1, 2);\nend\nr = outer();",
        # reading a shared variable nobody assigned
        "function r = outer()\n function y = f()\n  y = x + 1;\n"
        " end\n r = f();\n x = 1;\nend\nr = outer();"):
    try:
        run_source(_bad18)
        check(f"bad nested use rejected: {_bad18[:28]}", False)
    except (EvalError, ParseError):
        check(f"bad nested use rejected: {_bad18[:28]}", True)
check("repl nested function waits for both ends",
      repl_incomplete("function f = mk()\n x = 0;\n"
                      " function y = inc()\n  x = x+1; y = x;\n end\n"
                      " f = @inc;")
      and not repl_incomplete("function f = mk()\n x = 0;\n"
                              " function y = inc()\n  x = x+1; y = x;\n"
                              " end\n f = @inc;\nend"))
_r18 = ReplSession()
for _line18 in ("function f = mk()", "x = 0;", "function y = inc()",
                "x = x + 1; y = x;", "end", "f = @inc;", "end"):
    _r18.feed(_line18)
_r18.feed("c = mk();")
check("repl counter closure counts across entries",
      _r18.feed("c()") == ["ans =\n    1"]
      and _r18.feed("c()") == ["ans =\n    2"])
check("nested idiom: accumulator with reset sibling",
      _nested("function [add,total] = acc()\n s = 0;\n"
              " function y = addf(v)\n  s = s + v; y = s;\n end\n"
              " function y = totalf()\n  y = s;\n end\n"
              " add = @addf; total = @totalf;\nend\n"
              "[add,total] = acc();\nadd(5); add(7);\n"
              "r = total();") == 12)

# --- phase 19: varargin / varargout
def _vararg(src):
    return run_source(src).env["r"][0, 0]


check("varargin collects the extra inputs into a cell",
      _vararg("function y = f(x, varargin)\n"
              " y = x + varargin{1} + varargin{2};\nend\n"
              "r = f(1, 20, 300);") == 321)
check("varargin with no extra input is an empty 1x0 cell",
      _vararg("function y = f(x, varargin)\n"
              " s = size(varargin);\n"
              " y = x + length(varargin) + numel(varargin)"
              " + isempty(varargin)*10 + s(1)*100 + s(2)*1000;\nend\n"
              "r = f(1);") == 111)
check("varargin alone, nargin counts every input",
      _vararg("function y = f(varargin)\n"
              " y = nargin*10 + length(varargin);\nend\n"
              "r = f(1, 2, 3);") == 33)
check("name-value pairs through varargin",
      _vararg("function y = opts(base, varargin)\n y = base;\n"
              " for k = 1:2:length(varargin)\n"
              "  if strcmp(varargin{k}, 'add')\n"
              "   y = y + varargin{k+1};\n  end\n end\nend\n"
              "r = opts(10, 'add', 5, 'x', 99);") == 15)
check("forwarding varargin{:} to another function",
      _vararg("function y = inner(a, varargin)\n"
              " y = a + length(varargin);\nend\n"
              "function y = outer(varargin)\n"
              " y = inner(varargin{:});\nend\n"
              "r = outer(10, 1, 2);") == 12)
check("forwarding varargin{:} into sprintf",
      run_source("function s = fmt(varargin)\n"
                 " s = sprintf(varargin{:});\nend\n"
                 "r = fmt('%d-%d', 3, 4);").env["r"] == "3-4")
check("varargin holds mixed types",
      _vararg("function y = f(varargin)\n"
              " y = varargin{1} + length(varargin{2})"
              " + varargin{3}(2);\nend\n"
              "r = f(10, 'abcd', [5 6]);") == 20)
check("varargout after a fixed output",
      _vararg("function [a, varargout] = f(x)\n a = x;\n"
              " varargout{1} = x + 1; varargout{2} = x + 2;\nend\n"
              "[p, q, s] = f(10); r = p*100 + q*10 + s;") == 1122)
check("varargout alone, assigned as a whole cell",
      _vararg("function varargout = f()\n"
              " varargout = {7, 8};\nend\n"
              "[p, q] = f(); r = p*10 + q;") == 78)
check("varargout grows with {end+1} and starts empty",
      _vararg("function varargout = f()\n"
              " e = isempty(varargout);\n"
              " varargout{end+1} = 3 + e; varargout{end+1} = 4;\nend\n"
              "[p, q] = f(); r = p*10 + q;") == 44)
check("fewer outputs requested than varargout holds: extras ignored",
      _vararg("function varargout = f()\n"
              " varargout = {1, 2, 3};\nend\nr = f();") == 1)
check("only the fixed output requested: varargout may stay empty",
      _vararg("function [a, varargout] = f()\n a = 5;\nend\n"
              "r = f();") == 5)
check("bare call requests no outputs from a varargout function",
      _vararg("function varargout = f()\n"
              " varargout{1} = 1;\nend\nf(); r = 7;") == 7)
check("nargout inside a varargout function sees the request",
      _vararg("function varargout = f()\n"
              " for k = 1:nargout\n  varargout{k} = k * 10;\n end\n"
              "end\n[p, q, s] = f(); r = p + q + s;") == 60)
check("column varargout cell hands outputs column-major",
      _vararg("function [a, varargout] = f()\n a = 1;\n"
              " varargout = {2; 3};\nend\n"
              "[p, q, s] = f(); r = p*100 + q*10 + s;") == 123)
check("declared nargin/nargout go negative with vararg",
      _vararg("function [a, varargout] = f(x, varargin)\n a = x;\n"
              "end\nr = nargin(@f)*10 + nargout(@f);") == -22)
check("declared arity of varargin-only and varargout-only is -1",
      _vararg("function varargout = f(varargin)\n"
              " varargout{1} = 1;\nend\n"
              "r = nargin('f')*10 + nargout(@f);") == -11)
check("anonymous @(x, varargin) collects extras",
      _vararg("f = @(x, varargin) x + length(varargin)"
              " + varargin{1};\nr = f(5, 100, 2);") == 107)
check("anonymous varargin with no extra input",
      _vararg("f = @(x, varargin) x + isempty(varargin);\n"
              "r = f(5);") == 6)
check("nargin of an anonymous vararg handle is negative",
      _vararg("f = @(x, varargin) x;\nr = nargin(f);") == -2)
check("handle to a varargout function, multi-output call",
      _vararg("function [a, varargout] = f(x)\n a = x;\n"
              " varargout{1} = x * 2;\nend\n"
              "h = @f; [p, q] = h(21); r = p + q;") == 63)
check("nested function reads the parent's varargin",
      _vararg("function r = outer(varargin)\n"
              " function y = inner()\n  y = varargin{1} + 1;\n end\n"
              " r = inner();\nend\nr = outer(41);") == 42)
check("nested helper fills the parent's varargout",
      _vararg("function [a, varargout] = outer()\n a = 1;\n"
              " function fill()\n  varargout{1} = 9;\n end\n"
              " fill();\nend\n[p, q] = outer(); r = p*10 + q;") == 19)
check("nested own varargin shadows the parent's",
      _vararg("function r = outer(varargin)\n"
              " function y = inner(varargin)\n"
              "  y = length(varargin);\n end\n"
              " r = inner(1, 2)*10 + length(varargin);\nend\n"
              "r = outer(9);") == 21)
check("length of any empty value is zero",
      _vararg("r = length('') + length(zeros(1, 0))"
              " + length(zeros(0, 3)) + length({})"
              " + length(cell(1, 0));") == 0)
for _bad19 in (
        # requested varargout cell never assigned
        "function varargout = f()\n varargout{1} = 1;\nend\n"
        "[p, q] = f();",
        # varargout replaced by a non-cell
        "function varargout = f()\n varargout = 5;\nend\nr = f();",
        # still too many outputs without varargout
        "function y = f(x)\n y = x;\nend\n[p, q] = f(1);",
        # anonymous vararg still needs its fixed inputs
        "f = @(x, varargin) x;\nr = f();"):
    try:
        run_source(_bad19)
        check(f"bad vararg use rejected: {_bad19[:28]}", False)
    except (EvalError, ParseError):
        check(f"bad vararg use rejected: {_bad19[:28]}", True)
for _bad19p in (
        "function y = f(varargin, x)\n y = x;\nend\nr = f(1, 2);",
        "function [varargout, a] = f()\n a = 1;\nend\nr = f();",
        "function y = f(varargout)\n y = 1;\nend\nr = f(1);",
        "function varargin = f()\n varargin = 1;\nend\nr = f();",
        "f = @(varargin, x) x;\nr = f(1, 2);",
        "f = @(varargout) 1;\nr = f(1);"):
    try:
        run_source(_bad19p)
        check(f"bad vararg placement rejected: {_bad19p[:28]}", False)
    except ParseError:
        check(f"bad vararg placement rejected: {_bad19p[:28]}", True)
check("vararg idiom: optional scale with optional extra outputs",
      _vararg("function [y, varargout] = scale(x, varargin)\n"
              " k = 1;\n if length(varargin) >= 1\n"
              "  k = varargin{1};\n end\n y = x * k;\n"
              " if nargout > 1\n  varargout{1} = k;\n end\n"
              " if nargout > 2\n  varargout{2} = nargin;\n end\n"
              "end\n[a, b, c] = scale(10, 3); r = a + b + c;") == 35)

# --- phase 20: classdef classes (value and handle)
_POINT = (
    "classdef Point\n"
    " properties\n"
    "  x = 0\n"
    "  y = 0\n"
    " end\n"
    " properties (Dependent)\n"
    "  r\n"
    " end\n"
    " properties (Constant)\n"
    "  unit = 'm'\n"
    " end\n"
    " methods\n"
    "  function obj = Point(x, y)\n"
    "   if nargin >= 1, obj.x = x; end\n"
    "   if nargin >= 2, obj.y = y; end\n"
    "  end\n"
    "  function d = dist(obj, other)\n"
    "   d = sqrt((obj.x-other.x)^2 + (obj.y-other.y)^2);\n"
    "  end\n"
    "  function obj = move(obj, dx)\n"
    "   obj.x = obj.x + dx;\n"
    "  end\n"
    "  function v = get.r(obj)\n"
    "   v = sqrt(obj.x^2 + obj.y^2);\n"
    "  end\n"
    "  function obj = plus(a, b)\n"
    "   obj = Point(a.x + b.x, a.y + b.y);\n"
    "  end\n"
    "  function obj = uminus(obj)\n"
    "   obj = Point(-obj.x, -obj.y);\n"
    "  end\n"
    "  function [a, b] = coords(obj)\n"
    "   a = obj.x; b = obj.y;\n"
    "  end\n"
    " end\n"
    " methods (Static)\n"
    "  function p = origin()\n"
    "   p = Point(0, 0);\n"
    "  end\n"
    " end\n"
    "end\n")
def _cls(src, var="r"):
    return val(_POINT + src, var)
check("classdef constructor, defaults and property read",
      np.allclose(_cls("p = Point(3, 4); q = Point();"
                       " r = [p.x, p.y, q.x, q.y];"),
                  [[3, 4, 0, 0]]))
check("classdef method, static method and function-style dispatch",
      np.allclose(_cls("p = Point(3, 4);"
                       " r = [p.dist(Point.origin()),"
                       "      dist(p, Point(0, 0))];"), [[5, 5]]))
check("classdef value semantics: move returns a copy, alias is safe",
      np.allclose(_cls("p = Point(3, 4); q = p; q.x = 9;"
                       " p2 = p.move(1);"
                       " r = [p.x, q.x, p2.x];"), [[3, 9, 4]]))
check("classdef dependent property, constant and disp",
      _cls("p = Point(3, 4); r = p.r;")[0, 0] == 5
      and _cls("r = Point.unit;", "r") == "m"
      and run_source(_POINT + "disp(Point(3, 4))").output == [
          "Point with properties:\n    x: 3\n    y: 4\n"
          "    r: 5\n    unit: 'm'"])
check("classdef operator overloading plus and uminus, default eq/ne",
      np.allclose(_cls("s = Point(1, 2) + Point(3, 4);"
                       " n = -Point(1, 2);"
                       " r = [s.x, s.y, n.x, n.y,"
                       "      Point(1, 2) == Point(1, 2),"
                       "      Point(1, 2) ~= Point(1, 3)];"),
                  [[4, 6, -1, -2, 1, 1]]))
check("classdef multi-output method and comma-separated property list",
      np.allclose(_cls("arr = [Point(1, 2), Point(3, 4)];"
                       " [a, b] = arr(2).coords();"
                       " r = [a, b, arr.x];"), [[3, 4, 1, 3]]))
check("classdef object array growth, deal, transpose, reshape, delete",
      np.allclose(_cls("arr = [Point(1, 0), Point(2, 0)];"
                       " arr(4) = Point(4, 0); [arr.y] = deal(9);"
                       " arr(2) = [];"
                       " r = [size(arr), arr.x, arr.y];"),
                  [[1, 3, 1, 0, 4, 9, 9, 9]])
      and _cls("arr = reshape([Point(1,0), Point(2,0),"
               " Point(3,0), Point(4,0)], 2, 2);"
               " r = arr(2, 1).x;")[0, 0] == 2)
check("classdef isa/class/isobject/properties/methods/isprop/ismethod",
      np.allclose(_cls("p = Point(1, 2);"
                       " r = [isa(p, 'Point'), isa(p, 'handle'),"
                       "      isobject(p), isprop(p, 'x'),"
                       "      ismethod(p, 'dist')];"),
                  [[1, 0, 1, 1, 1]])
      and _cls("r = class(Point());", "r") == "Point"
      and [row[0] for row in
           _cls("r = properties(Point());", "r").data] == ["x", "y", "r", "unit"]
      and "dist" in [row[0] for row in
                     _cls("r = methods('Point');", "r").data])
check("classdef help for the class and one method",
      "classdef Point" in _cls("r = help('Point');", "r")
      and "dist(obj, other)" in _cls("r = help('Point.dist');", "r"))
check("classdef constructor handle and declared arity",
      np.allclose(_cls("f = @Point; p = f(3, 4);"
                       " r = [p.x, nargin(@Point), nargout(@Point)];"),
                  [[3, 2, 1]]))
_ACCOUNT = (
    "classdef Account\n"
    " properties (Access = private)\n"
    "  balance = 0\n"
    " end\n"
    " properties (SetAccess = private)\n"
    "  id = 7\n"
    " end\n"
    " methods\n"
    "  function obj = Account(b)\n"
    "   if nargin >= 1, obj.balance = b; end\n"
    "  end\n"
    "  function obj = deposit(obj, amt)\n"
    "   obj.balance = obj.balance + amt;\n"
    "  end\n"
    "  function b = getBalance(obj)\n"
    "   b = obj.balance;\n"
    "  end\n"
    " end\n"
    " methods (Access = private)\n"
    "  function s = secret(obj)\n"
    "   s = 42;\n"
    "  end\n"
    " end\n"
    "end\n")
check("classdef private property and method work inside the class",
      val(_ACCOUNT + "a = Account(10); a = a.deposit(5);"
          " r = a.getBalance();", "r")[0, 0] == 15
      and val(_ACCOUNT + "a = Account(10); r = a.id;", "r")[0, 0] == 7)
_COUNTER = (
    "classdef Counter < handle\n"
    " properties\n"
    "  n = 0\n"
    " end\n"
    " methods\n"
    "  function inc(obj)\n"
    "   obj.n = obj.n + 1;\n"
    "  end\n"
    " end\n"
    "end\n"
    "function bump(c)\n"
    " c.inc();\n"
    "end\n")
check("handle class: alias, function argument and identity eq",
      np.allclose(val(_COUNTER + "c = Counter(); d = c; c.inc();"
                      " bump(c);"
                      " r = [c.n, d.n, c == d, c == Counter()];",
                      "r"), [[2, 2, 1, 0]]))
_SHAPE = (
    "classdef Shape\n"
    " properties (Access = protected)\n"
    "  name = 'shape'\n"
    " end\n"
    " methods\n"
    "  function obj = Shape(name)\n"
    "   if nargin >= 1, obj.name = name; end\n"
    "  end\n"
    "  function s = label(obj)\n"
    "   s = obj.name;\n"
    "  end\n"
    " end\n"
    "end\n"
    "classdef Circle < Shape\n"
    " properties\n"
    "  radius = 1\n"
    " end\n"
    " methods\n"
    "  function obj = Circle(radius)\n"
    "   obj@Shape('circle');\n"
    "   obj.radius = radius;\n"
    "  end\n"
    "  function a = area(obj)\n"
    "   a = pi * obj.radius^2;\n"
    "  end\n"
    "  function s = label(obj)\n"
    "   s = [label@Shape(obj) '!'];\n"
    "  end\n"
    " end\n"
    "end\n")
check("classdef inheritance: superclass constructor, override, isa",
      abs(val(_SHAPE + "c = Circle(2); r = c.area();", "r")[0, 0]
          - 12.566370614359172) < 1e-12
      and val(_SHAPE + "c = Circle(2); r = c.label();", "r")
      == "circle!"
      and np.allclose(val(_SHAPE + "c = Circle(2);"
                          " r = [isa(c, 'Shape'), isa(c, 'Circle'),"
                          "      isa(c, 'Point')];", "r"),
                      [[1, 1, 0]]))
check("classdef subclass without constructor passes args up",
      np.allclose(val(
          "classdef A\n properties\n  x = 0\n end\n methods\n"
          "  function obj = A(x)\n   obj.x = x;\n  end\n end\nend\n"
          "classdef B < A\n properties\n  y = 1\n end\nend\n"
          "b = B(7); r = [b.x, b.y];", "r"), [[7, 1]]))
check("classdef property size/type validation and typed default",
      np.allclose(val(
          "classdef V\n properties\n"
          "  x (1,1) double = 0\n"
          "  v (1,:) double\n"
          "  name (1,:) char = 'a'\n"
          " end\nend\n"
          "v = V(); v.x = true; r = [v.x, length(v.v)];", "r"),
          [[1, 0]])
      and val("classdef V\n properties\n  x (1,1) double\n end\nend\n"
              "v = V(); r = v.x;", "r")[0, 0] == 0)
check("classdef dependent set accessor converts back",
      np.allclose(val(
          "classdef Temp\n properties\n  celsius = 0\n end\n"
          " properties (Dependent)\n  fahrenheit\n end\n"
          " methods\n"
          "  function v = get.fahrenheit(obj)\n"
          "   v = obj.celsius * 9/5 + 32;\n  end\n"
          "  function obj = set.fahrenheit(obj, v)\n"
          "   obj.celsius = (v - 32) * 5/9;\n  end\n"
          " end\nend\n"
          "t = Temp(); t.fahrenheit = 212;"
          " r = [t.celsius, t.fahrenheit];", "r"), [[100, 212]]))
check("classdef private constructor with static factory",
      val("classdef S\n properties\n  x = 1\n end\n"
          " methods (Access = private)\n"
          "  function obj = S()\n  end\n end\n"
          " methods (Static)\n"
          "  function obj = instance()\n   obj = S();\n  end\n"
          " end\nend\n"
          "a = S.instance(); r = a.x;", "r")[0, 0] == 1)
check("classdef nested function and anonymous handle keep private access",
      np.allclose(val(
          "classdef A\n properties (Access = private)\n  x = 10\n"
          " end\n methods\n"
          "  function [r, f] = probe(obj)\n"
          "   function y = inner()\n    y = obj.x + 1;\n   end\n"
          "   r = inner();\n   f = @() obj.x + 2;\n  end\n"
          " end\nend\n"
          "a = A(); [r, f] = a.probe(); r = [r, f()];", "r"),
          [[11, 12]]))
check("classdef object in cell/struct, callback property, dynamic name",
      np.allclose(_cls("C = {Point(3, 4)}; s.p = Point(1, 1);"
                       " C{1}.x = 9; n = 'y';"
                       " r = [C{1}.x, s.p.x, Point(3, 4).(n)];"),
                  [[9, 1, 4]])
      and val("classdef P\n properties\n  cb\n end\nend\n"
              "p = P(); p.cb = @(x) x * 2; r = p.cb(21);",
              "r")[0, 0] == 42)
check("classdef default value is fresh for every object",
      np.allclose(val(
          "classdef P\n properties\n  v = [1 2]\n end\nend\n"
          "a = P(); b = P(); a.v(1) = 9; r = [a.v(1), b.v(1)];",
          "r"), [[9, 1]]))
check("classdef for loop over object array columns",
      _cls("s = 0; for q = [Point(1,0), Point(2,0), Point(3,0)]\n"
           " s = s + q.x;\nend\nr = s;")[0, 0] == 6)
_r20 = ReplSession()
_out20 = []
for _line20 in ("classdef P", " properties", "  x = 1", " end",
                " methods", "  function y = m(obj)",
                "   y = obj.x * 2;", "  end", " end", "end",
                "p = P()", "p.m()", "whos"):
    _out20 = _r20.feed(_line20)
check("repl classdef multiline, method echo and whos class name",
      repl_incomplete("classdef P\n properties\n  x = 1\n")
      and _out20 == ["ans          1x1      double",
                     "p            1x1      P"])
for _bad20 in (
        _ACCOUNT + "a = Account(1); r = a.balance;",
        _ACCOUNT + "a = Account(1); r = a.secret();",
        _ACCOUNT + "a = Account(1); a.id = 3;",
        _POINT + "p = Point(1, 2); p.foo = 3;",
        _POINT + "p = Point(1, 2); r = p.foo;",
        _POINT + "p = Point(1, 2); r = p.foo();",
        _POINT + "Point.unit = 'cm';",
        _POINT + "p = Point(1, 2); p.r = 5;",
        _POINT + "p = Point(1, 2); r = p - Point(1, 1);",
        "classdef V\n properties\n  x (1,1) double = 0\n end\nend\n"
        "v = V(); v.x = [1 2];",
        "classdef V\n properties\n  x (1,1) double = 0\n end\nend\n"
        "v = V(); v.x = 'hi';",
        "classdef P\n properties\n  x = 0\n end\nend\np = P(1);",
        "classdef P < Nope\nend\n",
        "classdef P\n properties\n  x = 0\n  x = 1\n end\nend\n",
        "classdef P\n properties\n  m = 0\n end\n methods\n"
        "  function y = m(obj)\n   y = 1;\n  end\n end\nend\n",
        "classdef P\n events\n  Rang\n end\nend\n",
        "classdef P < handle & handle\nend\n"):
    try:
        run_source(_bad20)
        check(f"bad classdef use rejected: {_bad20[:28]}", False)
    except (EvalError, ParseError):
        check(f"bad classdef use rejected: {_bad20[:28]}", True)

# --- phase 21: set operations unique/union/intersect/setdiff/setxor
def _env21(src):
    return run_source(src).env


_e = _env21("[C, ia, ic] = unique([9 2 9 5]);")
check("unique sorted with first-occurrence ia and ic",
      np.allclose(_e["C"], [[2, 5, 9]])
      and np.allclose(_e["ia"], [[2], [4], [1]])
      and np.allclose(_e["ic"], [[3, 1, 3, 2]]))
_e = _env21("[C, ia, ic] = unique([9 2 9 5], 'stable', 'last');")
check("unique stable order with last-occurrence ia",
      np.allclose(_e["C"], [[9, 2, 5]])
      and np.allclose(_e["ia"], [[3], [2], [4]])
      and np.allclose(_e["ic"], [[1, 2, 1, 3]]))
_e = _env21("A = [3 1; 1 3]; [C, ia, ic] = unique(A);"
            " B = C(ic); D = A(ia);")
check("unique matrix is a column, ic keeps A's shape, C(ic) rebuilds A",
      np.allclose(_e["C"], [[1], [3]])
      and np.allclose(_e["ia"], [[2], [1]])
      and np.allclose(_e["ic"], [[2, 1], [1, 2]])
      and np.allclose(_e["B"], [[3, 1], [1, 3]])
      and np.allclose(_e["D"], [[1], [3]]))
_e = _env21("[C, ia, ic] = unique([5 5 0/0 0/0]);")
check("unique treats every NaN as distinct, NaNs last",
      _e["C"].shape == (1, 3) and _e["C"][0, 0] == 5
      and np.isnan(_e["C"][0, 1:]).all()
      and np.allclose(_e["ia"], [[1], [3], [4]])
      and np.allclose(_e["ic"], [[1, 1, 2, 3]]))
check("unique orders -Inf and Inf",
      np.allclose(val("C = unique([1/0, 1, -1/0, 1/0]);", "C"),
                  [[-np.inf, 1, np.inf]]))
_e = _env21("[C, ia, ic] = unique([3 4; 1 2; 3 4], 'rows');")
check("unique rows sorted lexicographically with ia/ic",
      np.allclose(_e["C"], [[1, 2], [3, 4]])
      and np.allclose(_e["ia"], [[2], [1]])
      and np.allclose(_e["ic"], [[2], [1], [2]]))
_e = _env21("[C, ia, ic] = unique([3 4; 1 2; 3 4], 'rows', 'stable');")
check("unique rows stable keeps appearance order",
      np.allclose(_e["C"], [[3, 4], [1, 2]])
      and np.allclose(_e["ia"], [[1], [2]])
      and np.allclose(_e["ic"], [[1], [2], [1]]))
check("unique rows holding NaN never merge",
      val("C = unique([1 0/0; 1 0/0], 'rows');", "C").shape == (2, 2))
_e = _env21("[C, ia, ib] = union([5 7 1], [3 1 1]);")
check("union sorted, ia/ib in C order, common value from A",
      np.allclose(_e["C"], [[1, 3, 5, 7]])
      and np.allclose(_e["ia"], [[3], [1], [2]])
      and np.allclose(_e["ib"], [[1]]))
_e = _env21("[C, ia, ib] = union([5 7 1], [3 1], 'stable');")
check("union stable is A then B appearance order",
      np.allclose(_e["C"], [[5, 7, 1, 3]])
      and np.allclose(_e["ia"], [[1], [2], [3]])
      and np.allclose(_e["ib"], [[1]]))
_e = _env21("[C, ia, ib] = intersect([3 1 2 1], [1 3 3]);")
check("intersect sorted with first-occurrence ia/ib",
      np.allclose(_e["C"], [[1, 3]])
      and np.allclose(_e["ia"], [[2], [1]])
      and np.allclose(_e["ib"], [[1], [2]]))
_e = _env21("[C, ia, ib] = intersect([3 1 2], [1 3], 'stable');")
check("intersect stable follows A order",
      np.allclose(_e["C"], [[3, 1]])
      and np.allclose(_e["ia"], [[1], [2]])
      and np.allclose(_e["ib"], [[2], [1]]))
_e = _env21("[C, ia] = setdiff([4 2 4 1 3], [3 4]);")
check("setdiff sorted with ia",
      np.allclose(_e["C"], [[1, 2]])
      and np.allclose(_e["ia"], [[4], [2]]))
_e = _env21("[C, ia] = setdiff([4 2 4 1 3], [3 4], 'stable');")
check("setdiff stable follows A order",
      np.allclose(_e["C"], [[2, 1]])
      and np.allclose(_e["ia"], [[2], [4]]))
_e = _env21("[C, ia, ib] = setxor([1 2 3], [3 4]);")
check("setxor sorted with ia/ib",
      np.allclose(_e["C"], [[1, 2, 4]])
      and np.allclose(_e["ia"], [[1], [2]])
      and np.allclose(_e["ib"], [[2]]))
_e = _env21("[C, ia, ib] = setxor([3 1], [3 2], 'stable');")
check("setxor stable is A-only then B-only",
      np.allclose(_e["C"], [[1, 2]])
      and np.allclose(_e["ia"], [[2]])
      and np.allclose(_e["ib"], [[2]]))
check("set orientation: both rows row, else column, setdiff follows A",
      val("C = union([1; 2], [2 3]);", "C").shape == (3, 1)
      and val("C = intersect([1; 2], [2; 3]);", "C").shape == (1, 1)
      and np.allclose(val("C = setdiff([1 2], [2; 3]);", "C"), [[1]])
      and val("C = unique(7);", "C").shape == (1, 1))
check("set empty results keep MATLAB empty shapes",
      val("C = unique([]);", "C").shape == (0, 0)
      and val("C = unique(zeros(1, 0));", "C").shape == (1, 0)
      and val("C = unique(zeros(0, 3));", "C").shape == (0, 1)
      and val("C = intersect([1], [2]);", "C").shape == (1, 0)
      and val("[C, ia] = setdiff([1; 2], [1; 2]);", "C").shape == (0, 1)
      and val("[C, ia] = setdiff([1; 2], [1; 2]);", "ia").shape == (0, 1)
      and val("C = union([], []);", "C").shape == (0, 0))
_e = _env21("[C, ia, ib] = union([1 2; 3 4], [3 4; 5 6], 'rows');"
            " [D, ja, jb] = intersect([1 2; 3 4], [3 4; 5 6], 'rows');"
            " [E, ka] = setdiff([1 2; 3 4], [3 4; 5 6], 'rows');"
            " [F, la, lb] = setxor([1 2; 3 4], [3 4; 5 6], 'rows');")
check("binary set ops with rows and their index vectors",
      np.allclose(_e["C"], [[1, 2], [3, 4], [5, 6]])
      and np.allclose(_e["ia"], [[1], [2]])
      and np.allclose(_e["ib"], [[2]])
      and np.allclose(_e["D"], [[3, 4]])
      and np.allclose(_e["ja"], [[2]]) and np.allclose(_e["jb"], [[1]])
      and np.allclose(_e["E"], [[1, 2]])
      and np.allclose(_e["ka"], [[1]])
      and np.allclose(_e["F"], [[1, 2], [5, 6]])
      and np.allclose(_e["la"], [[1]]) and np.allclose(_e["lb"], [[2]]))
_e = _env21("[C, ia, ic] = unique({'b', 'a'; 'b', 'c'});")
check("unique cellstr is a column cell, ic keeps the cell shape",
      isinstance(_e["C"], CellArray) and _e["C"].shape == (3, 1)
      and [r[0] for r in _e["C"].data] == ["a", "b", "c"]
      and np.allclose(_e["ia"], [[3], [1], [4]])
      and np.allclose(_e["ic"], [[2, 1], [2, 3]]))
_e = _env21("U = union({'b', 'a'}, {'c', 'a'});"
            " I = intersect({'b', 'a'}, {'a', 'c'});"
            " D = setdiff({'b', 'a'}, {'a'});"
            " X = setxor({'a', 'b'}, {'b', 'c'}, 'stable');")
check("cellstr union/intersect/setdiff/setxor",
      [r[0] for r in _e["U"].data] == ["a", "b", "c"]
      and [r[0] for r in _e["I"].data] == ["a"]
      and [r[0] for r in _e["D"].data] == ["b"]
      and [r[0] for r in _e["X"].data] == ["a", "c"])
check("char set ops work character by character",
      val("C = unique('banana');", "C") == "abn"
      and val("C = union('banana', 'band');", "C") == "abdn"
      and val("C = intersect('banana', 'band');", "C") == "abn"
      and val("C = setdiff('banana', 'an');", "C") == "b"
      and val("C = setxor('abc', 'bcd');", "C") == "ad")
_e = _env21("U = unique(logical([1 0 1]));"
            " I = intersect(logical([1 0]), logical([0 1]));"
            " M = union(logical([1 0]), [2]);")
check("logical set ops stay logical, mixed with double widens",
      _e["U"].dtype == bool and list(_e["U"][0]) == [False, True]
      and _e["I"].dtype == bool and list(_e["I"][0]) == [False, True]
      and _e["M"].dtype == float
      and np.allclose(_e["M"], [[0, 1, 2]]))
check("NaN in binary set ops: never common, always kept",
      np.allclose(val("C = intersect([1 0/0], [0/0 1]);", "C"), [[1]])
      and np.isnan(val("C = setdiff([1 0/0 0/0], [1]);", "C")).all()
      and val("C = setdiff([1 0/0 0/0], [1]);", "C").shape == (1, 2)
      and val("C = union([0/0 1], [0/0 2]);", "C").shape == (1, 4)
      and np.allclose(val("C = union([0/0 1], [0/0 2]);", "C")[0, :2],
                      [1, 2]))
_e = _env21("A = cat(3, [2 1], [1 2]); [C, ia, ic] = unique(A);")
check("unique ND array: column result, ic keeps ND shape",
      np.allclose(_e["C"], [[1], [2]])
      and _e["ic"].shape == (1, 2, 2)
      and np.allclose(_e["ic"][:, :, 0], [[2, 1]])
      and np.allclose(_e["ic"][:, :, 1], [[1, 2]]))
check("unique merges -0 and 0, keeping the picked occurrence",
      val("C = unique([0 * -1, 0]);", "C").shape == (1, 1)
      and np.signbit(val("C = unique([0 * -1, 0]);", "C")[0, 0])
      and not np.signbit(
          val("C = unique([0 * -1, 0], 'last');", "C")[0, 0]))
check("set builtin arity and help",
      val("n = nargout(@unique);", "n")[0, 0] == 3
      and val("n = nargout(@setdiff);", "n")[0, 0] == 2
      and "unique(A)" in val("s = help('unique');", "s")
      and "setxor" in builtin_help())
for _bad21 in (
        "C = unique([1 2], 'bogus');",
        "C = unique([1 2], 'sorted', 'stable');",
        "C = unique([1 2], 'first', 'last');",
        "C = union([1], [2], 'first');",
        "C = union([1 2], [1 2 3], 'rows');",
        "C = unique({'a'}, 'rows');",
        "C = union({'a'}, [1]);",
        "C = unique({1, 2});",
        "s.x = 1; C = unique(s);",
        "C = unique();",
        "C = intersect([1]);",
        "C = unique([1 2], 3);",
        "C = setdiff('ab', [1]);"):
    try:
        run_source(_bad21)
        check(f"bad set op rejected: {_bad21}", False)
    except (EvalError, ParseError):
        check(f"bad set op rejected: {_bad21}", True)

# --- phase 22: sort/sortrows/find/ismember
def _env22(src):
    return run_source(src).env


_e = _env22("[B, I] = sort([30 10 20 10]);")
check("sort row vector stable with index B=A(I)",
      np.allclose(_e["B"], [[10, 10, 20, 30]])
      and np.allclose(_e["I"], [[2, 4, 3, 1]]))
_e = _env22("[B, I] = sort([3; 1; 2], 'descend');")
check("sort column descend",
      np.allclose(_e["B"], [[3], [2], [1]])
      and np.allclose(_e["I"], [[1], [3], [2]]))
_e = _env22("B = sort([3 1; 2 4]); [C, I] = sort([3 1; 2 4], 2);"
            " [D, J] = sort([3 1; 2 4], 2, 'descend');")
check("sort matrix columns by default, dim 2 rows",
      np.allclose(_e["B"], [[2, 1], [3, 4]])
      and np.allclose(_e["C"], [[1, 3], [2, 4]])
      and np.allclose(_e["I"], [[2, 1], [1, 2]])
      and np.allclose(_e["D"], [[3, 1], [4, 2]])
      and np.allclose(_e["J"], [[1, 2], [2, 1]]))
_e = _env22("A = cat(3, [2 1], [1 2]); B = sort(A); C = sort(A, 3);"
            " [D, I] = sort(A, 2);")
check("sort ND along first non-singleton dim and explicit dim 3",
      np.allclose(_e["B"][:, :, 0], [[1, 2]])
      and np.allclose(_e["B"][:, :, 1], [[1, 2]])
      and np.allclose(_e["C"][:, :, 0], [[1, 1]])
      and np.allclose(_e["C"][:, :, 1], [[2, 2]])
      and np.allclose(_e["D"][:, :, 0], [[1, 2]])
      and np.allclose(_e["I"][:, :, 0], [[2, 1]]))
_e = _env22("B = sort([3 0/0 1 0/0]); C = sort([3 0/0 1], 'descend');"
            " D = sort([3 0/0 1], 'MissingPlacement', 'first');"
            " E = sort([3 0/0 1], 'descend', 'MissingPlacement', 'last');")
check("sort NaN last ascending, first descending, MissingPlacement pins",
      np.allclose(_e["B"][0, :2], [1, 3]) and np.isnan(_e["B"][0, 2:]).all()
      and np.isnan(_e["C"][0, 0])
      and np.allclose(_e["C"][0, 1:], [3, 1])
      and np.isnan(_e["D"][0, 0])
      and np.allclose(_e["D"][0, 1:], [1, 3])
      and np.allclose(_e["E"][0, :2], [3, 1]) and np.isnan(_e["E"][0, 2]))
_e = _env22("[B, I] = sort({'pear', 'apple', 'fig'});"
            " C = sort({'b', 'a'; 'd', 'c'}); D = sort('cba');"
            " E = sort(logical([1 0 1])); F = sort([2 1], 5);"
            " [G, J] = sort([2 1], 5);")
check("sort cellstr, char, logical; dim past end is identity",
      [r for r in _e["B"].data[0]] == ["apple", "fig", "pear"]
      and np.allclose(_e["I"], [[2, 3, 1]])
      and _e["C"].data == [["b", "a"], ["d", "c"]]
      and _e["D"] == "abc"
      and _e["E"].dtype == bool and list(_e["E"][0]) == [False, True, True]
      and np.allclose(_e["F"], [[2, 1]])
      and np.allclose(_e["J"], [[1, 1]]))
check("sort empty shapes preserved",
      val("B = sort([]);", "B").shape == (0, 0)
      and val("B = sort(zeros(0, 3));", "B").shape == (0, 3)
      and val("B = sort(zeros(1, 0));", "B").shape == (1, 0))
_e = _env22("[B, I] = sortrows([2 5; 1 9; 2 3]);")
check("sortrows lexicographic with B=A(I,:)",
      np.allclose(_e["B"], [[1, 9], [2, 3], [2, 5]])
      and np.allclose(_e["I"], [[2], [3], [1]]))
_e = _env22("[B, I] = sortrows([2 5; 1 9; 2 3], [1, -2]);"
            " C = sortrows([2 5; 1 9; 2 3], 2);"
            " D = sortrows([2 5; 1 9; 2 3], [1 2], {'ascend', 'descend'});"
            " E = sortrows([2 5; 1 9], 'descend');")
check("sortrows negative column, single key, direction cell, descend",
      np.allclose(_e["B"], [[1, 9], [2, 5], [2, 3]])
      and np.allclose(_e["I"], [[2], [1], [3]])
      and np.allclose(_e["C"], [[2, 3], [2, 5], [1, 9]])
      and np.allclose(_e["D"], _e["B"])
      and np.allclose(_e["E"], [[2, 5], [1, 9]]))
_e = _env22("[B, I] = sortrows([1 2; 1 2; 0 9]);"
            " C = sortrows([1 0/0; 1 2; 0 5]);"
            " [D, J] = sortrows({'b', 'x'; 'a', 'y'});"
            " E = sortrows(logical([1 0; 0 1]));")
check("sortrows stable ties, NaN last in its column, cellstr, logical",
      np.allclose(_e["I"], [[3], [1], [2]])
      and np.allclose(_e["C"][:2], [[0, 5], [1, 2]])
      and np.isnan(_e["C"][2, 1])
      and _e["D"].data == [["a", "y"], ["b", "x"]]
      and np.allclose(_e["J"], [[2], [1]])
      and _e["E"].dtype == bool
      and _e["E"].tolist() == [[False, True], [True, False]])
check("sortrows empty keeps shape, index 0x1",
      val("B = sortrows(zeros(0, 2));", "B").shape == (0, 2)
      and val("[B, I] = sortrows(zeros(0, 2));", "I").shape == (0, 1))
_e = _env22("k = find([0 5; 0 7]); r = find([0 5 0 7]);"
            " c = find([0; 5; 0; 7]);")
check("find linear indices column-major, row in row out",
      np.allclose(_e["k"], [[3], [4]])
      and np.allclose(_e["r"], [[2, 4]])
      and np.allclose(_e["c"], [[2], [4]]))
_e = _env22("[row, col, v] = find([0 5; 3 0]);"
            " [r2, c2] = find([0 5 0 7]);")
check("find row/col/v are column vectors",
      np.allclose(_e["row"], [[2], [1]])
      and np.allclose(_e["col"], [[1], [2]])
      and np.allclose(_e["v"], [[3], [5]])
      and np.allclose(_e["r2"], [[1], [1]])
      and np.allclose(_e["c2"], [[2], [4]]))
_e = _env22("a = find([1 0 1 1], 2); b = find([1 0 1 1], 2, 'last');"
            " c = find([1 0 1], 10); d = find([0/0 0 2]);")
check("find n first/last ascending, n past count, NaN nonzero",
      np.allclose(_e["a"], [[1, 3]])
      and np.allclose(_e["b"], [[3, 4]])
      and np.allclose(_e["c"], [[1, 3]])
      and np.allclose(_e["d"], [[1, 3]]))
check("find empty results keep MATLAB shapes",
      val("k = find([]);", "k").shape == (0, 1)
      and val("k = find(zeros(1, 3));", "k").shape == (1, 0)
      and val("k = find(zeros(2, 3));", "k").shape == (0, 1)
      and val("[r, c, v] = find(zeros(2, 2));", "v").shape == (0, 1))
_e = _env22("[r, c, v] = find(logical([1 0; 0 1])); k = find('ab');")
check("find logical v stays logical, char all nonzero",
      _e["v"].dtype == bool and _e["v"].tolist() == [[True], [True]]
      and np.allclose(_e["k"], [[1, 2]]))
_e = _env22("[Lia, Locb] = ismember([3 1 4; 1 3 2], [1 2 3]);")
check("ismember Lia same shape, Locb first index or 0",
      _e["Lia"].dtype == bool
      and _e["Lia"].tolist() == [[True, True, False],
                                 [True, True, True]]
      and np.allclose(_e["Locb"], [[3, 1, 0], [1, 3, 2]]))
_e = _env22("[Lia, Locb] = ismember([2 2 1], [2 2 1 2]);"
            " [L2, loc2] = ismember([0/0 1], [0/0 1]);")
check("ismember Locb is lowest index, NaN never a member",
      np.allclose(_e["Locb"], [[1, 1, 3]])
      and _e["L2"].tolist() == [[False, True]]
      and np.allclose(_e["loc2"], [[0, 2]]))
_e = _env22("[Lia, Locb] = ismember([1 2; 3 4; 5 6; 1 2],"
            " [3 4; 1 2], 'rows');")
check("ismember rows column outputs",
      _e["Lia"].tolist() == [[True], [True], [False], [True]]
      and np.allclose(_e["Locb"], [[2], [1], [0], [2]]))
_e = _env22("[Lia, Locb] = ismember({'b', 'a'; 'c', 'a'}, {'a', 'b'});"
            " [L2, loc2] = ismember('ab', {'b', 'a'});"
            " L3 = ismember(logical([1 0]), [0 2]);")
check("ismember cellstr shape, char against cellstr, logical widening",
      _e["Lia"].tolist() == [[True, True], [False, True]]
      and np.allclose(_e["Locb"], [[2, 1], [0, 1]])
      and np.allclose(_e["loc2"], [[2, 1]])
      and _e["L3"].tolist() == [[False, True]])
check("ismember empty shapes",
      val("L = ismember([], [1]);", "L").shape == (0, 0)
      and val("[L, loc] = ismember(zeros(0, 2), [1 2], 'rows');",
              "L").shape == (0, 1)
      and val("L = ismember([1 2], []);", "L").tolist()
      == [[False, False]])
check("sort/find/ismember arity and help",
      val("n = nargout(@sort);", "n")[0, 0] == 2
      and val("n = nargout(@find);", "n")[0, 0] == 3
      and val("n = nargout(@ismember);", "n")[0, 0] == 2
      and "sortrows(A" in val("s = help('sortrows');", "s")
      and "ismember" in builtin_help())
for _bad22 in (
        "B = sort();",
        "B = sort([1 2], 0);",
        "B = sort([1 2], 1.5);",
        "B = sort([1 2], 'up');",
        "B = sort([1 2], 'MissingPlacement', 'middle');",
        "B = sort({1, 2});",
        "s.x = 1; B = sort(s);",
        "B = sortrows([1 2], 3);",
        "B = sortrows([1 2], 0);",
        "B = sortrows([1 2], -1, 'ascend');",
        "B = sortrows([1 2; 3 4], [1 2], {'ascend', 'descend', 'ascend'});",
        "k = find();",
        "k = find([1 0], 0);",
        "k = find([1 0], 1.5);",
        "k = find([1 0], 1, 'middle');",
        "k = find({1, 0});",
        "L = ismember([1]);",
        "L = ismember([1 2], [1 2 3], 'rows');",
        "L = ismember({'a'}, [1]);",
        "L = ismember([1], [1], 'legacy');"):
    try:
        run_source(_bad22)
        check(f"bad sort/search rejected: {_bad22}", False)
    except (EvalError, ParseError):
        check(f"bad sort/search rejected: {_bad22}", True)


# --- phase 23: linear algebra eig/svd/qr/lu/chol and A\b
def _env23(src):
    return run_source(src).env


_e = _env23("A = [2 1; 1 2]; d = eig(A); [V, D] = eig(A);")
check("eig symmetric ascending, A*V = V*D, V orthonormal",
      np.allclose(_e["d"], [[1], [3]])
      and np.allclose(_e["A"] @ _e["V"], _e["V"] @ _e["D"])
      and np.allclose(_e["V"].T @ _e["V"], np.eye(2))
      and np.allclose(np.diag(_e["D"]), [1, 3]))
_e = _env23("A = [1 2; 0 3]; [V, D] = eig(A); d = eig(A); b = isreal(d);")
check("eig triangular real eigenvalues, reconstruction",
      np.allclose(sorted(_e["d"].ravel()), [1, 3])
      and np.allclose(_e["A"] @ _e["V"], _e["V"] @ _e["D"])
      and _e["b"][0, 0] == 1)
_e = _env23("[V, D] = eig([0, -1; 1, 0]); d = diag(D);"
            " r = real(d); i = imag(d); c = conj(d); b = isreal(d);"
            " W = V'; W2 = V.';")
check("eig rotation complex pair, real/imag/conj/isreal",
      np.allclose(_e["r"], [[0], [0]])
      and np.allclose(_e["i"], [[1], [-1]])
      and np.allclose(_e["c"], [[-1j], [1j]])
      and _e["b"][0, 0] == 0)
check("ctranspose conjugates, plain transpose does not",
      np.allclose(_e["W"], _e["V"].conj().T)
      and np.allclose(_e["W2"], _e["V"].T)
      and not np.allclose(_e["W"], _e["W2"]))
check("disp of complex eigenvalues shows i",
      run_source("disp(eig([0, -1; 1, 0]))").output == ["1i\n-1i"])
check("eig empty shapes",
      val("d = eig([]);", "d").shape == (0, 1)
      and val("[V, D] = eig([]);", "V").shape == (0, 0))

_e = _env23("A = [3 0; 0 1]; s = svd(A); [U, S, V] = svd(A);")
check("svd singular values descending, A = U*S*V'",
      np.allclose(_e["s"], [[3], [1]])
      and np.allclose(_e["U"] @ _e["S"] @ _e["V"].T, _e["A"]))
_e = _env23("A = [1 2; 3 4; 5 6]; [U, S, V] = svd(A);"
            " [Ue, Se, Ve] = svd(A, 'econ'); s = svd(A);")
check("svd rectangular full and econ shapes, reconstruction",
      _e["U"].shape == (3, 3) and _e["S"].shape == (3, 2)
      and _e["V"].shape == (2, 2)
      and _e["Ue"].shape == (3, 2) and _e["Se"].shape == (2, 2)
      and np.allclose(_e["Ue"] @ _e["Se"] @ _e["Ve"].T, _e["A"])
      and np.allclose(_e["s"].ravel(), np.diag(_e["Se"])))

_e = _env23("A = [1 2; 3 4; 5 6]; [Q, R] = qr(A); R1 = qr(A);"
            " [Qe, Re] = qr(A, 'econ'); [Q0, R0] = qr(A, 0);")
check("qr full/econ shapes, Q orthonormal, Q*R = A, R upper",
      _e["Q"].shape == (3, 3) and _e["R"].shape == (3, 2)
      and _e["Qe"].shape == (3, 2) and _e["Re"].shape == (2, 2)
      and np.allclose(_e["Q"].T @ _e["Q"], np.eye(3))
      and np.allclose(_e["Q"] @ _e["R"], _e["A"])
      and np.allclose(_e["Qe"] @ _e["Re"], _e["A"])
      and np.allclose(_e["R1"], _e["R"])
      and np.allclose(_e["R0"], _e["Re"])
      and abs(_e["R"][1, 0]) < 1e-12 and abs(_e["R"][2, 0]) < 1e-12)
_e = _env23("A = [1 10 2; 3 4 5]; [Q, R, P] = qr(A);"
            " [Q2, R2, p] = qr(A, 'vector');")
check("qr pivoting A*P = Q*R, vector form A(:,p) = Q*R",
      np.allclose(_e["A"] @ _e["P"], _e["Q"] @ _e["R"])
      and np.allclose(_e["A"][:, _e["p"].astype(int).ravel() - 1],
                      _e["Q2"] @ _e["R2"]))

_e = _env23("A = [2 1; 4 3]; [L, U, P] = lu(A); [L2, U2] = lu(A);"
            " Y = lu(A); [L3, U3, p] = lu(A, 'vector');")
check("lu P*A = L*U, unit diagonal, two-output A = L*U",
      np.allclose(_e["P"] @ _e["A"], _e["L"] @ _e["U"])
      and np.allclose(np.diag(_e["L"]), [1, 1])
      and np.allclose(_e["L2"] @ _e["U2"], _e["A"])
      and np.allclose(_e["A"][_e["p"].astype(int).ravel() - 1, :],
                      _e["L3"] @ _e["U3"]))
check("lu single output combines strictly-lower L and U",
      np.allclose((np.tril(_e["Y"], -1) + np.eye(2)) @ np.triu(_e["Y"]),
                  _e["P"] @ _e["A"]))
_e = _env23("A = [1 2; 3 4; 5 6]; [L, U, P] = lu(A);")
check("lu rectangular shapes and P*A = L*U",
      _e["L"].shape == (3, 2) and _e["U"].shape == (2, 2)
      and np.allclose(_e["P"] @ _e["A"], _e["L"] @ _e["U"]))

_e = _env23("A = [4 1; 1 4]; R = chol(A); L = chol(A, 'lower');"
            " [R2, p] = chol(A);")
check("chol R'*R = A, lower L*L' = A, p = 0 on success",
      np.allclose(_e["R"].T @ _e["R"], _e["A"])
      and np.allclose(_e["L"] @ _e["L"].T, _e["A"])
      and np.allclose(_e["R"], np.triu(_e["R"]))
      and _e["p"][0, 0] == 0)
_e = _env23("R = chol([4 1; 99 4]); [R2, p] = chol([1 2; 2 1]);"
            " [R3, p3] = chol(0);")
check("chol reads named triangle only; failure p and leading block",
      np.allclose(_e["R"].T @ _e["R"], [[4, 1], [1, 4]])
      and _e["p"][0, 0] == 2 and np.allclose(_e["R2"], [[1]])
      and _e["p3"][0, 0] == 1 and _e["R3"].shape == (0, 0))

_e = _env23("A = [2 1; 1 3]; x = A\\[1; 2]; X = A\\[1 0; 0 1];"
            " s = 2\\6; t = 1 + 2\\6; E = [2 4].\\[6 8];")
check("mldivide square solve, multiple RHS, scalar, .\\ elementwise",
      np.allclose(_e["x"], [[0.2], [0.6]])
      and np.allclose(_e["X"], np.linalg.inv(_e["A"]))
      and _e["s"][0, 0] == 3 and _e["t"][0, 0] == 4
      and np.allclose(_e["E"], [[3, 2]]))
_e = _env23("A = [1 0; 0 1; 1 1]; y = A\\[1; 2; 2];")
check("mldivide overdetermined least squares, no warning",
      np.allclose(_e["y"], [[2 / 3], [5 / 3]])
      and run_source("A = [1 0; 0 1; 1 1]; y = A\\[1; 2; 2];").output
      == [])
_e = _env23("A = [1 1 0; 0 1 1]; x = A\\[2; 2];")
check("mldivide underdetermined basic solution (<= m nonzeros)",
      np.allclose(_e["A"] @ _e["x"], [[2], [2]])
      and np.count_nonzero(np.abs(_e["x"]) > 1e-9) <= 2)
_r23 = run_source("A = [1 2; 2 4]; x = A\\[3; 6]; [w, id] = lastwarn;")
check("mldivide singular warns, least-squares solution, lastwarn set",
      len(_r23.output) == 1 and "Warning" in _r23.output[0]
      and np.allclose(_r23.env["A"] @ _r23.env["x"], [[3], [6]])
      and _r23.env["id"] == "taraz:singularMatrix")

_e = _env23("a = norm([3; 4]); b = norm([3; 4], 1); c = norm([3; 4], inf);"
            " d = norm([3 0; 0 1]); e = norm([1 2; 3 4], 1);"
            " f = norm([1 2; 3 4], inf); g = norm([3 4], 'fro');"
            " h = norm([]);")
check("norm vector p-norms and matrix 2/1/inf/fro",
      [_e[k][0, 0] for k in "abcdefgh"]
      == [5.0, 7.0, 4.0, 3.0, 6.0, 7.0, 5.0, 0.0])
_e = _env23("A = [1 2; 2 4]; r = rank(A); r2 = rank(A, 10); B = pinv(A);"
            " C = pinv([2 1; 1 3]); c = cond([1 0; 0 100]);"
            " ci = cond(A);")
check("rank, pinv (A*pinv(A)*A = A, full rank = inv), cond",
      _e["r"][0, 0] == 1 and _e["r2"][0, 0] == 0
      and np.allclose(_e["A"] @ _e["B"] @ _e["A"], _e["A"])
      and np.allclose(_e["C"], np.linalg.inv([[2, 1], [1, 3]]))
      and abs(_e["c"][0, 0] - 100) < 1e-9 and np.isinf(_e["ci"][0, 0]))
_e = _env23("A = [1 2 3; 4 5 6; 7 8 9]; d = diag(A); d1 = diag(A, 1);"
            " dm = diag(A, -1); D = diag([1 2 3]); Dk = diag([1 2], 1);"
            " t = trace(A);")
check("diag extract/build with k, trace",
      np.allclose(_e["d"], [[1], [5], [9]])
      and np.allclose(_e["d1"], [[2], [6]])
      and np.allclose(_e["dm"], [[4], [8]])
      and np.allclose(_e["D"], np.diag([1, 2, 3]))
      and np.allclose(_e["Dk"], [[0, 1, 0], [0, 0, 2], [0, 0, 0]])
      and _e["t"][0, 0] == 15)
check("linalg arity and help",
      val("n = nargout(@eig);", "n")[0, 0] == 3
      and val("n = nargout(@chol);", "n")[0, 0] == 2
      and "chol(A" in val("s = help('chol');", "s")
      and "جبر خطی" in builtin_help())
for _bad23 in (
        "d = eig([1 2; 3 4; 5 6]);",
        "d = eig(zeros(2, 2, 2));",
        "s = svd({1, 2});",
        "s = svd([1 2], 'vector');",
        "[Q, R] = qr([1 2], 'full');",
        "[L, U] = lu([1 2], 'econ');",
        "R = chol([1 2; 2 1]);",
        "R = chol([1 2 3; 4 5 6]);",
        "R = chol([4 1; 1 4], 'middle');",
        "n = norm([1 2; 3 4], 3);",
        "n = norm([1 2], 'two');",
        "r = rank([1 2], -1);",
        "c = cond([1 2], 3);",
        "D = diag([1 2; 3 4], 1.5);",
        "t = trace([1 2]);",
        "r = real('abc');",
        "x = [1 2; 3 4]\\[1 2];",
        "x = [1 2; 3 4]\\[1; 2; 3];"):
    try:
        run_source(_bad23)
        check(f"bad linalg rejected: {_bad23}", False)
    except (EvalError, ParseError):
        check(f"bad linalg rejected: {_bad23}", True)


# --- phase 24: interpolation interp1 and polynomial fit polyfit
def _env24(src):
    return run_source(src).env


_e = _env24("vq = interp1([0 1 2], [0 1 4], [0.5 1.5 3]);"
            " w = interp1([0 1 2], [0 1 4], [0.5; 1.5]);"
            " u = interp1([2 1 0], [4 1 0], 1.5);"
            " t = interp1([10 20 30], 2.5);")
check("interp1 linear, shape kept, decreasing x, implicit x = 1:n",
      np.allclose(_e["vq"][:, :2], [[0.5, 2.5]])
      and np.isnan(_e["vq"][0, 2])
      and np.allclose(_e["w"], [[0.5], [2.5]])
      and _e["u"][0, 0] == 2.5 and _e["t"][0, 0] == 25)
_e = _env24("x = [0 1 2]; v = [0 10 20];"
            " n = interp1(x, v, [0.4 0.5 0.6], 'nearest');"
            " nx = interp1(x, v, [0 0.5 2], 'next');"
            " pv = interp1(x, v, [0 0.5 2], 'previous');")
check("interp1 nearest (tie to larger x), next, previous",
      np.allclose(_e["n"], [[0, 10, 10]])
      and np.allclose(_e["nx"], [[0, 10, 20]])
      and np.allclose(_e["pv"], [[0, 0, 20]]))
_e = _env24("x = [0 1 2 3]; v = [0 1 8 27];"
            " s = interp1(x, v, 1.5, 'spline');"
            " p = interp1(x, v, [0.5 1.5 2.5], 'pchip');"
            " c = interp1(x, v, 1.5, 'cubic');"
            " m = interp1(x, v, 1.5, 'makima');"
            " knots = interp1(x, v, x, 'makima');")
check("interp1 spline exact on cubic, pchip = cubic, makima knots",
      abs(_e["s"][0, 0] - 3.375) < 1e-12
      and np.all(np.diff(_e["p"]) > 0)
      and abs(_e["c"][0, 0] - _e["p"][0, 1]) < 1e-12
      and 3 < _e["m"][0, 0] < 4.5
      and np.allclose(_e["knots"], [[0, 1, 8, 27]]))
_e = _env24("x = [0 1 2]; v = [0 1 4];"
            " e = interp1(x, v, [-1 3], 'linear', 'extrap');"
            " f = interp1(x, v, [-1 0.5 3], 'linear', -99);"
            " g = interp1(x, v, [-1 3], 'nearest', 'extrap');"
            " h = interp1(x, v, 3, 'spline', 'extrap');")
check("interp1 extrapolation: 'extrap', fill value, nearest clamp",
      np.allclose(_e["e"], [[-1, 7]])
      and np.allclose(_e["f"], [[-99, 0.5, -99]])
      and np.allclose(_e["g"], [[0, 4]])
      and abs(_e["h"][0, 0] - 9) < 1e-12)
_e = _env24("V = interp1([0 1 2], [0 10; 1 20; 4 40], [0.5; 1.5]);"
            " W = interp1([0 1 2], [0; 1; 4], [0.5 1.5; 1 2]);")
check("interp1 matrix v column-wise, matrix xq shape kept",
      np.allclose(_e["V"], [[0.5, 15], [2.5, 30]])
      and np.allclose(_e["W"], [[0.5, 2.5], [1, 4]]))
_e = _env24("vq = interp1([0 1 2], [0 nan 4], [0 0.5 2]);"
            " w = interp1([0 1 2], [0 1 4], nan);")
check("interp1 NaN in v poisons its segment only, NaN query is NaN",
      _e["vq"][0, 0] == 0 and np.isnan(_e["vq"][0, 1])
      and _e["vq"][0, 2] == 4 and np.isnan(_e["w"][0, 0]))

_e = _env24("p = polyfit([0 1 2], [1 3 7], 2); y = polyval(p, 3);"
            " Y = polyval([2 0 1], [0 1; 2 3]);")
check("polyfit exact quadratic, polyval scalar and matrix shape",
      np.allclose(_e["p"], [[1, 1, 1]]) and abs(_e["y"][0, 0] - 13) < 1e-9
      and np.allclose(_e["Y"], [[1, 3], [9, 19]]))
_e = _env24("x = [0 1 2 3]; y = [1 2 2 4];"
            " [p, S] = polyfit(x, y, 1); [yh, delta] = polyval(p, x, S);"
            " df = S.df; nr = S.normr;")
check("polyfit least-squares line, S.df/normr, delta positive",
      np.allclose(_e["p"], [[0.9, 0.9]]) and _e["df"][0, 0] == 2
      and abs(_e["nr"][0, 0] - np.sqrt(0.7)) < 1e-12
      and np.all(_e["delta"] > 0)
      and np.allclose(_e["yh"], [[0.9, 1.8, 2.7, 3.6]]))
_e = _env24("[p, S, mu] = polyfit([10 11 12 13], [1 2 3 4], 1);"
            " y = polyval(p, 14, [], mu); [y2, d] = polyval(p, 14, S, mu);")
check("polyfit mu centring/scaling round-trips through polyval",
      np.allclose(_e["mu"], [[11.5], [np.std([10, 11, 12, 13], ddof=1)]])
      and abs(_e["y"][0, 0] - 5) < 1e-9
      and abs(_e["y2"][0, 0] - 5) < 1e-9 and _e["d"][0, 0] < 1e-9)
_e = _env24("p = polyfit([0 1 2], [0 10 2], 1, [1 0 1]);"
            " q = polyder([2 0 1]); r = polyint([4 0], 5);"
            " back = polyder(r); z = polyder(7);")
check("polyfit weights (zero weight drops the point), polyder/polyint",
      np.allclose(_e["p"], [[1, 0]])
      and np.allclose(_e["q"], [[4, 0]])
      and np.allclose(_e["r"], [[2, 0, 5]])
      and np.allclose(_e["back"], [[4, 0]])
      and np.allclose(_e["z"], [[0]]))
_r24 = run_source("p = polyfit([0 1], [1 2], 5); [w, id] = lastwarn;")
check("polyfit degree beyond data warns, still returns coefficients",
      len(_r24.output) == 1 and "Warning" in _r24.output[0]
      and _r24.env["id"] == "taraz:polyfitNotUnique"
      and _r24.env["p"].shape == (1, 6))
check("interp/poly arity and help",
      val("n = nargout(@polyfit);", "n")[0, 0] == 3
      and val("n = nargin(@interp1);", "n")[0, 0] == -1
      and "interp1(x, v, xq)" in val("s = help('interp1');", "s")
      and "درون‌یابی و برازش" in builtin_help())
for _bad24 in (
        "vq = interp1([0 0 1], [1 2 3], 0.5);",
        "vq = interp1([0 2 1], [1 2 3], 0.5);",
        "vq = interp1([0 1], [1 2 3], 0.5);",
        "vq = interp1([0 1], [1 2], 0.5, 'quadratic');",
        "vq = interp1([0 1], [1 2], 0.5, 'linear', 'nearest');",
        "vq = interp1('abc', [1 2], 0.5);",
        "p = polyfit([0 1], [1 2 3], 1);",
        "p = polyfit([0 1], [1 2], -1);",
        "p = polyfit([0 1], [1 2], 1.5);",
        "p = polyfit([0 1], [1 2], 1, [1 -1]);",
        "y = polyval([1 2], 3, 5);",
        "[y, d] = polyval([1 2], 3);",
        "q = polyder([1 2], 3);"):
    try:
        run_source(_bad24)
        check(f"bad interp/poly rejected: {_bad24}", False)
    except (EvalError, ParseError):
        check(f"bad interp/poly rejected: {_bad24}", True)


# --- phase 25: numerical calculus diff/gradient/trapz/quad/integral
def _env25(src):
    return run_source(src).env


_e = _env25("d = diff([1 4 9 16]); d2 = diff([1 4 9 16], 2);"
            " c = diff([1; 4; 9]); M = diff([1 2; 4 6; 9 12]);"
            " R = diff([1 2; 4 6], 1, 2); s = diff(5);"
            " z = diff([1 2], 0);")
check("diff vector, second difference, column, matrix, dim, scalar",
      np.allclose(_e["d"], [[3, 5, 7]])
      and np.allclose(_e["d2"], [[2, 2]])
      and np.allclose(_e["c"], [[3], [5]])
      and np.allclose(_e["M"], [[3, 4], [5, 6]])
      and np.allclose(_e["R"], [[1], [2]])
      and _e["s"].size == 0
      and np.allclose(_e["z"], [[1, 2]]))
_e = _env25("g = gradient([1 4 9 16]); gh = gradient([0 1 4], 0.5);"
            " gx = gradient([0 1 9], [0 1 3]);"
            " gc = gradient([1; 4; 9; 16]);")
check("gradient central interior, one-sided edges, h and coords",
      np.allclose(_e["g"], [[3, 4, 6, 7]])
      and np.allclose(_e["gh"], [[2, 4, 6]])
      and abs(_e["gx"][0, 0] - 1) < 1e-12
      and abs(_e["gx"][0, 2] - 4) < 1e-12
      and np.allclose(_e["gc"], [[3], [4], [6], [7]]))
_e = _env25("[FX, FY] = gradient([0 1 4; 0 2 8]);"
            " F1 = gradient([0 1 4; 0 2 8]);"
            " [GX, GY] = gradient([0 2; 0 2], 2, 1);")
check("gradient matrix FX along columns, FY along rows, hx/hy",
      np.allclose(_e["FX"], [[1, 2, 3], [2, 4, 6]])
      and np.allclose(_e["FY"], [[0, 1, 4], [0, 1, 4]])
      and np.allclose(_e["F1"], _e["FX"])
      and np.allclose(_e["GX"], [[1, 1], [1, 1]])
      and np.allclose(_e["GY"], [[0, 0], [0, 0]]))
_e = _env25("q = trapz([0 1 2], [0 1 4]); t = trapz([1 2 3]);"
            " tm = trapz([1 10; 2 20; 3 30]);"
            " tr = trapz([1 2 3; 10 20 30], 2);"
            " neg = trapz([2 1 0], [4 1 0]);"
            " nu = trapz([0 0.5 2], [0 1 3]);")
check("trapz X/Y, unit spacing, matrix columns, dim, reversed x",
      abs(_e["q"][0, 0] - 3) < 1e-12
      and abs(_e["t"][0, 0] - 4) < 1e-12
      and np.allclose(_e["tm"], [[4, 40]])
      and np.allclose(_e["tr"], [[4], [40]])
      and abs(_e["neg"][0, 0] + 3) < 1e-12
      and abs(_e["nu"][0, 0] - 3.25) < 1e-12)
_e = _env25("Q = cumtrapz([0 1 2], [0 1 4]);"
            " M = cumtrapz([1 10; 2 20; 3 30]);"
            " last = Q(end); one = cumtrapz(5);")
check("cumtrapz cumulative, zero first, matrix, Q(end) = trapz",
      np.allclose(_e["Q"], [[0, 0.5, 3]])
      and np.allclose(_e["M"], [[0, 0], [1.5, 15], [4, 40]])
      and abs(_e["last"][0, 0] - 3) < 1e-12
      and _e["one"][0, 0] == 0)
_e = _env25("a = quad(@(x) x.^2, 0, 1);"
            " b = quad(@(x) x^2, 0, 1, 1e-10);"
            " rev = quad(@(x) x, 1, 0); same = quad(@(x) x, 2, 2);")
check("quad adaptive Simpson, scalar-only integrand, tol, reversed",
      abs(_e["a"][0, 0] - 1 / 3) < 1e-9
      and abs(_e["b"][0, 0] - 1 / 3) < 1e-10
      and abs(_e["rev"][0, 0] + 0.5) < 1e-12
      and _e["same"][0, 0] == 0)
_e = _env25("function y = sq(x)\n y = x.^2;\nend\n"
            "a = integral(@sq, 0, 1); b = quad('sq', 0, 2);")
check("integral/quad take a named function handle or name",
      abs(_e["a"][0, 0] - 1 / 3) < 1e-10
      and abs(_e["b"][0, 0] - 8 / 3) < 1e-9)
_e = _env25("c = integral(@(x) 1./(1+x.^2), 0, inf);"
            " w = integral(@(x) abs(x), -1, 1, 'Waypoints', 0);"
            " t = integral(@(x) x.^2, 0, 1, 'AbsTol', 1e-13,"
            " 'RelTol', 1e-12);")
check("integral infinite limit (pi/2), Waypoints, tolerances",
      abs(_e["c"][0, 0] - np.pi / 2) < 1e-9
      and abs(_e["w"][0, 0] - 1) < 1e-10
      and abs(_e["t"][0, 0] - 1 / 3) < 1e-12)
_e = _env25("av = integral(@(x) [x; x.^2], 0, 1, 'ArrayValued', true);"
            " z = integral(@(x) x, 3, 3);")
check("integral ArrayValued component-wise, equal limits zero",
      np.allclose(_e["av"], [[0.5], [1 / 3]], atol=1e-10)
      and _e["z"][0, 0] == 0)
check("calculus arity and help",
      val("n = nargout(@gradient);", "n")[0, 0] == 2
      and val("n = nargin(@integral);", "n")[0, 0] == -1
      and "trapz(X, Y)" in val("s = help('trapz');", "s")
      and "حساب عددی" in builtin_help())
for _bad25 in (
        "d = diff([1 2], -1);",
        "d = diff([1 2], 1.5);",
        "d = diff('abc');",
        "g = gradient([1 2 3], [0 1]);",
        "g = gradient([1 2 3], 0);",
        "[a, b] = gradient([1 2 3]);",
        "q = trapz([0 1], [1 2 3]);",
        "q = trapz([0 1; 2 3], [1 2]);",
        "q = cumtrapz([0 1], [1 2], 3);",
        "q = quad(@(x) x, 0, inf);",
        "q = quad(@(x) x, 0, 1, -1);",
        "q = quad(5, 0, 1);",
        "q = integral(@(x) x, 0, 1, 'Foo', 1);",
        "q = integral(@(x) x, 0, 1, 'AbsTol');",
        "q = integral(@(x) x, 0, nan);"):
    try:
        run_source(_bad25)
        check(f"bad calculus rejected: {_bad25}", False)
    except (EvalError, ParseError):
        check(f"bad calculus rejected: {_bad25}", True)


# --- phase 26: root finding fzero/fsolve + optimset
def _env26(src):
    return run_source(src).env


_e = _env26("x = fzero(@(x) x^2 - 2, 1);"
            " y = fzero(@(x) x^3 - x - 2, [1 2]);"
            " z = fzero(@(x) x - 3, 3);")
check("fzero scalar guess (Brent), bracket, exact guess",
      abs(_e["x"][0, 0] - np.sqrt(2)) < 1e-12
      and abs(_e["y"][0, 0] - 1.5213797068045676) < 1e-12
      and _e["z"][0, 0] == 3)
_e = _env26("[x, fv, fl, o] = fzero(@(x) x^2 - 2, [0 2]);")
check("fzero fval/exitflag/output struct",
      abs(_e["fv"][0, 0]) < 1e-12 and _e["fl"][0, 0] == 1
      and _e["o"].data[0][0]["iterations"][0, 0] >= 1
      and _e["o"].data[0][0]["funcCount"][0, 0]
      > _e["o"].data[0][0]["iterations"][0, 0]
      and _e["o"].data[0][0]["algorithm"]
      == "bisection, interpolation")
_e = _env26("function y = shifted(x, c)\n y = x^2 - c;\nend\n"
            "a = fzero('shifted', 1, [], 9);"
            "b = fzero(@shifted, [0 5], optimset('TolX', 1e-10), 9);")
check("fzero named function, extra arg, optimset TolX",
      abs(_e["a"][0, 0] - 3) < 1e-12
      and abs(_e["b"][0, 0] - 3) < 1e-9)
_r = run_source("o = optimset('Display', 'iter');"
                " x = fzero(@(x) x^2 - 2, 1, o);")
check("fzero Display iter prints iterations",
      any("fzero iter" in line for line in _r.output))
_e = _env26("d = optimset('fsolve');"
            " o = optimset(d, 'tolfun', 1e-12);"
            " [x, fv, fl, out, J] = fsolve("
            "@(x) [x(1)^2 + x(2)^2 - 1; x(1) - x(2)], [1; 0], o);")
check("fsolve circle/line, tight TolFun, output and Jacobian",
      np.allclose(_e["x"], [[np.sqrt(0.5)], [np.sqrt(0.5)]],
                  atol=1e-9)
      and np.max(np.abs(_e["fv"])) < 1e-10
      and _e["fl"][0, 0] == 1
      and _e["out"].data[0][0]["algorithm"] == "Levenberg-Marquardt"
      and np.allclose(_e["J"],
                      [[np.sqrt(2), np.sqrt(2)], [1, -1]], atol=1e-6))
_e = _env26("x = fsolve(@(x) [x(1) + x(2) - 3, x(1) - x(2) - 1],"
            " [0 0]);"
            " y = fsolve(@(x) [x(1) - 1; x(2) - 2;"
            " x(1) + x(2) - 3], [0; 0]);")
check("fsolve keeps x0 shape (row), overdetermined consistent",
      _e["x"].shape == (1, 2)
      and np.allclose(_e["x"], [[2, 1]], atol=1e-5)
      and np.allclose(_e["y"], [[1], [2]], atol=1e-5))
_e = _env26("[x, fv, fl] = fsolve(@(x) x^2 + 1, 0);")
check("fsolve no root: exitflag -2, residual stays 1",
      _e["fl"][0, 0] == -2 and abs(_e["fv"][0, 0] - 1) < 1e-9)
_e = _env26("o = optimset(); d = optimset('fzero');"
            " m = optimset('MaxIter', 5);")
check("optimset empty/defaults/merge fields",
      _e["o"].data[0][0]["TolX"].size == 0
      and _e["d"].data[0][0]["TolX"][0, 0] > 0
      and _e["m"].data[0][0]["MaxIter"][0, 0] == 5)
check("root-finding arity and help",
      val("n = nargout(@fsolve);", "n")[0, 0] == 5
      and val("n = nargout(@fzero);", "n")[0, 0] == 4
      and "fzero(@(x)" in val("s = help('fzero');", "s")
      and "optimset" in builtin_help())
for _bad26 in (
        "x = fzero(@(x) x^2 + 1, [0 1]);",
        "x = fzero(@(x) x^2 + 1, 0);",
        "x = fzero(5, 1);",
        "x = fzero(@(x) [x; x], 1);",
        "x = fzero(@(x) x, [1 1]);",
        "x = fzero(@(x) x, 1, optimset('TolX', -1));",
        "x = fzero(@(x) x, 1, optimset('Display', 'loud'));",
        "x = fsolve(@(x) x, [1 2; 3 4]);",
        "x = fsolve(@(x) [x(1); x(1)], [0 0],"
        " optimset('Foo', 1));",
        "o = optimset('Foo', 1);",
        "o = optimset('ode45');",
        "o = optimset('TolX');"):
    try:
        run_source(_bad26)
        check(f"bad root-finding rejected: {_bad26}", False)
    except (EvalError, ParseError):
        check(f"bad root-finding rejected: {_bad26}", True)


# --- phase 27: ODE ode45/ode23 + odeset + deval + events
def _env27(src):
    return run_source(src).env


_e = _env27("[t, y] = ode45(@(t, y) -y, [0 1], 1,"
            " odeset('RelTol', 1e-10, 'AbsTol', 1e-12));")
check("ode45 decay tight tolerance, t column from 0 to 1",
      _e["t"][0, 0] == 0 and _e["t"][-1, 0] == 1
      and _e["t"].shape[1] == 1
      and abs(_e["y"][-1, 0] - np.exp(-1)) < 1e-9
      and np.all(np.diff(_e["t"].ravel()) > 0))
_e = _env27("[t, y] = ode45(@(t, y) [y(2); -y(1)], [0 1 2 3],"
            " [1; 0], odeset('RelTol', 1e-10, 'AbsTol', 1e-12));")
check("ode45 oscillator at requested tspan points",
      np.allclose(_e["t"].ravel(), [0, 1, 2, 3])
      and np.allclose(_e["y"][:, 0], np.cos([0, 1, 2, 3]), atol=1e-9)
      and np.allclose(_e["y"][:, 1], -np.sin([0, 1, 2, 3]),
                      atol=1e-9))
_e = _env27("[t, y] = ode45(@(t, y) -y, [1 0], 0.36787944117144233,"
            " odeset('RelTol', 1e-10, 'AbsTol', 1e-12));")
check("ode45 backward integration",
      _e["t"][0, 0] == 1 and _e["t"][-1, 0] == 0
      and abs(_e["y"][-1, 0] - 1) < 1e-9)
_e = _env27("sol = ode45(@(t, y) -y, [0 1], 1,"
            " odeset('RelTol', 1e-10, 'AbsTol', 1e-12));"
            " [v, d] = deval(sol, [0 0.5 1]);")
check("ode45 sol struct and deval value/derivative",
      _e["sol"].data[0][0]["solver"] == "ode45"
      and _e["sol"].data[0][0]["stats"].data[0][0]["nsteps"][0, 0] >= 1
      and _e["sol"].data[0][0]["stats"].data[0][0]["nfevals"][0, 0] > 0
      and np.allclose(_e["v"], np.exp(-np.array([[0, 0.5, 1]])),
                      atol=1e-8)
      and np.allclose(_e["d"], -np.exp(-np.array([[0, 0.5, 1]])),
                      atol=1e-7))
_e = _env27("function [v, ist, d] = ev(t, y)\n"
            " v = y - 0.5; ist = 1; d = -1;\nend\n"
            "[t, y, te, ye, ie] = ode45(@(t, y) -y, [0 5], 1,"
            " odeset('Events', @ev, 'RelTol', 1e-10,"
            " 'AbsTol', 1e-12));")
check("ode45 terminal event stops at ln(2)",
      abs(_e["te"][0, 0] - np.log(2)) < 1e-8
      and abs(_e["ye"][0, 0] - 0.5) < 1e-8 and _e["ie"][0, 0] == 1
      and abs(_e["t"][-1, 0] - np.log(2)) < 1e-8)
_e = _env27("function [v, ist, d] = ev2(t, y)\n"
            " v = y(1); ist = 0; d = -1;\nend\n"
            "[t, y, te, ye, ie] = ode45(@(t, y) [y(2); -y(1)],"
            " [0 10], [1; 0], odeset('Events', @ev2,"
            " 'RelTol', 1e-10, 'AbsTol', 1e-12));")
check("ode45 nonterminal events, direction filter",
      np.allclose(_e["te"].ravel(), [np.pi / 2, 5 * np.pi / 2],
                  atol=1e-8)
      and _e["t"][-1, 0] == 10 and _e["ye"].shape == (2, 2))
_e = _env27("[t, y, te, ye, ie] = ode45(@(t, y) -y, [0 1], 1);")
check("ode45 no events: te/ye/ie empty",
      _e["te"].shape == (0, 1) and _e["ye"].shape == (0, 1)
      and _e["ie"].shape == (0, 1))
_e = _env27("function dy = decay(t, y, k)\n dy = -k * y;\nend\n"
            "[t, y] = ode23('decay', [0 1], 1,"
            " odeset('RelTol', 1e-8, 'AbsTol', 1e-10), 2);")
check("ode23 named function with extra argument",
      abs(_e["y"][-1, 0] - np.exp(-2)) < 1e-7)
_e = _env27("function s = out(t, y, flag)\n s = 0;\n"
            " if strcmp(flag, '')\n  s = t >= 0.5;\n end\nend\n"
            "[t, y] = ode45(@(t, y) -y, [0 1], 1,"
            " odeset('OutputFcn', @out, 'MaxStep', 0.1));")
check("ode45 OutputFcn status stops integration",
      abs(_e["t"][-1, 0] - 0.5) < 1e-9)
_e = _env27("[t, y] = ode45(@(t, y) -y, [0 1], 1,"
            " odeset('MaxStep', 0.1, 'Refine', 1));")
check("ode45 MaxStep caps steps, Refine 1 no dense points",
      np.max(np.diff(_e["t"].ravel())) <= 0.1 + 1e-12
      and len(_e["t"]) == 11)
_r = run_source("o = odeset('RelTol', 1e-6);"
                " o2 = odeset(o, 'abstol', 1e-9, 'Stats', 'on');"
                " [t, y] = ode45(@(t, y) -y, [0 1], 1, o2);")
check("odeset merge, case-insensitive, Stats prints",
      _r.env["o2"].data[0][0]["RelTol"][0, 0] == 1e-6
      and _r.env["o2"].data[0][0]["AbsTol"][0, 0] == 1e-9
      and any("گام موفق" in line for line in _r.output))
_e = _env27("[t, y] = ode45(@(t, y) [y(2); -y(1)], [0 1], [1; 0],"
            " odeset('AbsTol', [1e-10 1e-10], 'NormControl', 'on',"
            " 'InitialStep', 0.01, 'RelTol', 1e-8));")
check("ode45 AbsTol vector, NormControl, InitialStep",
      np.allclose(_e["y"][-1], [np.cos(1), -np.sin(1)], atol=1e-6))
_e = _env27("[t, y] = ode45(@(t, y) y * (1 - y), [0 5], 0.5);")
check("ode45 logistic at default tolerance",
      abs(_e["y"][-1, 0] - 1 / (1 + np.exp(-5))) < 1e-3)
check("ode arity and help",
      val("n = nargout(@ode45);", "n")[0, 0] == 5
      and val("n = nargout(@deval);", "n")[0, 0] == 2
      and "ode45(@(t, y)" in val("s = help('ode45');", "s")
      and "odeset" in builtin_help())
for _bad27 in (
        "[t, y] = ode45(@(t, y) -y, [0 0], 1);",
        "[t, y] = ode45(@(t, y) -y, [0 2 1], 1);",
        "[t, y] = ode45(@(t, y) [y; y], [0 1], 1);",
        "[t, y] = ode45(5, [0 1], 1);",
        "[t, y] = ode45(@(t, y) -y, [0 1], [1 2; 3 4]);",
        "[t, y] = ode45(@(t, y) -y, [0 1], 1,"
        " odeset('RelTol', -1));",
        "[t, y] = ode45(@(t, y) -y, [0 1], 1,"
        " odeset('AbsTol', [1e-6 1e-6]));",
        "[t, y] = ode45(@(t, y) -y, [0 1], 1,"
        " odeset('Stats', 'loud'));",
        "o = odeset('Foo', 1);",
        "o = odeset('RelTol');",
        "v = deval(5, 0.5);",
        "[t, y] = ode23(@(t, y) -y, [0 1]);"):
    try:
        run_source(_bad27)
        check(f"bad ode rejected: {_bad27}", False)
    except (EvalError, ParseError):
        check(f"bad ode rejected: {_bad27}", True)


# --- phase 28: optimisation fminsearch/fminbnd/fmincon
def _env28(src):
    return run_source(src).env


_e = _env28("[x, fv, fl, o] = fminsearch("
            "@(x) (x(1)-1)^2 + (x(2)+2)^2, [0; 0],"
            " optimset('TolX', 1e-10, 'TolFun', 1e-10));")
check("fminsearch quadratic tight tolerance, output struct",
      np.allclose(_e["x"], [[1], [-2]], atol=1e-7)
      and _e["fv"][0, 0] < 1e-14 and _e["fl"][0, 0] == 1
      and _e["o"].data[0][0]["algorithm"]
      == "Nelder-Mead simplex direct search"
      and _e["o"].data[0][0]["funcCount"][0, 0]
      > _e["o"].data[0][0]["iterations"][0, 0])
_e = _env28("x = fminsearch(@(x) 100*(x(2)-x(1)^2)^2 + (1-x(1))^2,"
            " [-1.2; 1]);")
check("fminsearch Rosenbrock at default tolerance",
      np.allclose(_e["x"], [[1], [1]], atol=1e-3))
_e = _env28("function y = obj28(x, c)\n"
            " y = (x(1)-c)^2 + x(2)^2;\nend\n"
            "x = fminsearch('obj28', [0 0], [], 3);"
            " y = fmincon(@obj28, [0; 0], [], [], [], [], [], [],"
            " [], [], 3);")
check("fminsearch/fmincon named function, extra arg, x0 shape kept",
      _e["x"].shape == (1, 2)
      and np.allclose(_e["x"], [[3, 0]], atol=1e-3)
      and np.allclose(_e["y"], [[3], [0]], atol=1e-6))
_e = _env28("x = fminsearch(@(x) (x(1,1)-1)^2 + (x(1,2)-2)^2"
            " + (x(2,1)-3)^2 + (x(2,2)-4)^2, [0 0; 0 0],"
            " optimset('TolX', 1e-8, 'TolFun', 1e-10));")
check("fminsearch matrix x0 keeps shape and entries",
      _e["x"].shape == (2, 2)
      and np.allclose(_e["x"], [[1, 2], [3, 4]], atol=1e-6))
_e = _env28("[x, fv, fl] = fminsearch(@(x) x^2, 1,"
            " optimset('MaxIter', 1));")
check("fminsearch MaxIter exhausted: exitflag 0",
      _e["fl"][0, 0] == 0 and _e["x"][0, 0] < 1)
_r = run_source("x = fminsearch(@(x) (x-1)^2, 0,"
                " optimset('Display', 'iter'));")
check("fminsearch Display iter prints iterations",
      any("fminsearch iter" in line for line in _r.output))
_e = _env28("[x, fv, fl, o] = fminbnd(@(x) (x-2)^2, 0, 5,"
            " optimset('TolX', 1e-12));"
            " y = fminbnd(@(x) (x+1)^2, 0, 5);")
check("fminbnd interior and boundary minima",
      abs(_e["x"][0, 0] - 2) < 1e-10 and _e["fl"][0, 0] == 1
      and _e["o"].data[0][0]["algorithm"] == "golden section search"
      and abs(_e["y"][0, 0]) < 1e-3)
_e = _env28("[x, fv, fl, o, lam, g, H] = fmincon("
            "@(x) (x(1)-2)^2 + (x(2)-2)^2, [0; 0], [1 1], 1,"
            " [], [], [0; 0], []);")
check("fmincon linear inequality: x, lambda, grad, hessian",
      np.allclose(_e["x"], [[0.5], [0.5]], atol=1e-8)
      and abs(_e["fv"][0, 0] - 4.5) < 1e-10 and _e["fl"][0, 0] == 1
      and abs(_e["lam"].data[0][0]["ineqlin"][0, 0] - 3) < 1e-6
      and np.allclose(_e["g"], [[-3], [-3]], atol=1e-6)
      and np.allclose(_e["H"], [[2, 0], [0, 2]], atol=1e-6)
      and _e["o"].data[0][0]["constrviolation"][0, 0] < 1e-9
      and _e["o"].data[0][0]["firstorderopt"][0, 0] < 1e-6)
_e = _env28("[x, fv, fl, o, lam] = fmincon("
            "@(x) (x(1)-2)^2 + (x(2)+1)^2, [0; 0], [], [], [], [],"
            " [0; 0], []);")
check("fmincon bounds only: active lower bound multiplier",
      np.allclose(_e["x"], [[2], [0]], atol=1e-8)
      and _e["fl"][0, 0] == 1
      and np.allclose(_e["lam"].data[0][0]["lower"], [[0], [2]],
                      atol=1e-6))
_e = _env28("[x, fv, fl, o, lam] = fmincon(@(x) x(1)^2 + x(2)^2,"
            " [0; 0], [], [], [1 1], 1, [], []);")
check("fmincon equality constraint and signed multiplier",
      np.allclose(_e["x"], [[0.5], [0.5]], atol=1e-8)
      and abs(_e["lam"].data[0][0]["eqlin"][0, 0] + 1) < 1e-6)
_e = _env28("function [c, ceq] = circ28(x)\n"
            " c = x(1)^2 + x(2)^2 - 1; ceq = [];\nend\n"
            "[x, fv, fl] = fmincon(@(x) (x(1)-2)^2 + (x(2)-2)^2,"
            " [0; 0], [], [], [], [], [], [], @circ28);")
check("fmincon nonlinear constraint (unit circle)",
      np.allclose(_e["x"], [[np.sqrt(0.5)], [np.sqrt(0.5)]],
                  atol=1e-6) and _e["fl"][0, 0] == 1)
_e = _env28("function [c, ceq] = line28(x)\n"
            " c = []; ceq = x(1) + x(2) - 1;\nend\n"
            "x = fmincon(@(x) x(1)^2 + x(2)^2, [0; 0], [], [],"
            " [], [], [], [], @line28);")
check("fmincon nonlinear equality constraint",
      np.allclose(_e["x"], [[0.5], [0.5]], atol=1e-6))
_e = _env28("[x, fv, fl] = fmincon(@(x) x^2, 0, [1], -1, [], [],"
            " 0, []);")
check("fmincon infeasible constraints: exitflag -2",
      _e["fl"][0, 0] == -2)
_e = _env28("d = optimset('fminsearch'); e = optimset('fmincon');"
            " x = fminsearch(@(x) (x-1)^2, 0, d);"
            " y = fmincon(@(x) (x-1)^2, 0, [], [], [], [], 0, [],"
            " [], e);")
check("optimset fminsearch/fmincon defaults are usable",
      _e["d"].data[0][0]["TolX"][0, 0] == 1e-4
      and _e["e"].data[0][0]["MaxIter"][0, 0] == 1000
      and abs(_e["x"][0, 0] - 1) < 1e-3
      and abs(_e["y"][0, 0] - 1) < 1e-6)
_r = run_source("[x, fv, fl] = fmincon(@(x) (x(1)-2)^2 + x(2)^2,"
                " [0; 0], [], [], [], [], [0; 0], [], [],"
                " optimset('Display', 'iter'));")
check("fmincon Display iter prints iterations",
      any("fmincon iter" in line for line in _r.output))
check("optimisation arity and help",
      val("n = nargout(@fmincon);", "n")[0, 0] == 7
      and val("n = nargout(@fminsearch);", "n")[0, 0] == 4
      and val("n = nargout(@fminbnd);", "n")[0, 0] == 4
      and "fmincon(@(x)" in val("s = help('fmincon');", "s")
      and "fminsearch" in builtin_help())
for _bad28 in (
        "x = fminsearch(5, [0; 0]);",
        "x = fminsearch(@(x) [x; x], [0; 0]);",
        "x = fminsearch(@(x) x^2, inf);",
        "x = fminbnd(@(x) x^2, 5, 0);",
        "x = fminbnd(@(x) x^2, 0);",
        "x = fmincon(@(x) x(1)^2, [0; 0], [1 1 1], 1);",
        "x = fmincon(@(x) x(1)^2, [0; 0], [1 1], [1; 1]);",
        "x = fmincon(@(x) x(1)^2, [0; 0], [1 1], []);",
        "x = fmincon(@(x) x(1)^2, [0; 0], [], [], [], [],"
        " [1; 0], [0; 1]);",
        "x = fmincon(@(x) x(1)^2, [0; 0], [], [], [], [],"
        " [0; 0; 0], []);",
        "x = fmincon(@(x) x(1)^2, [0; 0], [], [], [], [], [], [],"
        " 5);",
        "o = optimset('fminfoo');"):
    try:
        run_source(_bad28)
        check(f"bad optimisation rejected: {_bad28}", False)
    except (EvalError, ParseError):
        check(f"bad optimisation rejected: {_bad28}", True)


# --- phase 29: FFT and basic signal processing
def _env29(src):
    return run_source(src).env


_e = _env29("Y = fft([1 0 0 0]); r = isreal(Y);")
check("fft impulse is flat and complex-typed",
      np.allclose(_e["Y"], [[1, 1, 1, 1]]) and not _e["r"][0, 0])
_e = _env29("Y = fft([0 1 0 0]);")
check("fft delayed impulse: [1 -i -1 i]",
      np.allclose(_e["Y"].real, [[1, 0, -1, 0]])
      and np.allclose(_e["Y"].imag, [[0, -1, 0, 1]]))
check("fft constant is DC only",
      np.allclose(val("Y = fft([1 1 1 1]);", "Y"), [[4, 0, 0, 0]]))
_e = _env29("t = 0:7; x = cos(2*pi*2*t/8); Y = abs(fft(x));")
check("fft cosine tone: peaks of 4 at bins 3 and 7",
      np.allclose(_e["Y"], [[0, 0, 4, 0, 0, 0, 4, 0]], atol=1e-12))
_e = _env29("x = [1 2 3 4]; e1 = sum(x.^2);"
            " e2 = sum(abs(fft(x)).^2)/4;")
check("Parseval: time energy equals frequency energy",
      abs(_e["e1"][0, 0] - 30) < 1e-12
      and abs(_e["e2"][0, 0] - 30) < 1e-12)
check("ifft inverts fft, vector and matrix",
      np.allclose(val("x = ifft(fft([1 2 3 4]));", "x"),
                  [[1, 2, 3, 4]])
      and np.allclose(val("x = ifft(fft([1 2; 3 4]));", "x"),
                      [[1, 2], [3, 4]]))
_e = _env29("x = ifft(fft([1 2 3]), [], [], 'symmetric');"
            " r = isreal(x);")
check("ifft symmetric returns a real result",
      np.allclose(_e["x"], [[1, 2, 3]]) and _e["r"][0, 0])
check("fft of a matrix transforms columns; dim=2 rows",
      np.allclose(val("Y = fft([1 2; 3 4]);", "Y"), [[4, 6], [-2, -2]])
      and np.allclose(val("Y = fft([1 2; 3 4], [], 2);", "Y"),
                      [[3, -1], [7, -1]]))
_e = _env29("Y = fft([1 1], 4); Z = fft([1 2 3 4], 2);")
check("fft length n zero-pads and truncates",
      np.allclose(_e["Y"].real, [[2, 1, 0, 1]])
      and np.allclose(_e["Y"].imag, [[0, -1, 0, 1]])
      and np.allclose(_e["Z"], [[3, -1]]))
_e = _env29("A = zeros(2, 2, 2); A(:,:,1) = [1 0; 0 0];"
            " A(:,:,2) = [0 1; 0 0]; Y = fft(A);"
            " a = Y(2, 1, 1); b = Y(1, 2, 2); c = Y(2, 2, 2);")
check("fft ND array transforms along dim 1 per page",
      abs(_e["a"][0, 0] - 1) < 1e-12 and abs(_e["b"][0, 0] - 1) < 1e-12
      and abs(_e["c"][0, 0] - 1) < 1e-12)
_e = _env29("Y = fft([0 1 0 0]); a = Y(2); r = real(a); i = imag(a);")
check("indexing one complex element keeps its imaginary part",
      abs(_e["r"][0, 0]) < 1e-12 and abs(_e["i"][0, 0] + 1) < 1e-12)
check("fft2 hand-computed and ifft2 round trip",
      np.allclose(val("Y = fft2([1 2; 3 4]);", "Y"),
                  [[10, -2], [-4, 0]])
      and np.allclose(val("X = ifft2(fft2([1 2; 3 4]));", "X"),
                      [[1, 2], [3, 4]]))
_e = _env29("Y = fft2([1 2; 3 4], 4, 4); s = size(Y); d = Y(1, 1);")
check("fft2 with m, n pads and keeps the DC sum",
      np.allclose(_e["s"], [[4, 4]]) and abs(_e["d"][0, 0] - 10) < 1e-12)
_e = _env29("A = reshape(1:8, 2, 2, 2); X = ifftn(fftn(A));"
            " Y = fftn(A, [4 2 2]); s = size(Y);")
check("fftn/ifftn round trip and siz padding",
      np.allclose(_e["X"].real, _e["A"]) and np.allclose(_e["s"],
                                                         [[4, 2, 2]]))
check("fftshift/ifftshift even and odd lengths",
      np.allclose(val("y = fftshift([1 2 3 4]);", "y"), [[3, 4, 1, 2]])
      and np.allclose(val("y = fftshift([1 2 3 4 5]);", "y"),
                      [[4, 5, 1, 2, 3]])
      and np.allclose(val("y = ifftshift(fftshift([1 2 3 4 5]));",
                          "y"), [[1, 2, 3, 4, 5]]))
check("fftshift along dim and centred tone spectrum",
      np.allclose(val("y = fftshift([1 2; 3 4], 2);", "y"),
                      [[2, 1], [4, 3]])
      and np.allclose(
          val("t = 0:7; Y = fftshift(abs(fft(cos(2*pi*t/8))));", "Y"),
          [[0, 0, 0, 4, 0, 4, 0, 0]], atol=1e-12))
check("conv full, same and valid",
      np.allclose(val("w = conv([1 2 3], [1 1]);", "w"), [[1, 3, 5, 3]])
      and np.allclose(val("w = conv([1 2 3 4], [1 1], 'same');", "w"),
                      [[3, 5, 7, 4]])
      and np.allclose(val("w = conv([1 2 3 4], [1 1 1], 'valid');",
                          "w"), [[6, 9]]))
_e = _env29("w = conv([1; 2], [1; 1]); v = conv([1 2], [1; 1]);"
            " s = conv(2, [1 2]);")
check("conv orientation: column only when both are columns",
      _e["w"].shape == (3, 1) and np.allclose(_e["w"], [[1], [3], [2]])
      and _e["v"].shape == (1, 3) and np.allclose(_e["s"], [[2, 4]]))
check("conv moving average with 'same'",
      np.allclose(val("w = conv([1 2 3 4], ones(1, 3)/3, 'same');",
                      "w"), [[1, 2, 3, 7 / 3]]))
check("filter FIR moving average",
      np.allclose(val("y = filter([1 1]/2, 1, [1 2 3 4]);", "y"),
                      [[0.5, 1.5, 2.5, 3.5]]))
_e = _env29("[y, zf] = filter(1, [1, -0.5], [1 0 0 0]);")
check("filter IIR impulse decay and final condition",
      np.allclose(_e["y"], [[1, 0.5, 0.25, 0.125]])
      and np.allclose(_e["zf"], [[0.0625]]))
_e = _env29("[y1, zf] = filter(1, [1, -0.5], [1 0]);"
            " [y2, zf2] = filter(1, [1, -0.5], [0 0], zf);"
            " y = filter(1, [1, -0.5], [0 0], 0.5);")
check("filter chunked with zi/zf equals one pass",
      np.allclose(_e["y1"], [[1, 0.5]])
      and np.allclose(_e["y2"], [[0.25, 0.125]])
      and np.allclose(_e["y"], [[0.5, 0.25]]))
check("filter matrix columns, dim=2 rows, a(1) normalised",
      np.allclose(val("y = filter([1 1], [1, -0.5], [1 2; 3 4]);", "y"),
                      [[1, 2], [4.5, 7]])
      and np.allclose(
          val("y = filter([1 1]/2, 1, [1 2; 3 4], [], 2);", "y"),
          [[0.5, 1.5], [1.5, 3.5]])
      and np.allclose(val("y = filter(2, [2, -1], [1 0 0]);", "y"),
                      [[1, 0.5, 0.25]]))
_e = _env29("p = nextpow2([0, 1, 3, 4, 5, -8, 1000]);"
            " n = 2^nextpow2(1000);")
check("nextpow2 exact powers, sign and padding length",
      np.allclose(_e["p"], [[0, 0, 2, 2, 3, 3, 10]])
      and _e["n"][0, 0] == 1024)
_e = _env29("a = sin(pi/2); b = cos(pi); c = exp(0); d = exp(1);"
            " v = sin([0 pi/2]); z = fft([0 1 0 0]); w = exp(z(2));")
check("sin/cos/exp scalar, vector and complex",
      abs(_e["a"][0, 0] - 1) < 1e-15 and abs(_e["b"][0, 0] + 1) < 1e-15
      and _e["c"][0, 0] == 1 and abs(_e["d"][0, 0] - np.e) < 1e-15
      and np.allclose(_e["v"], [[0, 1]])
      and abs(_e["w"][0, 0].real - np.cos(1)) < 1e-12
      and abs(_e["w"][0, 0].imag + np.sin(1)) < 1e-12)
check("signal arity and help",
      val("n = nargout(@filter);", "n")[0, 0] == 2
      and val("n = nargin(@fft);", "n")[0, 0] == -1
      and "fft(X, n, dim)" in val("s = help('fft');", "s")
      and "fftshift" in builtin_help()
      and "سیگنال و FFT" in builtin_help())
for _bad29 in (
        "Y = fft('abc');",
        "Y = fft([1 2], 0);",
        "Y = fft([1 2], 2.5);",
        "Y = fft([1 2], [], 0);",
        "Y = fft([1 2], [], [], 'symmetric');",
        "x = ifft([1 2], [], [], 'foo');",
        "w = conv([1 2; 3 4], [1 1]);",
        "w = conv([1 2], [1 1], 'middle');",
        "y = filter(1, [0 1], [1 2]);",
        "y = filter([1 1], 1, [1 2 3], [1; 2]);",
        "y = filter([], 1, [1 2]);",
        "p = nextpow2(1, 2);",
        "y = sin(1, 2);"):
    try:
        run_source(_bad29)
        check(f"bad signal call rejected: {_bad29}", False)
    except (EvalError, ParseError):
        check(f"bad signal call rejected: {_bad29}", True)


# --- phase 30: complex numbers complete
def _env30(src):
    return run_source(src).env


_e = _env30("z = 3 + 4i; w = 3 - 4j; u = 2.5i; v = 1e2i; a = abs(z);")
check("imaginary literals i/j and abs",
      _e["z"][0, 0] == 3 + 4j and _e["w"][0, 0] == 3 - 4j
      and _e["u"][0, 0] == 2.5j and _e["v"][0, 0] == 100j
      and _e["a"][0, 0] == 5)
_e = _env30("z = i; w = j; p = i * i; i = 5; x = i + 1;")
check("i/j constants, shadowable like pi",
      _e["z"][0, 0] == 1j and _e["w"][0, 0] == 1j
      and _e["p"][0, 0] == -1 and _e["x"][0, 0] == 6)
_e = _env30("z = [1+2i, 3-4i]; w = z'; v = z.'; s = sum(z);")
check("complex matrix, conjugate vs plain transpose",
      np.allclose(_e["w"], [[1 - 2j], [3 + 4j]])
      and np.allclose(_e["v"], [[1 + 2j], [3 - 4j]])
      and _e["s"][0, 0] == 4 - 2j)
_e = _env30("z = complex(3, 4); w = complex([1 2], [3 4]);"
            " r = complex(3, 0); b = isreal(r); c = complex(z);")
check("complex(a,b) stays complex even with zero imag",
      _e["z"][0, 0] == 3 + 4j
      and np.allclose(_e["w"], [[1 + 3j, 2 + 4j]])
      and not _e["b"][0, 0] and _e["c"][0, 0] == 3 + 4j)
_e = _env30("a = angle(1 + 1i); b = angle(-1); c = angle(0);"
            " d = angle([1, -1i]);")
check("angle phase in (-pi, pi]",
      abs(_e["a"][0, 0] - np.pi / 4) < 1e-15
      and abs(_e["b"][0, 0] - np.pi) < 1e-15
      and _e["c"][0, 0] == 0
      and np.allclose(_e["d"], [[0, -np.pi / 2]]))
_e = _env30("z = sqrt(-1); w = sqrt([-4, 9]); u = (-1)^0.5;"
            " v = (-8)^(1/3);")
check("sqrt and power of negatives promote to complex",
      _e["z"][0, 0] == 1j and np.allclose(_e["w"], [[2j, 3]])
      and abs(_e["u"][0, 0] - 1j) < 1e-12
      and abs(_e["v"][0, 0] - (1 + 1.7320508075688772j)) < 1e-12)
_e = _env30("a = log(-1); b = log(exp(2)); c = log10(1000);"
            " d = log2(1024); e = log(0);")
check("log family, log(-1) = i*pi, log(0) = -Inf",
      abs(_e["a"][0, 0] - 1j * np.pi) < 1e-12
      and abs(_e["b"][0, 0] - 2) < 1e-12 and _e["c"][0, 0] == 3
      and _e["d"][0, 0] == 10 and _e["e"][0, 0] == -np.inf
      and not np.iscomplexobj(_e["b"]))
_e = _env30("a = tan(pi/4); b = asin(1); c = acos(0); d = atan(1);"
            " e = atan2(1, -1); f = asin(2);")
check("trig inverses, atan2 quadrant, asin(2) complex",
      abs(_e["a"][0, 0] - 1) < 1e-12
      and abs(_e["b"][0, 0] - np.pi / 2) < 1e-12
      and abs(_e["c"][0, 0] - np.pi / 2) < 1e-12
      and abs(_e["d"][0, 0] - np.pi / 4) < 1e-12
      and abs(_e["e"][0, 0] - 3 * np.pi / 4) < 1e-12
      and abs(_e["f"][0, 0] - (np.pi / 2 + 1.3169578969248166j))
      < 1e-12)
_e = _env30("a = sinh(0); b = cosh(0); c = tanh(0);"
            " d = sinh(1i * pi/2);")
check("hyperbolic family",
      _e["a"][0, 0] == 0 and _e["b"][0, 0] == 1
      and _e["c"][0, 0] == 0 and abs(_e["d"][0, 0] - 1j) < 1e-12)
_e = _env30("q = unwrap([0, 3, -3]); r = unwrap([0; 3; -3]);"
            " s = unwrap([0, 1, 2], [], 2);")
check("unwrap removes 2pi jumps along first nonsingleton dim",
      np.allclose(_e["q"], [[0, 3, -3 + 2 * np.pi]])
      and np.allclose(_e["r"], [[0], [3], [-3 + 2 * np.pi]])
      and np.allclose(_e["s"], [[0, 1, 2]]))
_e = _env30("zp = cplxpair([1+2i, 3, 1-2i, -1]);"
            " zc = cplxpair([2+1i; 2-1i]);")
check("cplxpair conjugate pairs first, reals last sorted",
      np.allclose(_e["zp"], [[1 - 2j, 1 + 2j, -1, 3]])
      and np.allclose(_e["zc"], [[2 - 1j], [2 + 1j]]))
_e = _env30("a = hypot(3, 4); b = hypot([3 6], 4);"
            " s = sign([-7, 0, 7]); z = sign(3 + 4i);")
check("hypot and sign (complex sign is z/abs(z))",
      _e["a"][0, 0] == 5 and np.allclose(_e["b"], [[5, np.sqrt(52)]])
      and np.allclose(_e["s"], [[-1, 0, 1]])
      and abs(_e["z"][0, 0] - (0.6 + 0.8j)) < 1e-12)
_e = _env30("function y = f(x)\n y = x + 1i;\nend\n"
            "a = f(2); z = exp(1i * pi);")
check("imaginary literal inside user function, Euler identity",
      _e["a"][0, 0] == 2 + 1j and abs(_e["z"][0, 0] + 1) < 1e-12)
check("complex arity and help",
      val("n = nargin(@complex);", "n")[0, 0] == 2
      and "complex(a, b)" in val("s = help('complex');", "s")
      and "unwrap" in builtin_help())
for _bad30 in (
        "z = complex(1+2i, 3);",
        "z = complex(1, 2, 3);",
        "p = angle(1, 2);",
        "q = unwrap(1+2i);",
        "q = unwrap([0 1], -1);",
        "zp = cplxpair([1+2i, 3]);",
        "p = atan2(1+1i, 2);",
        "r = hypot(1);",
        "y = log(1, 2);"):
    try:
        run_source(_bad30)
        check(f"bad complex call rejected: {_bad30}", False)
    except (EvalError, ParseError):
        check(f"bad complex call rejected: {_bad30}", True)


# --- phase 31: probability distributions + rng
def _env31(src):
    return run_source(src).env


_e = _env31("rng(42); a = rand(1, 3); rng(42); b = rand(1, 3);"
            " rng('default'); c = rand; rng(0); d = rand;")
check("rng seed reproducible, default is seed 0",
      np.allclose(_e["a"], _e["b"]) and _e["c"][0, 0] == _e["d"][0, 0]
      and np.all((_e["a"] > 0) & (_e["a"] < 1)))
_e = _env31("rng(7); s = rng; a = rand; rng(s); b = rand; t = s.Type;")
check("rng struct round-trips the seed",
      _e["a"][0, 0] == _e["b"][0, 0] and _e["t"] == "taraz-pcg64")
_e = _env31("rng(1); X = rand(2, 3); Y = randn(2); Z = rand([1 4]);"
            " W = randn;")
check("rand/randn shapes: (m,n), n-by-n, size vector, scalar",
      _e["X"].shape == (2, 3) and _e["Y"].shape == (2, 2)
      and _e["Z"].shape == (1, 4) and _e["W"].shape == (1, 1))
_e = _env31("rng(3); d = randi(6, 1, 200); e = randi([5 7], 1, 50);"
            " p = randperm(10); q = randperm(10, 3);")
check("randi inclusive bounds, randperm is a permutation",
      _e["d"].min() >= 1 and _e["d"].max() <= 6
      and _e["e"].min() >= 5 and _e["e"].max() <= 7
      and sorted(_e["p"].ravel().tolist()) == list(range(1, 11))
      and len(set(_e["q"].ravel().tolist())) == 3)
_e = _env31("a = normpdf(0); b = normpdf(10, 10, 2);"
            " p = normcdf(1.96); q = norminv(0.975);"
            " r = normcdf(norminv(0.9, 5, 3), 5, 3);"
            " v = normpdf([0 1]);")
check("normpdf/cdf/inv known values and round-trip",
      abs(_e["a"][0, 0] - 0.3989422804014327) < 1e-12
      and abs(_e["b"][0, 0] - 0.19947114020071635) < 1e-12
      and abs(_e["p"][0, 0] - 0.9750021048517795) < 1e-12
      and abs(_e["q"][0, 0] - 1.959963984540054) < 1e-12
      and abs(_e["r"][0, 0] - 0.9) < 1e-12
      and np.allclose(_e["v"], [[0.3989422804014327,
                                 0.24197072451914337]]))
_e = _env31("a = poisspdf(2, 3); b = poisspdf(2.5, 3);"
            " c = poisspdf(-1, 3); p = poisscdf(2, 3);"
            " k = poissinv(0.95, 3); z = poissinv(0, 3);")
check("poisspdf/cdf/inv known values, non-integer k is zero",
      abs(_e["a"][0, 0] - 0.22404180765538767) < 1e-12
      and _e["b"][0, 0] == 0 and _e["c"][0, 0] == 0
      and abs(_e["p"][0, 0] - 0.42319008112684364) < 1e-12
      and _e["k"][0, 0] == 6 and _e["z"][0, 0] == 0)
_e = _env31("a = exppdf(1, 2); b = exppdf(-1, 2); p = expcdf(2, 2);"
            " x = expinv(0.5, 2); q = expcdf(expinv(0.8, 3), 3);")
check("exppdf/cdf/inv known values and round-trip",
      abs(_e["a"][0, 0] - 0.3032653298563167) < 1e-12
      and _e["b"][0, 0] == 0
      and abs(_e["p"][0, 0] - 0.6321205588285577) < 1e-12
      and abs(_e["x"][0, 0] - 1.3862943611198906) < 1e-12
      and abs(_e["q"][0, 0] - 0.8) < 1e-12)
_e = _env31("a = unifpdf(0.5); b = unifpdf(2); p = unifcdf(15, 10, 20);"
            " x = unifinv(0.25, 10, 20); c = unifcdf(-5, 10, 20);")
check("unifpdf/cdf/inv known values",
      _e["a"][0, 0] == 1 and _e["b"][0, 0] == 0
      and _e["p"][0, 0] == 0.5 and _e["x"][0, 0] == 12.5
      and _e["c"][0, 0] == 0)
_e = _env31("rng(11); X = normrnd(10, 2, 200, 50); m = mean(X);"
            " Y = poissrnd(3, 1, 1000); n = mean(Y);"
            " Z = exprnd(2, 1, 1000); w = mean(Z);"
            " U = unifrnd(10, 20, 1, 1000); u = mean(U);")
check("rnd sample means near distribution means (seeded)",
      abs(_e["m"][0, 0] - 10) < 0.1 and abs(_e["n"][0, 0] - 3) < 0.25
      and abs(_e["w"][0, 0] - 2) < 0.25 and abs(_e["u"][0, 0] - 15) < 0.6
      and np.all(_e["U"] >= 10) and np.all(_e["U"] <= 20))
_e = _env31("rng(5); X = normrnd([0 10], 1); Y = poissrnd([1 2; 3 4]);")
check("rnd array parameters size the output",
      _e["X"].shape == (1, 2) and _e["Y"].shape == (2, 2))
check("distribution arity and help",
      val("n = nargin(@normpdf);", "n")[0, 0] == -1
      and "norminv(0.975)" in val("s = help('norminv');", "s")
      and "آمار و احتمال" in builtin_help())
for _bad31 in (
        "rng(-1);",
        "rng('foo');",
        "x = rand(-1);",
        "x = randi(0);",
        "p = randperm(3, 5);",
        "y = normpdf(0, 0, -1);",
        "x = norminv(1.5);",
        "y = poisspdf(1, 0);",
        "y = exppdf(1, -2);",
        "y = unifpdf(0.5, 2, 1);",
        "X = normrnd(0, -1, 2, 2);",
        "X = normrnd([0 1], 1, 2, 2);"):
    try:
        run_source(_bad31)
        check(f"bad distribution call rejected: {_bad31}", False)
    except (EvalError, ParseError):
        check(f"bad distribution call rejected: {_bad31}", True)


# --- phase 32: t/chi2 distributions and hypothesis tests
def _env32(src):
    return run_source(src).env


_e = _env32("a = tcdf(2, 10); b = tpdf(0, 5); c = tinv(0.975, 10);"
            " d = tcdf(tinv(0.9, 7), 7); e = tcdf(0, 3);")
check("tpdf/tcdf/tinv known values and round-trip",
      abs(_e["a"][0, 0] - 0.9633059826146297) < 1e-12
      and abs(_e["b"][0, 0] - 0.37960668982249446) < 1e-12
      and abs(_e["c"][0, 0] - 2.2281388519649385) < 1e-9
      and abs(_e["d"][0, 0] - 0.9) < 1e-9 and _e["e"][0, 0] == 0.5)
_e = _env32("a = chi2pdf(3, 4); b = chi2cdf(7.8147, 3);"
            " c = chi2inv(0.95, 3); d = chi2pdf(-1, 4);"
            " e = chi2cdf(chi2inv(0.9, 5), 5);")
check("chi2pdf/cdf/inv known values and round-trip",
      abs(_e["a"][0, 0] - 0.1673476201113224) < 1e-12
      and abs(_e["b"][0, 0] - 0.94999937471524) < 1e-9
      and abs(_e["c"][0, 0] - 7.814727903251179) < 1e-9
      and _e["d"][0, 0] == 0 and abs(_e["e"][0, 0] - 0.9) < 1e-9)
_e = _env32("[h, p, ci, st] = ttest([2.1 2.5 1.9 2.8 2.2 2.4 2.0 2.6], 2);")
check("ttest one-sample against scipy values",
      bool(_e["h"][0, 0])
      and abs(_e["p"][0, 0] - 0.02585403391816865) < 1e-9
      and np.allclose(_e["ci"], [[2.050260002722732],
                                 [2.574739997277268]], atol=1e-9)
      and abs(_e["st"].data[0][0]["tstat"][0, 0]
              - 2.817819882980806) < 1e-9
      and _e["st"].data[0][0]["df"][0, 0] == 7)
_e = _env32("[h1, p1] = ttest([1 2 3 4 5], 3);"
            " [h2, p2] = ttest([5 6 7 8], 3, 'Tail', 'right');"
            " [h3, p3] = ttest([5 6 7 8], 3, 'Alpha', 0.001);")
check("ttest non-rejection, right tail, stricter Alpha",
      not _e["h1"][0, 0] and _e["p1"][0, 0] == 1
      and bool(_e["h2"][0, 0]) and _e["p2"][0, 0] < 0.01
      and not _e["h3"][0, 0] or _e["p3"][0, 0] < 0.001)
_e = _env32("x = [10 12 11 13 12]; y = [9 10 10 11 10];"
            " [h, p, ci, st] = ttest(x, y);"
            " [h2, p2] = ttest(x - y);")
check("ttest paired equals one-sample on differences",
      _e["p"][0, 0] == _e["p2"][0, 0] and bool(_e["h"][0, 0]))
_e = _env32("X = [2.1 3.1; 2.5 2.9; 1.9 3.4; 2.8 3.0];"
            " [h, p] = ttest(X, 2);")
check("ttest matrix tests each column",
      _e["h"].shape == (1, 2) and _e["p"].shape == (1, 2))
_e = _env32("[h, p, ci, st] = ttest2([2.1 2.5 1.9 2.8 2.2 2.4 2.0 2.6],"
            " [3.1 2.9 3.4 3.0 3.2]);"
            " [hw, pw, ciw, stw] = ttest2("
            " [2.1 2.5 1.9 2.8 2.2 2.4 2.0 2.6],"
            " [3.1 2.9 3.4 3.0 3.2], 'Vartype', 'unequal');")
check("ttest2 pooled and Welch against scipy values",
      bool(_e["h"][0, 0])
      and abs(_e["p"][0, 0] - 0.00032540906762053057) < 1e-9
      and _e["st"].data[0][0]["df"][0, 0] == 11
      and abs(_e["pw"][0, 0] - 0.00012805194361972688) < 1e-9
      and abs(_e["stw"].data[0][0]["df"][0, 0]
              - 10.993141806912577) < 1e-9)
_e = _env32("x = [ones(1, 10), 2*ones(1, 20), 3*ones(1, 30)];"
            " [h, p, st] = chi2gof(x, 'Edges', [0.5 1.5 2.5 3.5],"
            " 'Expected', [15 15 30]);")
check("chi2gof with Edges/Expected against scipy chisquare",
      not _e["h"][0, 0]
      and abs(_e["p"][0, 0] - 0.1888756028375618) < 1e-9
      and abs(_e["st"].data[0][0]["chi2stat"][0, 0]
              - 3.3333333333333335) < 1e-9
      and _e["st"].data[0][0]["df"][0, 0] == 2
      and np.allclose(_e["st"].data[0][0]["O"], [[10, 20, 30]]))
_e = _env32("rng(2); [h, p, st] = chi2gof(normrnd(0, 1, 1, 200));"
            " rng(2); [h2, p2] = chi2gof(exprnd(1, 1, 200));")
check("chi2gof fitted normal: normal data passes, exp fails",
      not _e["h"][0, 0] and _e["p"][0, 0] > 0.05
      and bool(_e["h2"][0, 0]))
_e = _env32("x = [ones(1,15), 2*ones(1,15)];"
            " y = [ones(1,10), 2*ones(1,5), ones(1,5), 2*ones(1,10)];"
            " [tbl, chi2, p, lab] = crosstab(x, y);")
check("crosstab table, chi2 and p against scipy contingency",
      np.allclose(_e["tbl"], [[10, 5], [5, 10]])
      and abs(_e["chi2"][0, 0] - 3.3333333333333335) < 1e-9
      and abs(_e["p"][0, 0] - 0.06788915486182893) < 1e-9)
check("hypothesis-test arity and help",
      val("n = nargout(@ttest);", "n")[0, 0] == 4
      and "ttest(x, m)" in val("s = help('ttest');", "s")
      and "crosstab" in builtin_help())
for _bad32 in (
        "y = tpdf(0, -1);",
        "x = tinv(1.5, 10);",
        "y = chi2pdf(1, 0);",
        "[h, p] = ttest([1]);",
        "[h, p] = ttest([1 2 3], 'Alpha', 2);",
        "[h, p] = ttest([1 2 3], 'Tail', 'up');",
        "[h, p] = ttest([1 2 3], 'Foo', 1);",
        "[h, p] = ttest2([1 2], [3 4], 'Vartype', 'mixed');",
        "[h, p] = chi2gof([1 2 3]);",
        "[h, p] = chi2gof(1:20, 'Expected', [10 10]);",
        "[tbl, c, p] = crosstab([1 2], [1]);"):
    try:
        run_source(_bad32)
        check(f"bad hypothesis call rejected: {_bad32}", False)
    except (EvalError, ParseError):
        check(f"bad hypothesis call rejected: {_bad32}", True)


# --- phase 33: linear regression and ANOVA (values vs scipy)
def _env33(src):
    return run_source(src).env


_e = _env33("a = fpdf(2, 3, 10); b = fcdf(3.71, 3, 10);"
            " c = finv(0.95, 3, 10); d = fcdf(finv(0.9, 5, 7), 5, 7);")
check("fpdf/fcdf/finv against scipy",
      abs(_e["a"][0, 0] - 0.1482109415591176) < 1e-12
      and abs(_e["b"][0, 0] - 0.9500574946122442) < 1e-12
      and abs(_e["c"][0, 0] - 3.7082648190468435) < 1e-9
      and abs(_e["d"][0, 0] - 0.9) < 1e-12)
_e = _env33("x = (1:5)'; y = 1 + 2*x + [0.1;-0.2;0.15;-0.1;0.05];"
            " [b, bint, r, rint, stats] = regress(y, [ones(5,1) x]);")
check("regress coefficients, CI and stats against hand OLS",
      np.allclose(_e["b"], [[1], [2]], atol=1e-12)
      and abs(_e["bint"][1, 0] - 1.8306013595773285) < 1e-9
      and abs(_e["bint"][1, 1] - 2.1693986404226715) < 1e-9
      and abs(_e["stats"][0, 0] - 0.9978795060496445) < 1e-12
      and abs(_e["stats"][0, 1] - 1411.7647058823497) < 1e-6
      and abs(_e["stats"][0, 2] - 4.146874789206121e-05) < 1e-12
      and abs(_e["stats"][0, 3] - 0.0283333333333334) < 1e-12
      and np.allclose(_e["r"], [[0.1], [-0.2], [0.15], [-0.1], [0.05]],
                      atol=1e-12)
      and np.all(_e["rint"][:, 0] < _e["r"].ravel())
      and np.all(_e["rint"][:, 1] > _e["r"].ravel()))
_e = _env33("mdl = fitlm((1:5)', 1 + 2*(1:5)'"
            " + [0.1;-0.2;0.15;-0.1;0.05]);"
            " yhat = predict(mdl, [6; 7]);"
            " r2 = mdl.Rsquared.Ordinary; rmse = mdl.RMSE;")
check("fitlm coefficients table, R2, RMSE and predict",
      np.allclose(_e["mdl"].data[0][0]["Coefficients"][:, 0],
                  [1, 2], atol=1e-12)
      and abs(_e["mdl"].data[0][0]["Coefficients"][1, 2]
              - 37.57345747) < 1e-6
      and abs(_e["mdl"].data[0][0]["Coefficients"][1, 3]
              - 4.14687479e-05) < 1e-12
      and abs(_e["r2"][0, 0] - 0.9978795060496445) < 1e-12
      and abs(_e["rmse"][0, 0] - np.sqrt(0.0283333333333334)) < 1e-12
      and np.allclose(_e["yhat"], [[13], [15]], atol=1e-12))
_e = _env33("mdl = fitlm((1:5)', 2*(1:5)', 'Intercept', false);"
            " yhat = predict(mdl, 10);")
check("fitlm without intercept recovers exact slope",
      abs(_e["mdl"].data[0][0]["Beta"][0, 0] - 2) < 1e-12
      and abs(_e["yhat"][0, 0] - 20) < 1e-12)
_e = _env33("[p, tbl, st] = anova1([5 8 3; 6 9 4; 7 7 5; 6 8 4]);"
            " [p2, tbl2] = anova1([5 6 7 6 8 9 7 8 3 4 5 4],"
            " [1 1 1 1 2 2 2 2 3 3 3 3]);")
check("anova1 matrix and group forms against scipy f_oneway",
      abs(_e["p"][0, 0] - 0.0002469758233644659) < 1e-12
      and abs(_e["p2"][0, 0] - _e["p"][0, 0]) < 1e-15
      and _e["tbl"].data[1][0] == "Columns"
      and abs(_e["tbl"].data[1][4][0, 0] - 24.0) < 1e-12
      and np.allclose(_e["st"].data[0][0]["means"], [[6, 8, 4]]))
_e = _env33("[p, tbl, st] = anova2([5 8 3; 6 9 4; 7 7 5; 6 8 4]);")
check("anova2 without reps: column/row p against hand SS",
      abs(_e["p"][0, 0] - 0.001371742112482853) < 1e-12
      and abs(_e["p"][0, 1] - 0.4547247457653535) < 1e-12
      and np.isnan(_e["p"][0, 2])
      and abs(_e["tbl"].data[1][1][0, 0] - 32.0) < 1e-12
      and abs(_e["tbl"].data[2][1][0, 0] - 2.0) < 1e-12)
_e = _env33("[p, tbl] = anova2([5 8; 7 10; 9 12; 11 14], 2);")
check("anova2 with reps: interaction tested, additive data p=1",
      abs(_e["p"][0, 0] - 0.039941968071718834) < 1e-12
      and abs(_e["p"][0, 1] - 0.016130089900092535) < 1e-12
      and abs(_e["p"][0, 2] - 1.0) < 1e-12
      and _e["tbl"].data[3][0] == "Interaction")
check("regression arity and help",
      val("n = nargout(@regress);", "n")[0, 0] == 5
      and "regress(y, X)" in val("s = help('regress');", "s")
      and "anova1" in builtin_help())
for _bad33 in (
        "y = fpdf(1, 0, 3);",
        "x = finv(1.5, 3, 10);",
        "[b] = regress([1;2], [1 1; 1 2]);",
        "[b] = regress([1;2;3;4], [1 2; 1 2; 1 2; 1 2]);",
        "[b] = regress([1;2;3;4], ones(3, 2));",
        "mdl = fitlm([1;2], [1;2;3]);",
        "mdl = fitlm((1:5)', (1:5)'); y = predict(mdl, [1 2; 3 4]);",
        "[p] = anova1([1 2 3]);",
        "[p] = anova1([1 2], [1 1 2]);",
        "[p] = anova2([1 2; 3 4; 5 6], 2);"):
    try:
        run_source(_bad33)
        check(f"bad regression call rejected: {_bad33}", False)
    except (EvalError, ParseError):
        check(f"bad regression call rejected: {_bad33}", True)


# --- phase 34: Monte Carlo, bootstrap, Latin hypercube
_e = _env33("rng(7); [est, se, ci] = montecarlo("
            "@(u) 4*((u(1,:).^2 + u(2,:).^2) < 1), 20000, 2);"
            " rng(7); [est2, se2, ci2] = montecarlo("
            "@(u) 4*((u(1,:).^2 + u(2,:).^2) < 1), 20000, 2);")
check("montecarlo pi estimate, se and seeded reproducibility",
      abs(_e["est"][0, 0] - np.pi) < 0.06
      and 0.008 < _e["se"][0, 0] < 0.016
      and _e["ci"][0, 0] < _e["est"][0, 0] < _e["ci"][0, 1]
      and abs((_e["ci"][0, 1] - _e["ci"][0, 0])
              - 2 * 1.959963984540054 * _e["se"][0, 0]) < 1e-12
      and _e["est"][0, 0] == _e["est2"][0, 0]
      and _e["se"][0, 0] == _e["se2"][0, 0])
_e = _env33("rng(3); [est, se, ci, s] = montecarlo(@(u) u^2, 5000);")
check("montecarlo scalar-only f loops, E[U^2]=1/3, samples kept",
      abs(_e["est"][0, 0] - 1 / 3) < 0.02
      and _e["s"].shape == (1, 5000)
      and abs(float(np.mean(_e["s"])) - _e["est"][0, 0]) < 1e-15)
_e = _env33("rng(11); [bs, sam] = bootstrp(500, @mean,"
            " [2 4 4 5 7 9]);"
            " rng(11); [bs2, sam2] = bootstrp(500, @mean,"
            " [2 4 4 5 7 9]);")
check("bootstrp mean distribution and seeded reproducibility",
      _e["bs"].shape == (500, 1) and _e["sam"].shape == (6, 500)
      and np.all((_e["sam"] >= 1) & (_e["sam"] <= 6))
      and abs(float(np.mean(_e["bs"])) - 31 / 6) < 0.15
      and np.array_equal(_e["bs"], _e["bs2"])
      and np.array_equal(_e["sam"], _e["sam2"]))
_e = _env33("rng(5); X = lhsdesign(20, 3);"
            " Y = lhsdesign(10, 2, 'smooth', 'off');")
check("lhsdesign one point per stratum, smooth off is midpoints",
      _e["X"].shape == (20, 3)
      and np.all((_e["X"] > 0) & (_e["X"] < 1))
      and all(np.array_equal(np.sort(np.floor(_e["X"][:, j] * 20)),
                             np.arange(20)) for j in range(3))
      and np.allclose(np.sort(_e["Y"][:, 0]),
                      (np.arange(10) + 0.5) / 10))
check("montecarlo arity and help",
      val("n = nargout(@montecarlo);", "n")[0, 0] == 4
      and "montecarlo(f, n)" in val("s = help('montecarlo');", "s")
      and "lhsdesign" in builtin_help())
for _bad34 in (
        "[e] = montecarlo(@(u) u, 1);",
        "[e] = montecarlo(@(u) u, 100, 0);",
        "[e] = montecarlo(3, 100);",
        "[e] = montecarlo(@(u) [1;2], 10);",
        "b = bootstrp(0, @mean, [1 2 3]);",
        "b = bootstrp(10, @mean, [1]);",
        "X = lhsdesign(0, 3);",
        "X = lhsdesign(10, 3, 'smooth', 'maybe');"):
    try:
        run_source(_bad34)
        check(f"bad monte carlo call rejected: {_bad34}", False)
    except (EvalError, ParseError):
        check(f"bad monte carlo call rejected: {_bad34}", True)


# --- phase 35: M/M/c, M/G/1, M/M/c/K, Erlang, Jackson network
_e = _env33("r = mmc(8, 10, 2); r1 = mmc(8, 10, 1); m = mm1(8, 10);")
check("mmc hand values and c=1 reduces to mm1",
      np.allclose(_e["r"], [[0.4, 0.9523809523809523,
                             0.15238095238095238, 0.11904761904761905,
                             0.01904761904761905, 0.42857142857142855,
                             0.22857142857142856]], atol=1e-12)
      and np.allclose(_e["r1"][0, :5], _e["m"][0, :], atol=1e-12)
      and abs(_e["r1"][0, 5] - 0.2) < 1e-12
      and abs(_e["r1"][0, 6] - 0.8) < 1e-12)
_e = _env33("d = mg1(8, 10, 0); m = mg1(8, 10, 0.01); r = mm1(8, 10);")
check("mg1 Pollaczek-Khinchine: M/D/1 half queue, var=1/mu^2 is mm1",
      np.allclose(_e["d"], [[0.8, 2.4, 1.6, 0.3, 0.2]], atol=1e-12)
      and np.allclose(_e["m"], _e["r"], atol=1e-12))
_e = _env33("b = erlangb(2, 2); b1 = erlangb(1, 1);"
            " c = erlangc(0.8, 2); r = mmc(8, 10, 2);")
check("erlangb/erlangc hand values, erlangc equals mmc Pw",
      abs(_e["b"][0, 0] - 0.4) < 1e-12
      and abs(_e["b1"][0, 0] - 0.5) < 1e-12
      and abs(_e["c"][0, 0] - 0.22857142857142856) < 1e-12
      and abs(_e["c"][0, 0] - _e["r"][0, 6]) < 1e-12)
_e = _env33("r = mmck(8, 10, 1, 1); big = mmck(8, 10, 2, 200);"
            " inf = mmc(8, 10, 2); over = mmck(30, 10, 2, 5);")
check("mmck loss system, large K tends to mmc, overload stays finite",
      np.allclose(_e["r"], [[0.8, 4 / 9, 0, 0.1, 0, 5 / 9, 4 / 9]],
                  atol=1e-12)
      and abs(_e["big"][0, 1] - _e["inf"][0, 1]) < 1e-9
      and _e["big"][0, 6] < 1e-12
      and _e["over"][0, 0] == 1.5
      and 0 < _e["over"][0, 6] < 1
      and _e["over"][0, 1] <= 5)
_e = _env33("[tbl, Ltot, Wtot] = jackson([4 0], [0 0.5; 0 0],"
            " [10 10]);"
            " [tbl2, L2, W2] = jackson([8 0], [0 1; 0 0],"
            " [10 10], [2 1]);")
check("jackson traffic equations, node table and Little totals",
      np.allclose(_e["tbl"][:, 0], [4, 2])
      and np.allclose(_e["tbl"][:, 2], [2 / 3, 0.25], atol=1e-12)
      and abs(_e["Ltot"][0, 0] - 11 / 12) < 1e-12
      and abs(_e["Wtot"][0, 0] - 11 / 48) < 1e-12
      and np.allclose(_e["tbl2"][:, 0], [8, 8])
      and abs(_e["tbl2"][0, 2] - 0.9523809523809523) < 1e-12
      and abs(_e["tbl2"][1, 2] - 4.0) < 1e-12)
check("queue arity and help",
      val("n = nargout(@jackson);", "n")[0, 0] == 3
      and "mmc(lambda, mu, c)" in val("s = help('mmc');", "s")
      and "jackson" in builtin_help())
for _bad35 in (
        "r = mmc(20, 10, 2);",
        "r = mmc(8, 10, 0);",
        "r = mg1(10, 10, 0);",
        "r = mg1(8, 10, -1);",
        "r = mmck(8, 10, 2, 1);",
        "b = erlangb(-1, 2);",
        "p = erlangc(2, 2);",
        "[t] = jackson([4 0], [0 1.5; 0 0], [10 10]);",
        "[t] = jackson([4 0], [0 0.5; 0 0], [10]);",
        "[t] = jackson([40 0], [0 0.5; 0 0], [10 10]);"):
    try:
        run_source(_bad35)
        check(f"bad queue call rejected: {_bad35}", False)
    except (EvalError, ParseError):
        check(f"bad queue call rejected: {_bad35}", True)


# --- phase 36: EOQ with backorders, joint replenishment, newsvendor
_e = _env33("[Q, Imax, Smax, TC] = eoqshort(10000, 50, 2, 8);"
            " Qb = eoqshort(10000, 50, 2, 1e12);"
            " Q0 = eoq(10000, 50, 2);")
check("eoqshort hand values, huge B tends to plain eoq",
      abs(_e["Q"][0, 0] - 790.5694150420949) < 1e-9
      and abs(_e["Imax"][0, 0] - 632.4555320336759) < 1e-9
      and abs(_e["Smax"][0, 0] - 158.11388300841898) < 1e-9
      and abs(_e["Imax"][0, 0] + _e["Smax"][0, 0]
              - _e["Q"][0, 0]) < 1e-9
      and abs(_e["TC"][0, 0] - 1264.9110640673518) < 1e-9
      and abs(_e["Qb"][0, 0] - _e["Q0"][0, 0]) < 1e-6)
_e = _env33("[T, Q, TC] = eoqjoint([10000 5000], 50, [10 10],"
            " [2 4]);")
check("eoqjoint common cycle hand values, beats ordering alone",
      abs(_e["T"][0, 0] - 0.05916079783099616) < 1e-12
      and np.allclose(_e["Q"], [[591.6079783099616,
                                 295.8039891549808]], atol=1e-9)
      and abs(_e["TC"][0, 0] - 2366.4319132398464) < 1e-9
      and _e["TC"][0, 0] < 2 * np.sqrt(2 * 10000 * 60 * 2))
_e = _env33("[Q, cf, es, el, ec] = newsvendor(100, 20, 9, 1);"
            " [Q0, cf0, es0, el0, ec0] = newsvendor(100, 0, 9, 1);"
            " Qlow = newsvendor(10, 100, 1, 99);")
check("newsvendor critical fractile, loss expectations, floors",
      abs(_e["cf"][0, 0] - 0.9) < 1e-12
      and abs(_e["Q"][0, 0] - 125.63103131089201) < 1e-9
      and abs(_e["es"][0, 0] - 0.9468635075605331) < 1e-9
      and abs(_e["el"][0, 0] - _e["es"][0, 0]
              - (_e["Q"][0, 0] - 100)) < 1e-9
      and abs(_e["ec"][0, 0] - 35.09966638649735) < 1e-9
      and _e["Q0"][0, 0] == 100 and _e["ec0"][0, 0] == 0
      and _e["Qlow"][0, 0] == 0)
check("inventory phase 36 arity and help",
      val("n = nargout(@newsvendor);", "n")[0, 0] == 5
      and "eoqshort(D, S, H, B)" in val("s = help('eoqshort');", "s")
      and "eoqjoint" in builtin_help())
for _bad36 in (
        "[Q] = eoqshort(10000, 50, 2, 0);",
        "[Q] = eoqshort(-1, 50, 2, 8);",
        "[T] = eoqjoint([10000 5000], 50, [10], [2 4]);",
        "[T] = eoqjoint([10000], 0, [0], [2]);",
        "[Q] = newsvendor(100, 20, 0, 1);",
        "[Q] = newsvendor(100, -1, 9, 1);"):
    try:
        run_source(_bad36)
        check(f"bad inventory call rejected: {_bad36}", False)
    except (EvalError, ParseError):
        check(f"bad inventory call rejected: {_bad36}", True)


# --- phase 37: MRP explosion, line balancing (RPW), takt
_e = _env33("[rel, rec, proj, gross] = mrp("
            "[0 0 0 10 0 20; 0 0 0 0 0 0; 0 0 0 0 0 0],"
            " [0 2 0; 0 0 3; 0 0 0], [1 1 1], [0 5 0]);")
check("mrp three-level explosion with on-hand netting",
      np.array_equal(_e["rel"], [[0, 0, 10, 0, 20, 0],
                                 [0, 15, 0, 40, 0, 0],
                                 [45, 0, 120, 0, 0, 0]])
      and np.array_equal(_e["rec"], [[0, 0, 0, 10, 0, 20],
                                     [0, 0, 15, 0, 40, 0],
                                     [0, 45, 0, 120, 0, 0]])
      and np.array_equal(_e["gross"][1], [0, 0, 20, 0, 40, 0])
      and np.array_equal(_e["proj"][1], [5, 5, 0, 0, 0, 0]))
_e = _env33("[rel, rec, proj] = mrp([0 25], [0], [1], [0], 10);"
            " [rel2, rec2] = mrp([10], [0], [2], [0]);")
check("mrp fixed lot rounds up, past-due release clamps to period 1",
      np.array_equal(_e["rel"], [[30, 0]])
      and np.array_equal(_e["rec"], [[0, 30]])
      and np.array_equal(_e["proj"], [[0, 5]])
      and np.array_equal(_e["rel2"], [[10]]))
_e = _env33("[a, loads, eff, idle, minSt] = linebal([6 5 4 3 2],"
            " [0 0; 1 0; 1 0; 2 3; 4 0], 10); t = takt(450, 90);")
check("linebal RPW perfect balance and takt",
      np.array_equal(_e["a"], [[1, 2, 1, 2, 2]])
      and np.array_equal(_e["loads"], [[10, 10]])
      and _e["eff"][0, 0] == 1 and _e["idle"][0, 0] == 0
      and _e["minSt"][0, 0] == 2 and _e["t"][0, 0] == 5)
_e = _env33("[a, loads, eff, idle, minSt] = linebal([4 4 4],"
            " [0; 0; 0], 10);")
check("linebal idle and efficiency arithmetic",
      np.array_equal(_e["loads"], [[8, 4]])
      and abs(_e["eff"][0, 0] - 0.6) < 1e-12
      and _e["idle"][0, 0] == 8 and _e["minSt"][0, 0] == 2)
check("mrp/linebal arity and help",
      val("n = nargout(@linebal);", "n")[0, 0] == 5
      and "mrp(demand, bom, lead, onhand)"
      in val("s = help('mrp');", "s")
      and "takt" in builtin_help())
for _bad37 in (
        "[r] = mrp([0 10], [0 1; 1 0], [1 1], [0 0]);",
        "[r] = mrp([0 10; 0 0], [0 2; 0 0], [1], [0 0]);",
        "[r] = mrp([0 -1], [0], [1], [0]);",
        "[a] = linebal([6 12], [0; 0], 10);",
        "[a] = linebal([3 3], [2; 1], 10);",
        "t = takt(450, 0);"):
    try:
        run_source(_bad37)
        check(f"bad mrp/linebal call rejected: {_bad37}", False)
    except (EvalError, ParseError):
        check(f"bad mrp/linebal call rejected: {_bad37}", True)


# --- phase 38: Johnson rule, single-machine rules, text Gantt
_e = _env33("[seq, Cmax, tbl, idle] = johnson([3 6 5 7 4],"
            " [6 2 4 3 8]);")
check("johnson sequence, makespan 27 (brute-force optimum), table",
      np.array_equal(_e["seq"], [[1, 5, 3, 4, 2]])
      and _e["Cmax"][0, 0] == 27 and _e["idle"][0, 0] == 4
      and np.array_equal(_e["tbl"][:, 0], [1, 5, 3, 4, 2])
      and np.array_equal(_e["tbl"][:, 6], [9, 17, 21, 24, 27]))
_e = _env33("[seq, tbl, m] = jobsched([3 1 4 2], [6 4 9 5],"
            " 'spt');"
            " [seq2, tbl2, m2] = jobsched([3 1 4 2], [5 9 6 4],"
            " 'edd');"
            " seq3 = jobsched([3 1 4 2], [6 4 9 5]);")
check("jobsched spt/edd sequences, tardiness metrics, spt default",
      np.array_equal(_e["seq"], [[2, 4, 1, 3]])
      and np.array_equal(_e["m"], [[10, 5, 0.25, 1, 1]])
      and np.array_equal(_e["seq2"], [[4, 1, 3, 2]])
      and np.array_equal(_e["m2"], [[10, 6.5, 1, 3, 2]])
      and np.array_equal(_e["seq3"], _e["seq"]))
_e = _env33("s = gantt([3 2]); s2 = gantt([0 2], [3 5]);"
            " s3 = gantt([100 1]);")
check("gantt text chart exact rows and 60-char scaling",
      _e["s"] == "J1 |###..\nJ2 |...##"
      and _e["s2"] == "J1 |###..\nJ2 |..###"
      and all(len(line.split("|")[1]) == 60
              for line in _e["s3"].splitlines()))
check("scheduling arity and help",
      val("n = nargout(@johnson);", "n")[0, 0] == 4
      and "johnson(p1, p2)" in val("s = help('johnson');", "s")
      and "gantt" in builtin_help())
for _bad38 in (
        "[s] = johnson([3 6], [6]);",
        "[s] = johnson([3 -1], [6 2]);",
        "[s] = jobsched([3 1], [6 4], 'random');",
        "[s] = jobsched([3 0], [6 4]);",
        "s = gantt([-1 3]);",
        "s = gantt([2], [1]);"):
    try:
        run_source(_bad38)
        check(f"bad scheduling call rejected: {_bad38}", False)
    except (EvalError, ParseError):
        check(f"bad scheduling call rejected: {_bad38}", True)



# --- phase 39: transportation and assignment problems
_e = _env33("[X, total, slack] = transport("
            "[8 6 10; 9 12 13; 14 9 16], [20 30 25], [10 35 30]);")
check("transport balanced optimum 735, row/col sums met",
      _e["total"][0, 0] == 735
      and np.array_equal(_e["X"].sum(axis=1), [20, 30, 25])
      and np.array_equal(_e["X"].sum(axis=0), [10, 35, 30])
      and np.array_equal(_e["slack"], [[0, 0]]))
_e = _env33("[X, t, sl] = transport([5 9; 9 5], [30 20], [10 10]);"
            " [X2, t2, sl2] = transport([5 9; 9 5], [10 10],"
            " [30 20]);")
check("transport unbalanced: excess supply / unmet demand in slack",
      np.array_equal(_e["X"], [[10, 0], [0, 10]])
      and _e["t"][0, 0] == 100
      and np.array_equal(_e["sl"], [[30, 0]])
      and np.array_equal(_e["sl2"], [[0, 30]]))
_e = _env33("[pairs, total, asg] = assignment([9 2 7; 6 4 3;"
            " 5 8 1]); [p2, t2, a2] = assignment([9 2; 6 4; 5 8]);"
            " [p3, t3] = assignment([9 2 7; 6 4 3], 'max');")
check("assignment hungarian optimum, rectangular 0, max sense",
      np.array_equal(_e["pairs"], [[1, 2], [2, 1], [3, 3]])
      and _e["total"][0, 0] == 9
      and np.array_equal(_e["asg"], [[2, 1, 3]])
      and np.array_equal(_e["a2"], [[2, 0, 1]])
      and _e["t2"][0, 0] == 7 and _e["t3"][0, 0] == 13)
check("transport/assignment arity and help",
      val("n = nargout(@transport);", "n")[0, 0] == 3
      and "transport(cost, supply, demand)"
      in val("s = help('transport');", "s")
      and "assignment" in builtin_help())
for _bad39 in (
        "[X] = transport([8 6; 9 12], [20], [10 10]);",
        "[X] = transport([8 6; 9 12], [20 -1], [10 10]);",
        "[p] = assignment([9 2; 6 4], 'sideways');",
        "[p] = assignment('cost');"):
    try:
        run_source(_bad39)
        check(f"bad transport/assignment call rejected: {_bad39}",
              False)
    except (EvalError, ParseError):
        check(f"bad transport/assignment call rejected: {_bad39}",
              True)



# --- phase 40: mixed-integer programming intprog/intlinprog
_e = _env33("[x, fv, flag, out] = intprog([-3; -5], [1 2],"
            " [1 0; 0 2; 3 2], [4; 12; 18]);")
check("intprog integer optimum matches LP vertex, output struct",
      np.array_equal(_e["x"], [[2], [6]])
      and _e["fv"][0, 0] == -36 and _e["flag"][0, 0] == 1
      and _e["out"].data[0][0]["gap"][0, 0] == 0)
_e = _env33("[x, fv] = intlinprog([-8; -11; -6; -4], 'all',"
            " [2 3 4 5], 7, [], [], [], [1; 1; 1; 1]);"
            " [x2, fv2] = intprog([-1; -1], 1, [2 2], 5);")
check("intprog knapsack binary and mixed integer/continuous",
      np.array_equal(_e["x"], [[1], [1], [0], [0]])
      and _e["fv"][0, 0] == -19
      and _e["x2"][0, 0] == int(_e["x2"][0, 0])
      and abs(_e["x2"].sum() - 2.5) < 1e-9
      and _e["fv2"][0, 0] == -2.5)
_e = _env33("[x, fv, flag] = intprog([1], 1, [1; -1], [-1; -5]);"
            " [x2, fv2, flag2] = intprog([-1], 1, [], []);"
            " [x3, fv3] = intprog([-1; -2], [1 2], [1 1], 10,"
            " [1, -1], 0);")
check("intprog infeasible -2, unbounded -3, equality constraint",
      _e["flag"][0, 0] == -2 and _e["x"].size == 0
      and _e["flag2"][0, 0] == -3
      and np.array_equal(_e["x3"], [[5], [5]])
      and _e["fv3"][0, 0] == -15)
check("intprog arity and help",
      val("n = nargout(@intprog);", "n")[0, 0] == 4
      and "intprog(f, intcon, A, b)"
      in val("s = help('intprog');", "s")
      and "intlinprog" in builtin_help())
for _bad40 in (
        "[x] = intprog([-3; -5], [3], [1 0], 4);",
        "[x] = intprog([-3; -5], 'some', [1 0], 4);",
        "[x] = intprog([-3; -5], [1 2], [1 0 0], 4);",
        "[x] = intprog([-3; -5], [1 2], [1 0], 4, [], [], 5, 1);"):
    try:
        run_source(_bad40)
        check(f"bad intprog call rejected: {_bad40}", False)
    except (EvalError, ParseError):
        check(f"bad intprog call rejected: {_bad40}", True)



# --- phase 41: decision tree, EMV/EVPI, AHP
_e = _env33("[ev, choice, tbl] = dectree([1 2 0 0 0],"
            " [0 1 1 2 2], [1 1 1 0.6 0.4],"
            " [0 0 30 100, -20]);")
check("dectree rollback picks chance branch EV 52 over sure 30",
      _e["ev"][0, 0] == 52
      and np.array_equal(_e["choice"], [[2, 0, 0, 0, 0]])
      and np.array_equal(_e["tbl"][:, 5], [52, 52, 30, 100, -20]))
_e = _env33("[ev, best, evpi, eol] = emv([100, -20; 30 30],"
            " [0.6 0.4]);")
check("emv values, best action, EVPI = min EOL = 20",
      np.array_equal(_e["ev"], [[52, 30]])
      and _e["best"][0, 0] == 1 and _e["evpi"][0, 0] == 20
      and np.array_equal(_e["eol"], [[20, 42]]))
_e = _env33("[w, lam, ci, cr] = ahp([1 2 4; 0.5 1 2;"
            " 0.25 0.5 1]);"
            " [w2, lam2, ci2, cr2] = ahp("
            "[1 3 5; 1/3 1 3; 0.2 1/3 1]);")
check("ahp consistent weights 4/7,2/7,1/7 CR 0; Saaty example",
      np.allclose(_e["w"].ravel(), [4 / 7, 2 / 7, 1 / 7])
      and abs(_e["lam"][0, 0] - 3) < 1e-9
      and abs(_e["cr"][0, 0]) < 1e-9
      and abs(_e["w2"].sum() - 1) < 1e-12
      and abs(_e["cr2"][0, 0] - 0.0332) < 1e-3)
check("dectree/emv/ahp arity and help",
      val("n = nargout(@ahp);", "n")[0, 0] == 4
      and "dectree(kind, parent, prob, payoff)"
      in val("s = help('dectree');", "s")
      and "emv" in builtin_help())
for _bad41 in (
        "[ev] = dectree([1 0], [0 0], [1 1], [0 5]);",
        "[ev] = dectree([2 0 0], [0 1 1], [1 0.6 0.3],"
        " [0 5 6]);",
        "[ev] = emv([100 30], [0.6 0.3]);",
        "[w] = ahp([1 2; 0.4 1]);"):
    try:
        run_source(_bad41)
        check(f"bad decision call rejected: {_bad41}", False)
    except (EvalError, ParseError):
        check(f"bad decision call rejected: {_bad41}", True)



# --- phase 42: reliability, Weibull fit, MTBF, system reliability
_e = _env33("[parm, ml] = wblfit([120 340 560 890 1500 2100 75 430]);"
            " [R, hz, pdf] = wblrel(1000, 1000, 2);"
            " [R0, hz0] = wblrel([0 500], 1000, 1);")
check("wblfit matches scipy MLE; R(eta)=exp(-1), hazard, pdf=hz*R",
      abs(_e["parm"][0, 0] - 778.1847) < 1e-3
      and abs(_e["parm"][0, 1] - 1.09331) < 1e-4
      and abs(_e["ml"][0, 0] - 752.4038) < 1e-3
      and abs(_e["R"][0, 0] - np.exp(-1)) < 1e-12
      and abs(_e["hz"][0, 0] - 0.002) < 1e-12
      and abs(_e["pdf"][0, 0] - _e["hz"][0, 0] * _e["R"][0, 0]) < 1e-15
      and np.allclose(_e["hz0"], [[0.001, 0.001]]))
_e = _env33("[parm, ml] = wblfit([100 200 300 1000], [0 0 0 1]);"
            " [m, lam] = mtbf(10000, 8); [m2, lam2] = mtbf([100 300]);"
            " [A, U] = avail(990, 10);")
check("wblfit censored, mtbf both forms, availability 0.99",
      abs(_e["parm"][0, 0] - 531.7973) < 1e-3
      and abs(_e["parm"][0, 1] - 0.92099) < 1e-4
      and _e["m"][0, 0] == 1250 and abs(_e["lam"][0, 0] - 0.0008) < 1e-15
      and _e["m2"][0, 0] == 200
      and abs(_e["A"][0, 0] - 0.99) < 1e-12
      and abs(_e["U"][0, 0] - 0.01) < 1e-12)
_e = _env33("rs = sysrel([0.9 0.8]); rp = sysrel([0.9 0.8], 'parallel');"
            " rk = sysrel([0.9 0.9 0.9], 2);"
            " rk2 = sysrel([1 0.5 0], 2);")
check("sysrel series/parallel/k-out-of-n exact values",
      abs(_e["rs"][0, 0] - 0.72) < 1e-12
      and abs(_e["rp"][0, 0] - 0.98) < 1e-12
      and abs(_e["rk"][0, 0] - 0.972) < 1e-12
      and abs(_e["rk2"][0, 0] - 0.5) < 1e-12)
check("reliability arity and help",
      val("n = nargout(@wblfit);", "n")[0, 0] == 2
      and "wblrel(t, eta, beta)" in val("s = help('wblrel');", "s")
      and "sysrel" in builtin_help())
for _bad42 in (
        "[p] = wblfit([100 200], [1 1]);",
        "[p] = wblfit([100, -5, 300]);",
        "[R] = wblrel(-1, 1000, 2);",
        "[m] = mtbf(10000, 0);",
        "r = sysrel([0.9 1.2]);",
        "r = sysrel([0.9 0.8], 3);"):
    try:
        run_source(_bad42)
        check(f"bad reliability call rejected: {_bad42}", False)
    except (EvalError, ParseError):
        check(f"bad reliability call rejected: {_bad42}", True)




# --- phase 43: p/np/c/u control charts and process capability
_e = _env33("[tbl, pbar] = pchart([2 3 1 20], 100);"
            " [tbl2, pbar2] = pchart([2 3], [100 50]);"
            " [ntbl, nlim] = npchart([2 3 1 20], 100);")
check("pchart pbar/limits/out flag, variable n, npchart limits",
      abs(_e["pbar"][0, 0] - 0.065) < 1e-12
      and abs(_e["tbl"][0, 3] - 0.13895776) < 1e-7
      and np.array_equal(_e["tbl"][:, 4], [0, 0, 0, 1])
      and abs(_e["pbar2"][0, 0] - 5 / 150) < 1e-12
      and _e["tbl2"][0, 3] < _e["tbl2"][1, 3]
      and abs(_e["nlim"][0, 1] - 6.5) < 1e-12
      and abs(_e["nlim"][0, 2] - 13.89577582) < 1e-7
      and np.array_equal(_e["ntbl"][:, 1], [0, 0, 0, 1]))
_e = _env33("[ctbl, clim] = cchart([4 6 5 20]);"
            " [utbl, ubar] = uchart([12 9 15 40], 10);")
check("cchart and uchart centres, limits, out flags",
      abs(_e["clim"][0, 1] - 8.75) < 1e-12
      and abs(_e["clim"][0, 2] - 17.62411967) < 1e-7
      and _e["clim"][0, 0] == 0
      and np.array_equal(_e["ctbl"][:, 1], [0, 0, 0, 1])
      and abs(_e["ubar"][0, 0] - 1.9) < 1e-12
      and np.array_equal(_e["utbl"][:, 4], [0, 0, 0, 1]))
_e = _env33("[idx, mu, sw, so] = capability([8 9 10 11 12], 4, 16);"
            " [idx2, mu2, sw2, so2] = capability("
            "[10 11 9; 10 10 11; 9 10 10], 4, 16);"
            " [idx3] = capability([8 9 10 11 12], [], 16);")
check("capability vector Cp=Cpk=Pp, subgroup Rbar/d2, one-sided",
      np.allclose(_e["idx"], 1.26491106, atol=1e-7)
      and _e["mu"][0, 0] == 10
      and abs(_e["idx2"][0, 0] - 2.5395) < 1e-3
      and abs(_e["idx2"][0, 2] - 2.82842712) < 1e-7
      and abs(_e["sw2"][0, 0] - 0.78755661) < 1e-7
      and np.isnan(_e["idx3"][0, 0])
      and abs(_e["idx3"][0, 1] - 1.26491106) < 1e-7)
check("qc arity and help",
      val("n = nargout(@capability);", "n")[0, 0] == 4
      and "pchart(d, n)" in val("s = help('pchart');", "s")
      and "cchart" in builtin_help())
for _bad43 in (
        "[t] = pchart([2 300], 100);",
        "[t] = npchart([2 3], [100 50]);",
        "[t] = cchart([4, -1, 5]);",
        "[i] = capability([8 9 10], 16, 4);",
        "[i] = capability([8 9 10], [], []);"):
    try:
        run_source(_bad43)
        check(f"bad qc call rejected: {_bad43}", False)
    except (EvalError, ParseError):
        check(f"bad qc call rejected: {_bad43}", True)




# --- phase 44: Holt, Holt-Winters, trend regression, seasonal indices
_e = _env33("[fc, mae, rmse] = holt([10 12 14 16], 0.5, 0.3, 3);"
            " [fc2, mae2] = holt([10 11 13 12 15], 0.8, 0.2);")
check("holt exact on linear series, trend carried forward",
      np.array_equal(_e["fc"], [[18, 20, 22]])
      and _e["mae"][0, 0] == 0 and _e["mae2"][0, 0] > 0
      and _e["fc2"].shape == (1, 1))
_e = _env33("[fc, mae, rmse, seas] = holtwinters("
            "[10 20 30 40 14 24 34 44 18 28 38 48], 4, 0.5, 0.3, 0.4);"
            " [fc2, mae2] = holtwinters([10 20 30 40 10 20 30 40],"
            " 4, 0.5, 0.3, 0.4, 2);")
check("holtwinters exact on trend+seasonal and pure seasonal",
      np.array_equal(_e["fc"], [[22, 32, 42, 52]])
      and _e["mae"][0, 0] == 0
      and np.allclose(_e["seas"], [[-13.5, -4.5, 4.5, 13.5]])
      and np.array_equal(_e["fc2"], [[10, 20]]))
_e = _env33("[fc, coef, mae, rmse, r2] = trendfc([10 12 14 16], 2);"
            " [fc2, coef2] = trendfc([1 4 9 16 25], 1, 2);"
            " [idx, adj] = seasidx([10 20 30 40 10 20 30 40], 4);")
check("trendfc linear/quadratic exact, seasidx ratio-to-mean",
      np.allclose(_e["fc"], [[18, 20]])
      and np.allclose(_e["coef"], [[2, 8]], atol=1e-9)
      and abs(_e["r2"][0, 0] - 1) < 1e-12
      and abs(_e["fc2"][0, 0] - 36) < 1e-9
      and np.allclose(_e["idx"], [[0.4, 0.8, 1.2, 1.6]])
      and np.allclose(_e["adj"], 25))
check("forecast arity and help",
      val("n = nargout(@holtwinters);", "n")[0, 0] == 4
      and "holtwinters(demand, m, alpha, beta, gamma, h)"
      in val("s = help('holtwinters');", "s")
      and "trendfc" in builtin_help())
for _bad44 in (
        "[f] = holt([10 12], 1.5, 0.3);",
        "[f] = holtwinters([10 20 30 40], 4, 0.5, 0.3, 0.4);",
        "[f] = trendfc([10 12 14], 1, 3);",
        "[i] = seasidx([10 20 30], 4);"):
    try:
        run_source(_bad44)
        check(f"bad forecast call rejected: {_bad44}", False)
    except (EvalError, ParseError):
        check(f"bad forecast call rejected: {_bad44}", True)



# --- phase 45: SVG output for plot (saveas/exportgraphics/print)
import xml.etree.ElementTree as _ET45
with tempfile.TemporaryDirectory() as _d45:
    _f45 = os.path.join(_d45, "fig.svg")
    run_source("plot([1 4 9 16], '-o'); title('a<b & c');"
               " xlabel('t'); ylabel('y'); grid('on');"
               f" saveas('{_f45}', 640, 400);")
    _svg45 = open(_f45, encoding="utf-8").read()
    _root45 = _ET45.fromstring(_svg45)
    _ns45 = "{http://www.w3.org/2000/svg}"
    _poly45 = _root45.findall(f"{_ns45}polyline")
    _pts45 = _poly45[0].get("points").split()
    check("saveas writes valid SVG: size, title escaped, polyline",
          _root45.get("width") == "640"
          and _root45.get("height") == "400"
          and "a&lt;b &amp; c" in _svg45
          and len(_poly45) == 1 and len(_pts45) == 4
          and _svg45.count("<circle") == 4
          and ">t</text>" in _svg45 and ">y</text>" in _svg45)
    # first point is bottom-left data corner, last is top-right
    _x0, _y0 = (float(v) for v in _pts45[0].split(","))
    _x1, _y1 = (float(v) for v in _pts45[-1].split(","))
    check("svg geometry: x grows right, y grows up",
          _x0 < _x1 and _y0 > _y1 and _x0 == 70.0)
    _f45b = os.path.join(_d45, "fig2.svg")
    _r45 = run_source("plot([1 4 nan 9 16], '--'); hold('on');"
                      " plot([16 9 nan 4 1], ':');"
                      f" exportgraphics('{_f45b}'); drawnow();")
    _svg45b = open(_f45b, encoding="utf-8").read()
    check("svg NaN breaks lines, dash styles, figure stays current",
          _svg45b.count("<polyline") == 4
          and 'stroke-dasharray="8,5"' in _svg45b
          and 'stroke-dasharray="2,4"' in _svg45b
          and 'width="800"' in _svg45b
          and len(_r45.output) > 5)
    _f45c = os.path.join(_d45, "fig3.svg")
    run_source(f"plot([3 1 2]); print('{_f45c}', '-dsvg');")
    check("print -dsvg writes the figure",
          os.path.getsize(_f45c) > 200)
check("svg arity and help",
      val("n = nargin(@saveas);", "n")[0, 0] == -1
      and "saveas('fig.svg')" in val("s = help('saveas');", "s")
      and "exportgraphics" in builtin_help())
for _bad45 in ("saveas('fig.svg');",
               "plot([1 2]); saveas('fig.png');",
               "plot([1 2]); saveas('fig.svg', 100, 100);",
               "plot([1 2]); print('fig.svg', '-dpng');",
               "plot([1 inf]); saveas('fig.svg');"):
    try:
        run_source(_bad45)
        check(f"bad svg call rejected: {_bad45}", False)
    except (EvalError, ParseError):
        check(f"bad svg call rejected: {_bad45}", True)


# --- phase 46: Excel (.xlsx) and JSON read/write
with tempfile.TemporaryDirectory() as _d46:
    _x46 = os.path.join(_d46, "data.xlsx")
    run_source("writecell({'name','score';'ali',19.5;'sara',[]},"
               f" '{_x46}', 'Sheet', 'Scores');")
    _e46 = _env33(f"C = readcell('{_x46}');"
                  f" A = readmatrix('{_x46}', 'Sheet', 'Scores');"
                  f" B = readmatrix('{_x46}', 'Sheet', 1);")
    check("xlsx writecell/readcell roundtrip, heading row skipped",
          _e46["C"].data[0] == ["name", "score"]
          and _e46["C"].data[1][0] == "ali"
          and _e46["C"].data[1][1][0, 0] == 19.5
          and _e46["C"].data[2][1].size == 0
          and _e46["A"].shape == (2, 2)
          and _e46["A"][0, 1] == 19.5
          and np.isnan(_e46["A"][1, 1])
          and np.array_equal(np.isnan(_e46["B"]),
                             np.isnan(_e46["A"])))
    _m46 = os.path.join(_d46, "m.xlsx")
    _c46 = os.path.join(_d46, "m.csv")
    _e46 = _env33(f"writematrix([1 2;3 nan], '{_m46}');"
                  f" writematrix([1 2;3 4], '{_c46}',"
                  " 'Delimiter', ';');"
                  f" A = readmatrix('{_m46}');"
                  f" B = readmatrix('{_c46}');"
                  f" C = readcell('{_c46}');")
    check("writematrix xlsx/csv roundtrip, NaN empty cell",
          _e46["A"][0, 0] == 1 and np.isnan(_e46["A"][1, 1])
          and np.array_equal(_e46["B"], [[1, 2], [3, 4]])
          and _e46["C"].data[1][1][0, 0] == 4)
    _j46 = os.path.join(_d46, "m.json")
    with open(_j46, "w", encoding="utf-8") as _f46:
        _f46.write("[[1, 2], [3, null]]")
    _e46 = _env33(f"A = readmatrix('{_j46}');")
    check("readmatrix numeric JSON, null is NaN",
          _e46["A"][0, 1] == 2 and np.isnan(_e46["A"][1, 1]))
_e46 = _env33("s = jsonencode(struct('a', [1 2], 'b', 'x'));"
              " t = jsonencode([1;2]); u = jsonencode({1, 'a'});"
              " p = jsonencode(struct('a', 1), 'PrettyPrint', true);"
              " n = jsonencode([1 nan inf]);")
check("jsonencode struct/column/cell/pretty/NaN-null",
      _e46["s"] == '{"a":[1.0,2.0],"b":"x"}'
      and _e46["t"] == "[[1.0],[2.0]]"
      and _e46["u"] == '[1.0,"a"]'
      and "\n" in _e46["p"]
      and _e46["n"] == "[1.0,null,null]")
_e46 = _env33("v = jsondecode('[1, null, 3]');"
              " m = jsondecode('[[1,2],[3,4]]');"
              " s = jsondecode('{\"a\": 1, \"b-c\": [true, false]}');"
              " c = jsondecode('[1, \"x\"]');"
              " a = jsondecode('[{\"x\":1},{\"x\":2}]');")
check("jsondecode matrix/struct/cell/struct-array shapes",
      np.isnan(_e46["v"][0, 1]) and _e46["v"][0, 2] == 3
      and np.array_equal(_e46["m"], [[1, 2], [3, 4]])
      and _e46["s"].fields == ["a", "b_c"]
      and _e46["s"].data[0][0]["b_c"].dtype == bool
      and _e46["c"].data[0][1] == "x"
      and _e46["a"].shape == (1, 2)
      and _e46["a"].data[0][1]["x"][0, 0] == 2)
check("json roundtrip and arity/help",
      val("s = jsonencode([1 2;3 4]); v = jsondecode(s);", "v")
      .tolist() == [[1.0, 2.0], [3.0, 4.0]]
      and val("n = nargout(@jsondecode);", "n")[0, 0] == 1
      and "writematrix(A" in val("s = help('writematrix');", "s")
      and "jsonencode" in builtin_help())
for _bad46 in ("writematrix([1 inf], 'x.xlsx');",
               "writecell([1 2], 'x.xlsx');",
               "readcell('nope.xlsx');",
               "s = jsonencode(@(x) x);",
               "v = jsondecode('{bad');",
               "writematrix([1 2], 'x.docx');"):
    try:
        run_source(_bad46)
        check(f"bad excel/json call rejected: {_bad46}", False)
    except (EvalError, ParseError):
        check(f"bad excel/json call rejected: {_bad46}", True)


# --- phase 47: file handles, paths, serial dates, run/eval
with tempfile.TemporaryDirectory() as _d47:
    _f47 = os.path.join(_d47, "a.txt")
    _sc47 = os.path.join(_d47, "script.m")
    with open(_sc47, "w", encoding="utf-8") as _fh47:
        _fh47.write("zz = 41;\n")
    _e47 = _env33(
        f"fid = fopen('{_f47}', 'w');"
        " fprintf(fid, 'x=%d\\n', 7); fwrite(fid, 'hi');"
        " st = fclose(fid);"
        f" fid = fopen('{_f47}', 'r');"
        " l1 = fgetl(fid); l2 = fgets(fid); e = feof(fid);"
        " frewind(fid); t = fread(fid, 3, 'char'); pos = ftell(fid);"
        " fseek(fid, 0, 'bof'); bytes = fread(fid); fclose(fid);"
        f" run('{_sc47}'); zz = zz + 1; y = eval('zz * 2');"
        " eval('w = 5;');"
        f" [bad, msg] = fopen('{_d47}/no/x.txt', 'r');")
    check("fopen/fprintf/fwrite/fgetl/feof/fread/run/eval",
          _e47["st"][0, 0] == 0 and _e47["l1"] == "x=7"
          and _e47["l2"] == "hi" and bool(_e47["e"][0, 0])
          and _e47["t"] == "x=7" and _e47["pos"][0, 0] == 3
          and _e47["bytes"].ravel().tolist()
              == [float(b) for b in b"x=7\nhi"]
          and _e47["zz"][0, 0] == 42 and _e47["y"][0, 0] == 84
          and _e47["w"][0, 0] == 5
          and _e47["bad"][0, 0] == -1 and _e47["msg"] != "")
    _cwd47 = os.getcwd()
    try:
        _e47 = _env33(
            f"old = cd('{_d47}'); here = pwd;"
            " [st, msg] = mkdir('sub/inner');"
            " fid = fopen('sub/inner/n.txt', 'w');"
            " fwrite(fid, [1.5 2.5], 'double'); fclose(fid);"
            " fid = fopen('sub/inner/n.txt', 'r');"
            " vals = fread(fid, 'double'); fclose(fid);"
            " listing = dir('sub/inner'); names = ls('sub/inner');"
            " ex1 = exist('n.txt', 'file');"
            " ex2 = exist('sub', 'dir');"
            " ex3 = exist('sqrt', 'builtin');"
            " delete('sub/inner/n.txt');"
            " [st2, msg2] = rmdir('sub', 's');"
            f" cd('{_cwd47}');")
    finally:
        os.chdir(_cwd47)
    check("cd/pwd/mkdir/dir/ls/exist/delete/rmdir, double fread",
          _e47["here"] == _d47 and _e47["old"] == _cwd47
          and _e47["st"][0, 0] == 1 and _e47["st2"][0, 0] == 1
          and _e47["vals"].ravel().tolist() == [1.5, 2.5]
          and "n.txt" in [d["name"]
                          for d in _e47["listing"].data[0]]
          and _e47["names"].data[0] == ["n.txt"]
          and _e47["ex1"][0, 0] == 0  # n.txt is in sub/inner, not cwd
          and _e47["ex2"][0, 0] == 7 and _e47["ex3"][0, 0] == 5
          and not os.path.exists(os.path.join(_d47, "sub")))
_e47 = _env33("[folder, name, ext] = fileparts('a/b.txt');"
              " p = fullfile('a', 'b', 'c.txt');"
              " tn = tempname; td = tempdir; fs = filesep;"
              " home = getenv('HOME'); missing = getenv('NOPE_XYZ_47');")
check("fileparts/fullfile/tempname/getenv",
      _e47["folder"] == "a" and _e47["name"] == "b"
      and _e47["ext"] == ".txt"
      and _e47["p"] == os.path.join("a", "b", "c.txt")
      and not os.path.exists(_e47["tn"])
      and os.path.isdir(_e47["td"]) and _e47["fs"] == os.sep
      and _e47["missing"] == "")
_e47 = _env33("n = datenum(2000, 1, 1);"
              " s = datestr(n, 'yyyy-mm-dd');"
              " s2 = datestr(datenum('01-Jan-2026'));"
              " v = datevec(datenum(2026, 12, 22, 1, 30, 15));"
              " back = datenum(v);"
              " c = clock; d = date; t = now; pause(0);")
check("datenum/datestr/datevec/clock/date/now/pause",
      _e47["n"][0, 0] == 730486 and _e47["s"] == "2000-01-01"
      and _e47["s2"] == "01-Jan-2026 00:00:00"
      and _e47["v"].ravel().tolist()
          == [2026, 12, 22, 1, 30, 15]
      and abs(_e47["back"][0, 0]
              - val("n = datenum(2026,12,22,1,30,15);", "n")[0, 0])
          < 1e-9
      and _e47["c"].shape == (1, 6) and len(_e47["d"]) == 11
      and _e47["t"][0, 0] > 730486)
check("file/time arity and help",
      val("n = nargout(@fopen);", "n")[0, 0] == 2
      and "datenum(2000,1,1)" in val("s = help('datenum');", "s")
      and "fgetl" in builtin_help())
for _bad47 in ("l = fgetl(99);",
               "fid = fopen('x.txt', 'q');",
               "cd('/no/such/folder/xyz');",
               "n = datenum('not a date');",
               "pause(-1);",
               "run('no_such_script_xyz.m');"):
    try:
        run_source(_bad47)
        check(f"bad file/time call rejected: {_bad47}", False)
    except (EvalError, ParseError):
        check(f"bad file/time call rejected: {_bad47}", True)

# --- phase 48: profiler, timeit, coverage report
_e48 = _env33(
    "function y = sq48(x)\n y = x * x;\nend\n"
    "function y = sumsq48(a, b)\n y = sq48(a) + sq48(b);\nend\n"
    "profile on\n"
    "r = sumsq48(3, 4); s = sqrt(9); f = @(x) x + 1; g = f(1);\n"
    "profile off\n"
    "p = profile('info'); st = profile('status');")
_t48 = {d["FunctionName"]: d
        for d in _e48["p"].data[0][0]["FunctionTable"].data[0]}
check("profile counts user/builtin/anonymous calls, self <= total",
      _e48["r"][0, 0] == 25
      and _t48["sq48"]["NumCalls"][0, 0] == 2
      and _t48["sumsq48"]["NumCalls"][0, 0] == 1
      and _t48["sqrt"]["NumCalls"][0, 0] == 1
      and _t48["@"]["NumCalls"][0, 0] == 1
      and "profile" not in _t48
      and all(d["SelfTime"][0, 0] <= d["TotalTime"][0, 0] + 1e-12
              for d in _t48.values())
      and _t48["sumsq48"]["TotalTime"][0, 0]
      >= _t48["sq48"]["TotalTime"][0, 0] - 1e-9
      and _e48["st"].data[0][0]["ProfilerStatus"] == "off")
check("profile viewer/status/clear and command syntax hold/grid",
      "sq48" in run_source(
          "function y = sq48(x)\n y = x;\nend\nprofile on\n"
          "a = sq48(1);\nprofile off\nprofile viewer").output[0]
      and "off" in run_source("profile").output[0]
      and run_source(
          "profile on\na = sqrt(4);\nprofile clear\n"
          "p = profile('info');\nn = length(p.FunctionTable);"
      ).env["n"][0, 0] == 0
      and run_source("hold on\ngrid on\nhold off").output == [])
check("profile off records nothing; timeit measures a handle",
      run_source("a = sqrt(4);\np = profile('info');\n"
                 "n = length(p.FunctionTable);").env["n"][0, 0] == 0
      and 0 <= val("t = timeit(@() sqrt(2), 20);", "t")[0, 0] < 1
      and 0 <= val("t = timeit(@() sqrt(2));", "t")[0, 0] < 1)
for _bad48 in ("profile('bogus');", "profile(3);",
               "t = timeit(3);", "t = timeit(@() 1, 0);",
               "t = timeit(@(x) x, 5);"):
    try:
        run_source(_bad48)
        check(f"bad profile/timeit rejected: {_bad48}", False)
    except EvalError:
        check(f"bad profile/timeit rejected: {_bad48}", True)
import coverage_report as _cov48
with tempfile.TemporaryDirectory() as _d48:
    _mod48 = os.path.join(_d48, "mod48.py")
    with open(_mod48, "w", encoding="utf-8") as _f48:
        _f48.write("def used(x):\n    return x + 1\n\n"
                   "def unused(x):\n    return x - 1\n")
    def _run48():
        _ns48 = {"__name__": "mod48"}
        exec(compile(open(_mod48).read(), _mod48, "exec"), _ns48)
        assert _ns48["used"](1) == 2
    _stats48 = _cov48.measure([_mod48], _run48)
    _s48 = list(_stats48.values())[0]
    # def lines run at import; only the unused body line is missing
    check("coverage measure: exact lines on a known module",
          _s48["missing"] == [5]
          and abs(_s48["percent"] - 75.0) < 1e-9
          and _cov48.compress_ranges([1, 2, 3, 7, 9, 10])
          == "1-3, 7, 9-10"
          and _cov48.compress_ranges([]) == "—")
    _test48 = os.path.join(_d48, "test48.py")
    with open(_test48, "w", encoding="utf-8") as _f48:
        _f48.write("import mod48\nassert mod48.used(1) == 2\n")
    _out48 = os.path.join(_d48, "COV.md")
    with contextlib.redirect_stdout(io.StringIO()):
        _rc48 = _cov48.main(["--target", _mod48, "--test", _test48,
                             "--out", _out48])
    check("coverage CLI writes a Persian report, rejects missing file",
          _rc48 == 0 and "گزارش پوشش تست" in open(
              _out48, encoding="utf-8").read()
          and _cov48.main(["--target", _mod48 + ".nope",
                           "--test", _test48,
                           "--out", _out48]) == 2)

# --- phase 49: packaging and the taraz command
import subprocess as _sp49
import tomllib as _toml49
from mr import VERSION as _VERSION49
def _cli49(argv):
    _o, _e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(_o), \
            contextlib.redirect_stderr(_e):
        _rc = main(argv)
    return _rc, _o.getvalue(), _e.getvalue()
check("cli --help/--version/-e/-batch and exit codes",
      _cli49(["taraz", "--help"])[0] == 0
      and "taraz -e" in _cli49(["taraz", "--help"])[1]
      and _cli49(["taraz", "--version"])
      == (0, f"taraz {_VERSION49}\n", "")
      and _cli49(["taraz", "-e", "disp(1+2)"]) == (0, "3\n", "")
      and _cli49(["taraz", "-batch", "disp(eoq(10000,50,2))"])[1]
      .strip() == "707.107"
      and _cli49(["taraz", "-e", "x = ;"])[0] == 1
      and _cli49(["taraz", "--bogus"])[0] == 2
      and _cli49(["taraz", "-e"])[0] == 2
      and _cli49(["taraz", "no_such_file_xyz.m"])[0] == 1)
check("version builtin returns and prints the version",
      val("v = version;", "v") == _VERSION49
      and run_source("version").output == [f"تراز {_VERSION49}"])
_here49 = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_here49, "pyproject.toml"), "rb") as _f49:
    _proj49 = _toml49.load(_f49)
check("pyproject: taraz script, version in sync, deps numpy/scipy",
      _proj49["project"]["name"] == "taraz-ie"  # step14: plain taraz taken on PyPI
      and _proj49["project"]["version"] == _VERSION49
      and _proj49["project"]["scripts"]["taraz"] == "mr:console_main"
      and set(_proj49["project"]["dependencies"])
      == {"numpy", "scipy"})
_r49 = _sp49.run([os.path.join(_here49, "taraz"), "--version"],
                 capture_output=True, text=True, timeout=60)
check("./taraz launcher is executable and runs",
      os.access(os.path.join(_here49, "taraz"), os.X_OK)
      and _r49.returncode == 0
      and _r49.stdout.strip() == f"taraz {_VERSION49}"
      and os.access(os.path.join(_here49, "install.sh"), os.X_OK))

# --- phase 50: Persian docs with runnable course examples
import re as _re50
_doc50 = open(os.path.join(_here49, "DOCS-fa.md"),
              encoding="utf-8").read()
_blocks50 = _re50.findall(r"```taraz\n(.*?)```", _doc50, _re50.S)
check("DOCS-fa.md: every taraz example block runs",
      len(_blocks50) >= 14
      and all(run_source(_b50) is not None for _b50 in _blocks50))
check("DOCS-fa.md: index names every builtin, README links it",
      all(f"`{_n50}`" in _doc50 for _n50 in BUILTINS)
      and "DOCS-fa.md" in open(os.path.join(_here49, "README.md"),
                               encoding="utf-8").read()
      and all(_w50 in _doc50 for _w50 in
              ("کنترل موجودی", "نظریهٔ صف", "مدیریت پروژه",
               "برنامه‌ریزی تولید", "زمان‌بندی", "کنترل کیفیت",
               "پیش‌بینی تقاضا", "قابلیت اطمینان", "تصمیم‌گیری")))


# --- phase 51: descriptive statistics
# [2 4 4 4 5 5 7 9]: mean 5, ss 32 -> var(pop) 4, std(pop) 2,
# var(sample) 32/7, std(sample) sqrt(32/7)
check("std/var sample and population, var mean output",
      abs(val("s = std([2 4 4 4 5 5 7 9]);", "s")[0, 0]
          - np.sqrt(32 / 7)) < 1e-12
      and val("s = std([2 4 4 4 5 5 7 9], 1);", "s")[0, 0] == 2
      and np.allclose(val("[v, m] = var([1 2; 3 4]);", "v"), [[2, 2]])
      and np.allclose(val("[v, m] = var([1 2; 3 4]);", "m"), [[2, 3]])
      and val("v = var(7);", "v")[0, 0] == 0
      and abs(val("s = std([1 2; 3 4], 0, 'all');", "s")[0, 0]
              - np.sqrt(5 / 3)) < 1e-12
      and np.allclose(val("s = std([1 2; 3 10], 0, 2);", "s"),
                      [[np.sqrt(0.5)], [np.sqrt(24.5)]]))
check("median/mode column-wise, dim, tie smallest, frequency",
      np.allclose(val("m = median([1 2; 3 10]);", "m"), [[2, 6]])
      and np.allclose(val("m = median([1 2; 3 10], 2);", "m"),
                      [[1.5], [6.5]])
      and val("m = median([3 1 4 1 5]);", "m")[0, 0] == 3
      and np.allclose(val("[m, f] = mode([2 1 2 1 3]);", "m"), [[1]])
      and np.allclose(val("[m, f] = mode([2 1 2 1 3]);", "f"), [[2]])
      and np.allclose(val("[m, f] = mode([1 2; 1 3; 2 3]);", "m"),
                      [[1, 3]])
      and np.allclose(val("[m, f] = mode([1 2; 1 3; 2 3]);", "f"),
                      [[2, 2]]))
check("prctile/quantile/iqr linear interpolation, p vector shapes",
      np.allclose(val("y = prctile([1 2 3 4], [25 50 75]);", "y"),
                  [[1.75, 2.5, 3.25]])
      and np.allclose(val("y = quantile([1 2 3 4], 0.75);", "y"),
                      [[3.25]])
      and np.allclose(
          val("y = prctile([1 5; 2 6; 3 7; 4 8], [25 75]);", "y"),
          [[1.75, 5.75], [3.25, 7.25]])
      and np.allclose(
          val("y = prctile([1 2 3; 4 5 6], [25 75], 2);", "y"),
          [[1.5, 2.5], [4.5, 5.5]])
      and val("r = iqr([1 2 3 4]);", "r")[0, 0] == 1.5
      and val("y = prctile([5 1 9], 0);", "y")[0, 0] == 1
      and val("y = prctile([5 1 9], 100);", "y")[0, 0] == 9)
# [1 1 1 2 10]: mean 3, m2 12.4, m3 63.6 -> g = 63.6/12.4^1.5;
# flag 0 multiplies by sqrt(5*4)/3. [1..5]: m2 2, m4 6.8, k 1.7,
# flag 0 -> 1.8 (excess -1.2).
check("skewness/kurtosis default flag and bias correction",
      abs(val("y = skewness([1 1 1 2 10]);", "y")[0, 0]
          - 63.6 / 12.4 ** 1.5) < 1e-12
      and abs(val("y = skewness([1 1 1 2 10], 0);", "y")[0, 0]
              - 63.6 / 12.4 ** 1.5 * np.sqrt(20) / 3) < 1e-12
      and abs(val("y = kurtosis([1 2 3 4 5]);", "y")[0, 0] - 1.7) < 1e-12
      and abs(val("y = kurtosis([1 2 3 4 5], 0);", "y")[0, 0]
              - 1.8) < 1e-12
      and val("y = skewness([1 2 3 4 5]);", "y")[0, 0] == 0)
check("omitnan, NaN propagation, ND dim, complex var",
      abs(val("s = std([1 nan 3], 0, 'omitnan');", "s")[0, 0]
          - np.sqrt(2)) < 1e-12
      and np.isnan(val("s = std([1 nan 3]);", "s")[0, 0])
      and val("m = median([1 nan 3], 'omitnan');", "m")[0, 0] == 2
      and np.allclose(val(
          "A = zeros(2, 2, 3); A(:, :, 2) = 2; A(:, :, 3) = 4;"
          "m = median(A, 3);", "m"), [[2, 2], [2, 2]])
      and abs(val("v = var([1+1i, 3+1i], 1);", "v")[0, 0] - 1) < 1e-12)
for _bad51 in ("s = std([1 2], 2);", "y = prctile([1 2], 101);",
               "y = quantile([1 2], -0.1);", "m = median([1 2], 0);",
               "y = skewness([1 2], 3);", "s = std('abc');"):
    try:
        run_source(_bad51)
        check(f"bad descriptive rejected: {_bad51}", False)
    except EvalError:
        check(f"bad descriptive rejected: {_bad51}", True)

# --- phase 52: covariance and correlation
# columns [1;3;5] and [2;4;6]: each var 4, cov 4; population 8/3.
# cov([1 2 3],[2 4 5]): var x 1, cov 1.5, var y 7/3.
check("cov matrix, vector, pair, population and weighted",
      np.allclose(val("C = cov([1 2; 3 4; 5 6]);", "C"),
                  [[4, 4], [4, 4]])
      and val("C = cov([1 2 3]);", "C")[0, 0] == 1
      and np.allclose(val("C = cov([1 2 3], [2 4 5]);", "C"),
                      [[1, 1.5], [1.5, 7 / 3]])
      and np.allclose(val("C = cov([1 2; 3 4; 5 6], 1);", "C"),
                      [[8 / 3, 8 / 3], [8 / 3, 8 / 3]])
      and np.allclose(
          val("C = cov([1 10; 2 20; 3 30], [1 1 2]);", "C"),
          [[0.6875, 6.875], [6.875, 68.75]])
      and np.allclose(
          val("C = cov([1 2; nan 4; 5 6], 'omitrows');", "C"),
          [[8, 8], [8, 8]])
      and np.isnan(val("C = cov([1 nan; 3 4]);", "C")[0, 1]))
# x=[1 2 3 4], y=[2 4 5 8]: sxy 9.5, sxx 5, syy 18.75,
# r = 9.5/sqrt(93.75); t = r*sqrt(2/(1-r^2)), df 2 -> p known
# from the t2 closed form 1 - t/sqrt(t^2+2).
_r52 = 9.5 / np.sqrt(93.75)
_t52 = _r52 * np.sqrt(2 / (1 - _r52 ** 2))
check("corrcoef R/P/Fisher bounds and Rows handling",
      abs(val("[R, P] = corrcoef([1 2; 2 4; 3 5; 4 8]);", "R")[0, 1]
          - _r52) < 1e-12
      and abs(val("[R, P] = corrcoef([1 2; 2 4; 3 5; 4 8]);", "P")[0, 1]
              - (1 - _t52 / np.sqrt(_t52 ** 2 + 2))) < 1e-12
      and val("[R, P, RL, RU] = corrcoef([1 2; 2 4; 3 5; 4 8]);",
              "RL")[0, 1] < _r52
      < val("[R, P, RL, RU] = corrcoef([1 2; 2 4; 3 5; 4 8]);",
            "RU")[0, 1]
      and np.allclose(val("R = corrcoef([1 2 3], [2 4 6]);", "R"),
                      [[1, 1], [1, 1]])
      and np.allclose(val(
          "R = corrcoef([1 nan; 2 4; 3 6], 'Rows', 'complete');", "R"),
          [[1, 1], [1, 1]])
      and np.isnan(val("R = corrcoef([1 nan; 2 4; 3 6]);", "R")[0, 1])
      and np.isnan(val("R = corrcoef([1 5; 1 6; 1 7]);", "R")[0, 1]))
# [1 2 3 4] vs [1 3 2 4]: r = 4/5, df 2, t = 0.8*sqrt(2/0.36),
# p = 1 - t/sqrt(t^2+2) = 0.2 exactly. Kendall: 5 concordant,
# 1 discordant, tau = 4/6.
check("corr Pearson/Spearman/Kendall with p-values",
      abs(val("[r, p] = corr([1 2 3 4], [1 3 2 4]);", "r")[0, 0]
          - 0.8) < 1e-12
      and abs(val("[r, p] = corr([1 2 3 4], [1 3 2 4]);", "p")[0, 0]
              - 0.2) < 1e-12
      and abs(val("[r, p] = corr([1 2 3 4], [10 20 15 40],"
                  " 'Type', 'Spearman');", "r")[0, 0] - 0.8) < 1e-12
      and abs(val("[r, p] = corr([1 2 3 4], [1 3 2 4],"
                  " 'Type', 'Kendall');", "r")[0, 0] - 2 / 3) < 1e-12
      and 0 < val("[r, p] = corr([1 2 3 4], [1 3 2 4],"
                  " 'Type', 'Kendall');", "p")[0, 0] < 1
      and abs(val("[r, p] = corr([1 2 3 4], [1 3 2 4],"
                  " 'Tail', 'right');", "p")[0, 0] - 0.1) < 1e-12)
for _bad52 in ("C = cov([1 2], [1 2 3]);",
               "R = corrcoef([1 2; 3 4], 'Rows', 'bogus');",
               "[r, p] = corr([1 2], [1 2 3]);",
               "[r, p] = corr([1 2], [1 2], 'Type', 'bogus');"):
    try:
        run_source(_bad52)
        check(f"bad cov/corr rejected: {_bad52}", False)
    except EvalError:
        check(f"bad cov/corr rejected: {_bad52}", True)

# --- phase 53: binomial / geometric / hypergeometric
# binopdf(2,4,.5)=6/16; binocdf(5,10,.5)=638/1024; binoinv(.95)=8
# (cdf(7)=0.9453, cdf(8)=0.9893). geopdf(2,.25)=.75^2*.25;
# geocdf=1-.75^3; geoinv(.9,.25)=8 (cdf(7)=0.8999<0.9).
# hygepdf(2,20,5,4)=C(5,2)C(15,2)/C(20,4)=1050/4845;
# hygecdf(1)=(1365+2275)/4845; hygeinv(.9)=2.
check("binomial pdf/cdf/inv hand values and edges",
      abs(val("y = binopdf(2, 4, 0.5);", "y")[0, 0] - 0.375) < 1e-12
      and abs(val("y = binocdf(5, 10, 0.5);", "y")[0, 0]
              - 638 / 1024) < 1e-12
      and val("k = binoinv(0.95, 10, 0.5);", "k")[0, 0] == 8
      and val("k = binoinv(0, 10, 0.5);", "k")[0, 0] == 0
      and val("k = binoinv(1, 10, 0.5);", "k")[0, 0] == 10
      and np.allclose(val("y = binopdf([0 1 2 3], 2, 0.5);", "y"),
                      [[0.25, 0.5, 0.25, 0]])
      and val("y = binocdf(-1, 10, 0.5);", "y")[0, 0] == 0
      and val("y = binopdf(0, 5, 0);", "y")[0, 0] == 1)
check("geometric pdf/cdf/inv hand values",
      abs(val("y = geopdf(2, 0.25);", "y")[0, 0] - 0.140625) < 1e-12
      and abs(val("y = geocdf(2, 0.25);", "y")[0, 0]
              - (1 - 0.75 ** 3)) < 1e-12
      and val("k = geoinv(0.9, 0.25);", "k")[0, 0] == 8
      and val("k = geoinv(0.5, 1);", "k")[0, 0] == 0
      and val("y = geopdf(-1, 0.25);", "y")[0, 0] == 0)
check("hypergeometric pdf/cdf/inv hand values, support bounds",
      abs(val("y = hygepdf(2, 20, 5, 4);", "y")[0, 0]
          - 1050 / 4845) < 1e-12
      and abs(val("y = hygecdf(1, 20, 5, 4);", "y")[0, 0]
              - 3640 / 4845) < 1e-12
      and val("k = hygeinv(0.9, 20, 5, 4);", "k")[0, 0] == 2
      and val("y = hygepdf(5, 20, 5, 4);", "y")[0, 0] == 0
      and abs(val("y = sum(hygepdf(0:4, 20, 5, 4));", "y")[0, 0]
              - 1) < 1e-12)
check("discrete rnd reproducible under rng seed, in support",
      np.array_equal(val("rng(3); X = binornd(10, 0.5, 1, 5);", "X"),
                     val("rng(3); X = binornd(10, 0.5, 1, 5);", "X"))
      and np.all((val("rng(3); X = binornd(10, 0.5, 1, 50);", "X")
                  >= 0)
                 & (val("rng(3); X = binornd(10, 0.5, 1, 50);", "X")
                    <= 10))
      and np.all(val("rng(3); X = geornd(0.25, 1, 50);", "X") >= 0)
      and np.all(val("rng(3); X = hygernd(20, 5, 4, 1, 50);", "X")
                 <= 4))
for _bad53 in ("y = binopdf(1, 4, 1.5);", "y = binopdf(1, -4, 0.5);",
               "y = geopdf(1, 0);", "y = hygepdf(1, 20, 25, 4);",
               "y = hygepdf(1, 20, 5, 24);", "k = binoinv(1.5, 10, 0.5);"):
    try:
        run_source(_bad53)
        check(f"bad discrete dist rejected: {_bad53}", False)
    except EvalError:
        check(f"bad discrete dist rejected: {_bad53}", True)

# --- phase 54: beta / gamma / lognormal / Weibull
# betapdf(.5,2,2)=6*.25=1.5; gampdf(1,2,1)=e^-1 (Gamma(2)=1);
# gamcdf(1,1,1)=1-e^-1 (exponential); lognpdf(1)=1/sqrt(2*pi);
# wblcdf(a,a,b)=1-e^-1 for any b; wblinv(1-e^-1,2,1)=2.
check("beta pdf/cdf/inv hand values and endpoints",
      abs(val("y = betapdf(0.5, 2, 2);", "y")[0, 0] - 1.5) < 1e-12
      and abs(val("y = betacdf(0.5, 2, 2);", "y")[0, 0] - 0.5) < 1e-12
      and abs(val("x = betainv(0.5, 2, 2);", "x")[0, 0] - 0.5) < 1e-12
      and val("y = betapdf(0, 2, 2);", "y")[0, 0] == 0
      and abs(val("y = betapdf(0, 1, 3);", "y")[0, 0] - 3) < 1e-12
      and np.isinf(val("y = betapdf(0, 0.5, 2);", "y")[0, 0])
      and val("y = betacdf(-1, 2, 2);", "y")[0, 0] == 0
      and val("y = betacdf(2, 2, 2);", "y")[0, 0] == 1
      and abs(val("y = betacdf(betainv(0.9, 2, 5), 2, 5);", "y")[0, 0]
              - 0.9) < 1e-10)
check("gamma pdf/cdf/inv hand values",
      abs(val("y = gampdf(1, 2, 1);", "y")[0, 0] - np.exp(-1)) < 1e-12
      and abs(val("y = gamcdf(1, 1, 1);", "y")[0, 0]
              - (1 - np.exp(-1))) < 1e-12
      and abs(val("x = gaminv(1 - exp(-1), 1, 2);", "x")[0, 0] - 2)
      < 1e-10
      and val("y = gampdf(0, 1, 2);", "y")[0, 0] == 0.5
      and val("y = gampdf(-1, 2, 1);", "y")[0, 0] == 0
      and abs(val("y = gamcdf(gaminv(0.95, 2, 3), 2, 3);", "y")[0, 0]
              - 0.95) < 1e-10)
check("lognormal pdf/cdf/inv hand values and defaults",
      abs(val("y = lognpdf(1);", "y")[0, 0]
          - 1 / np.sqrt(2 * np.pi)) < 1e-12
      and abs(val("y = logncdf(1);", "y")[0, 0] - 0.5) < 1e-12
      and abs(val("x = logninv(0.5, 2, 0.5);", "x")[0, 0] - np.exp(2))
      < 1e-12
      and val("y = lognpdf(0);", "y")[0, 0] == 0
      and val("y = logncdf(-1);", "y")[0, 0] == 0)
check("weibull pdf/cdf/inv hand values",
      abs(val("y = wblpdf(1, 1, 1);", "y")[0, 0] - np.exp(-1)) < 1e-12
      and abs(val("y = wblcdf(2, 2, 3);", "y")[0, 0]
              - (1 - np.exp(-1))) < 1e-12
      and abs(val("x = wblinv(1 - exp(-1), 2, 1);", "x")[0, 0] - 2)
      < 1e-12
      and val("y = wblpdf(0, 2, 1);", "y")[0, 0] == 0.5
      and val("y = wblcdf(-1, 2, 1);", "y")[0, 0] == 0)
check("continuous rnd reproducible under rng seed, in support",
      np.array_equal(val("rng(3); X = betarnd(2, 5, 1, 5);", "X"),
                     val("rng(3); X = betarnd(2, 5, 1, 5);", "X"))
      and np.all((val("rng(3); X = betarnd(2, 5, 1, 50);", "X") >= 0)
                 & (val("rng(3); X = betarnd(2, 5, 1, 50);", "X") <= 1))
      and np.all(val("rng(3); X = gamrnd(2, 3, 1, 50);", "X") > 0)
      and np.all(val("rng(3); X = lognrnd(0, 0.5, 1, 50);", "X") > 0)
      and np.all(val("rng(3); X = wblrnd(2, 1.5, 1, 50);", "X") > 0)
      and val("rng(3); X = gamrnd([2 3], 1);", "X").shape == (1, 2))
for _bad54 in ("y = betapdf(0.5, 0, 2);", "y = gampdf(1, 2, -1);",
               "y = lognpdf(1, 0, 0);", "y = wblpdf(1, -2, 1);",
               "x = betainv(1.5, 2, 2);", "X = wblrnd(2, 0, 1, 3);"):
    try:
        run_source(_bad54)
        check(f"bad continuous dist rejected: {_bad54}", False)
    except EvalError:
        check(f"bad continuous dist rejected: {_bad54}", True)


# --- phase 55: nonparametric tests
# signrank([1..5]): W+ = 15 of 15, exact two-sided p = 2/32.
# signrank([1, -2, 3]): W+ = 1+3 = 4, sums over 8 signings give
# P(W>=4) = 3/8. ranksum([1 2 3],[4 5 6]): R = 6, the smallest of
# C(6,3) = 20 choices, p = 2/20. kruskalwallis columns [1 2 3] and
# [4 5 6]: rank sums 6 and 15, H = 27/7, df 1.
import math as _math55
check("signrank exact p, W+, tails, paired and zero dropped",
      abs(val("[p, h] = signrank([1 2 3 4 5]);", "p")[0, 0]
          - 2 / 32) < 1e-12
      and not val("[p, h] = signrank([1 2 3 4 5]);", "h")[0, 0]
      and abs(val("[p, h] = signrank([1 2 3 4 5], 0, 'Tail', 'right');",
                  "p")[0, 0] - 1 / 32) < 1e-12
      and abs(val("[p, h] = signrank([1, -2, 3]);", "p")[0, 0]
              - 0.75) < 1e-12
      and val("[p, h, s] = signrank([1, -2, 3]);", "s").data[0][0][
          "signedrank"][0, 0] == 4
      and abs(val("[p, h] = signrank([2 3 4], [1 1 1]);", "p")[0, 0]
              - 2 / 8) < 1e-12
      and abs(val("[p, h] = signrank([0 1 2 3]);", "p")[0, 0]
              - 2 / 8) < 1e-12
      and val("[p, h, s] = signrank(1:20, 0, 'Method', 'approximate');",
              "s").data[0][0]["method"] == "approximate"
      and val("[p, h] = signrank(1:20);", "p")[0, 0] < 0.001)
check("ranksum exact p, R, tails and ties",
      abs(val("[p, h] = ranksum([1 2 3], [4 5 6]);", "p")[0, 0]
          - 0.1) < 1e-12
      and abs(val("[p, h] = ranksum([1 2 3], [4 5 6], 'Tail', 'left');",
                  "p")[0, 0] - 0.05) < 1e-12
      and val("[p, h, s] = ranksum([4 5 6], [1 2 3]);", "s").data[0][0][
          "ranksum"][0, 0] == 15
      and abs(val("[p, h] = ranksum([1 2], [2 3]);", "p")[0, 0]
              - 2 / 3) < 1e-12
      and val("[p, h] = ranksum(1:20, 21:40, 'Method', 'approximate');",
              "p")[0, 0] < 0.001)
check("kruskalwallis H, p, table and stats, vector+group form",
      abs(val("[p, t, s] = kruskalwallis([1 4; 2 5; 3 6]);", "p")[0, 0]
          - _math55.erfc(_math55.sqrt(27 / 14))) < 1e-12
      and np.allclose(
          val("[p, t, s] = kruskalwallis([1 4; 2 5; 3 6]);", "s")
          .data[0][0]["meanranks"], [[2, 5]])
      and abs(val("[p, t] = kruskalwallis([1 4; 2 5; 3 6]);", "t")
              .data[1][4][0, 0] - 27 / 7) < 1e-12
      and abs(val("[p, t] = kruskalwallis([1 2 3 4 5 6],"
                  " [1 1 1 2 2 2]);", "p")[0, 0]
              - _math55.erfc(_math55.sqrt(27 / 14))) < 1e-12
      and val("[p, t] = kruskalwallis([1 10 20; 2 11 21; 3 12 22]);",
              "p")[0, 0] < 0.05)
for _bad55 in ("[p, h] = signrank([0 0 0]);",
               "[p, h] = signrank([1 2], [1 2 3]);",
               "[p, h] = ranksum([], [1 2]);",
               "[p, h] = ranksum([1 2], [3 4], 'Method', 'bogus');",
               "[p, t] = kruskalwallis([1 2 3]);",
               "[p, t] = kruskalwallis([1 2 3], [1 1]);"):
    try:
        run_source(_bad55)
        check(f"bad nonparametric rejected: {_bad55}", False)
    except EvalError:
        check(f"bad nonparametric rejected: {_bad55}", True)


# --- phase 56: fitdist and qqplot
# [2 4 4 4 5 5 7 9]: mu 5, MLE sigma 2 (ss 32 / n 8),
# NLogL = 4*log(8*pi) + 32/8. exp([0 1 2]) lognormal: mu 1,
# sigma sqrt(2/3). Gamma MLE keeps a*b = sample mean exactly.
check("fitdist normal/exponential/poisson/uniform/lognormal MLE",
      np.allclose(val("pd = fitdist([2 4 4 4 5 5 7 9], 'Normal');",
                      "pd").data[0][0]["ParameterValues"], [[5, 2]])
      and abs(val("pd = fitdist([2 4 4 4 5 5 7 9], 'Normal');", "pd")
              .data[0][0]["NLogL"][0, 0]
              - (4 * np.log(8 * np.pi) + 4)) < 1e-10
      and val("pd = fitdist([1 2 3], 'Exponential');", "pd")
      .data[0][0]["ParameterValues"][0, 0] == 2
      and val("pd = fitdist([0 1 2 3], 'Poisson');", "pd")
      .data[0][0]["ParameterValues"][0, 0] == 1.5
      and np.allclose(val("pd = fitdist([2 5 9], 'Uniform');", "pd")
                      .data[0][0]["ParameterValues"], [[2, 9]])
      and np.allclose(
          val("pd = fitdist(exp([0 1 2]), 'Lognormal');", "pd")
          .data[0][0]["ParameterValues"],
          [[1, np.sqrt(2 / 3)]])
      and val("pd = fitdist([1 2 3], 'normal'); m = pd.Params.mu;",
              "m")[0, 0] == 2
      and val("pd = fitdist([1 2 3], 'Normal');"
              " n = pd.DistributionName;", "n") == "Normal")
check("fitdist gamma/beta/weibull recover seeded parameters",
      abs(val("rng(7); x = gamrnd(2, 3, 1, 2000);"
              " pd = fitdist(x, 'Gamma');", "pd")
          .data[0][0]["ParameterValues"][0, 0] - 2) < 0.2
      and abs(val("rng(7); x = gamrnd(2, 3, 1, 2000);"
                  " pd = fitdist(x, 'Gamma'); d = pd.Mean - mean(x);",
                  "d")[0, 0]) < 1e-9
      and abs(val("rng(7); x = betarnd(2, 5, 1, 2000);"
                  " pd = fitdist(x, 'Beta');", "pd")
              .data[0][0]["ParameterValues"][0, 0] - 2) < 0.25
      and abs(val("rng(7); x = betarnd(2, 5, 1, 2000);"
                  " pd = fitdist(x, 'Beta');", "pd")
              .data[0][0]["ParameterValues"][0, 1] - 5) < 0.6
      and val("rng(7); x = wblrnd(1200, 2, 1, 500);"
              " pd = fitdist(x, 'Weibull'); w = wblfit(x);"
              " d = max(abs(pd.ParameterValues - w));", "d")[0, 0]
      < 1e-9)
check("qqplot normal/two-sample/fitted quantiles and text figure",
      np.allclose(val("[q, y] = qqplot([3 1 2]);", "y"),
                  [[1], [2], [3]])
      and abs(val("[q, y] = qqplot([3 1 2]);", "q")[1, 0]) < 1e-12
      and abs(val("[q, y] = qqplot([3 1 2]);", "q")[0, 0]
              + val("[q, y] = qqplot([3 1 2]);", "q")[2, 0]) < 1e-12
      and np.allclose(val("[q, y] = qqplot([1 2 3], [10 20 30]);", "q"),
                      [[40 / 3], [20], [80 / 3]])
      and np.allclose(
          val("pd = fitdist([1 2 3], 'Exponential');"
              " [q, y] = qqplot([1 2 3], pd);", "q"),
          [[-2 * np.log(5 / 6)], [-2 * np.log(1 / 2)],
           [-2 * np.log(1 / 6)]])
      and any("QQ Plot" in line
              for line in run_source("qqplot([3 1 2 5 4]);").output))
for _bad56 in ("pd = fitdist([1, -1, 2], 'Gamma');",
               "pd = fitdist([1 2 3], 'Bogus');",
               "pd = fitdist([0.2 1.5], 'Beta');",
               "pd = fitdist([1 2 3], 'Poisson'); pd = fitdist([0.5 1], 'Poisson');",
               "[q, y] = qqplot([1]);",
               "pd = fitdist([5 5 5], 'Normal');"):
    try:
        run_source(_bad56)
        check(f"bad fitdist/qqplot rejected: {_bad56}", False)
    except EvalError:
        check(f"bad fitdist/qqplot rejected: {_bad56}", True)



# --- phase 57: string arrays with double quotes
from mr import StringArray as _SA57, TableArray as _TA58, \
    DateTimeArray as _DT59, DurationArray as _DU59
check("string literal is 1x1, char is 1xN, class/isstring",
      val('s = "abc"; z = size(s);', "z").tolist() == [[1, 1]]
      and val("s = 'abc'; z = size(s);", "z").tolist() == [[1, 3]]
      and val('c = class("abc");', "c") == "string"
      and val('b = isstring("abc");', "b")[0, 0]
      and not val('b = ischar("abc");', "b")[0, 0]
      and val('n = length("abc");', "n")[0, 0] == 1
      and val('n = strlength("abc");', "n")[0, 0] == 3)
check("string array concat, + and comparisons broadcast",
      val('s = ["a" "b"; "c" "d"]; z = size(s);', "z").tolist()
      == [[2, 2]]
      and val('s = ["a" "b"] + "!";', "s").data == [["a!", "b!"]]
      and val('s = "n=" + 3;', "s").data == [["n=3"]]
      and val('s = ["x" 1];', "s").data == [["x", "1"]]
      and val('b = ["a" "b"] == "a";', "b").tolist()
      == [[True, False]]
      and val('b = "b" > "a";', "b")[0, 0])
check("missing string: strings/ismissing/comparison/+",
      val("s = strings(2, 3); z = size(s);", "z").tolist()
      == [[2, 3]]
      and val("b = ismissing(missing);", "b")[0, 0]
      and not val('b = missing == "a";', "b")[0, 0]
      and val('b = missing ~= "a";', "b")[0, 0]
      and val('s = missing + "x"; b = ismissing(s);', "b")[0, 0]
      and "<missing>" in run_source("disp(missing)").output[0])
check("string() conversions and char/cellstr back",
      val("s = string([1 2.5]);", "s").data == [["1", "2.5"]]
      and val("s = string(true);", "s").data == [["true"]]
      and val("s = string({'a', 'b'});", "s").data == [["a", "b"]]
      and val('c = char("abc");', "c") == "abc"
      and val('c = cellstr(["a"; "b"]);', "c").data
      == [["a"], ["b"]]
      and val("s = string('abc');", "s").data == [["abc"]])
check("contains/startsWith/endsWith/count/erase/replace",
      val('b = contains("taraz", "raz");', "b")[0, 0]
      and val('b = contains("TARAZ", "raz", "IgnoreCase", true);',
              "b")[0, 0]
      and val('b = startsWith(["ab" "cd"], "a");', "b").tolist()
      == [[True, False]]
      and val('b = endsWith("taraz", "az");', "b")[0, 0]
      and val('n = count("aaa", "aa");', "n")[0, 0] == 1
      and val('s = erase("a-b-c", "-");', "s").data == [["abc"]]
      and val('s = replace("a-b", "-", "+");', "s").data
      == [["a+b"]])
check("split/join/strip/strlength element-wise",
      val('p = split("a b c");', "p").data == [["a"], ["b"], ["c"]]
      and val('p = split("a,b", ",");', "p").data == [["a"], ["b"]]
      and val('s = join(["a" "b"], "-");', "s").data == [["a-b"]]
      and val('s = join(["a"; "b"]);', "s").data == [["a b"]]
      and val('s = strip("  abc  ");', "s").data == [["abc"]]
      and val('n = strlength(["a" "abcd"]);', "n").tolist()
      == [[1, 4]])
check("string indexing, growth, deletion, sort/unique/reshape",
      val('s = ["a" "b"; "c" "d"]; x = s(2);', "x").data == [["c"]]
      and val('s = ["a" "b"]; s(end+1) = "c";', "s").data
      == [["a", "b", "c"]]
      and val('s = ["a" "b" "c"]; s(2) = [];', "s").data
      == [["a", "c"]]
      and val('s = sort(["b" "a"]);', "s").data == [["a", "b"]]
      and val('s = unique(["b" "a" "b"]);', "s").data
      == [["a", "b"]]
      and val('s = reshape(["a" "b" "c" "d"], 2, 2);', "s").data
      == [["a", "c"], ["b", "d"]]
      and val('s = ["a"; "b"]\';', "s").data == [["a", "b"]])
check("upper/lower/strcat/strcmp/str2double/sprintf on strings",
      val('s = upper("ab");', "s").data == [["AB"]]
      and val('s = lower(["AB" "CD"]);', "s").data
      == [["ab", "cd"]]
      and val('s = strcat("a ", "b");', "s").data == [["ab"]]
      and val('b = strcmp(["a" "b"], "a");', "b").tolist()
      == [[True, False]]
      and np.isnan(val('x = str2double(["1.5" "x"]);', "x")[0, 1])
      and val('s = sprintf("%s-%s", "a", "b");', "s") == "a-b")
check("string in for/switch/function, value semantics",
      run_source('for w = ["a" "b"]; disp(w); end').output
      == ['"a"', '"b"']
      and run_source('switch "b"; case "a"; disp(1); '
                     'case "b"; disp(2); otherwise; disp(3); '
                     'end').output == ["2"]
      and val('function y = f(x); y = x + "!"; end; '
              's = f("hi");', "s").data == [["hi!"]]
      and val('a = ["x" "y"]; b = a; b(1) = "z"; s = a(1);',
              "s").data == [["x"]])
for _bad57 in ('s = "a" - "b";', 's = ["a" "b"]; x = s(5);',
               'b = contains(1, "a");', 'c = char(missing);',
               'p = split(1);', 's = ["a" "b"]; s(1) = [1 2];'):
    try:
        run_source(_bad57)
        check(f"bad string rejected: {_bad57}", False)
    except EvalError:
        check(f"bad string rejected: {_bad57}", True)

# --- phase 58: tables with named variables and readtable
check("table constructor: names from variables, height/width",
      val("x = [1;2]; y = [3;4]; T = table(x, y); n = T.x;",
          "n").tolist() == [[1], [2]]
      and val("T = table([1;2], [3;4]); h = height(T);",
              "h")[0, 0] == 2
      and val("T = table([1;2], [3;4]); w = width(T);",
              "w")[0, 0] == 2
      and val("b = istable(table([1]));", "b")[0, 0]
      and val("c = class(table([1]));", "c") == "table"
      and val("T = table(1, [3;4]); n = T.Var1;",
              "n").tolist() == [[1], [1]])
check("table access T.Var, T{:,var}, T(rows, vars), mask",
      val("T = table([1;2;3], [4;5;6]); v = T{:, 'Var2'};",
          "v").tolist() == [[4], [5], [6]]
      and val("T = table([1;2;3]); U = T(2:end, :); v = U.Var1;",
              "v").tolist() == [[2], [3]]
      and val("T = table([1;2;3]); U = T(T.Var1 > 1, :); "
              "v = U.Var1;", "v").tolist() == [[2], [3]]
      and val("T = table([1;2], [3;4]); A = T{:,:};",
              "A").tolist() == [[1, 3], [2, 4]]
      and "Var1" in run_source("disp(table([1;2]))").output[0])
check("table assignment: variable, new variable, row, deletion",
      val("T = table([1;2]); T.Var1(2) = 9; v = T.Var1;",
          "v").tolist() == [[1], [9]]
      and val("T = table([1;2]); T.m = [3;4]; v = T.m;",
              "v").tolist() == [[3], [4]]
      and val("T = table([1;2], [3;4]); T(3,:) = {5, 6}; "
              "v = T.Var2;", "v").tolist() == [[3], [4], [6]]
      and val("T = table([1;2;3]); T(2,:) = []; v = T.Var1;",
              "v").tolist() == [[1], [3]]
      and val("T = table([1;2], [3;4]); T(:, 'Var2') = []; "
              "w = width(T);", "w")[0, 0] == 1
      and val("T = table([1;2]); U = T; U.Var1(1) = 7; "
              "v = T.Var1;", "v").tolist() == [[1], [2]])
check("sortrows on a table by name/direction with index",
      val("T = table([3;1;2], [30;10;20]); "
          "[S, i] = sortrows(T, 'Var1'); v = S.Var2;",
          "v").tolist() == [[10], [20], [30]]
      and val("T = table([3;1;2]); [S, i] = sortrows(T);",
              "i").tolist() == [[2], [3], [1]]
      and val("T = table([1;3;2]); "
              "S = sortrows(T, 'Var1', 'descend'); v = S.Var1;",
              "v").tolist() == [[3], [2], [1]])
check("head/tail/summary of a table",
      val("T = table((1:10)'); H = head(T, 3); v = H.Var1;",
          "v").tolist() == [[1], [2], [3]]
      and val("T = table((1:10)'); H = tail(T, 2); v = H.Var1;",
              "v").tolist() == [[9], [10]]
      and any("median 2" in line for line in
              run_source("summary(table([1;2;3]))").output))
check("addvars/removevars/renamevars/Properties.VariableNames",
      val("T = table([1;2]); "
          "U = addvars(T, [3;4], 'NewVariableNames', 'm', "
          "'Before', 'Var1'); v = U.m;", "v").tolist()
      == [[3], [4]]
      and val("T = table([1;2], [3;4]); "
              "U = removevars(T, 'Var2'); w = width(U);",
              "w")[0, 0] == 1
      and val("T = table([1;2]); "
              "U = renamevars(T, 'Var1', 'score'); v = U.score;",
              "v").tolist() == [[1], [2]]
      and val("T = table([1;2]); "
              "T.Properties.VariableNames = {'score'}; "
              "v = T.score;", "v").tolist() == [[1], [2]])
check("array2table/table2array/struct2table/table2struct",
      val("T = array2table([1 2; 3 4], 'VariableNames', "
          "{'a','b'}); A = table2array(T);", "A").tolist()
      == [[1, 2], [3, 4]]
      and val("s = struct('a', [1;2], 'b', [3;4]); "
              "T = struct2table(s); v = T.b;", "v").tolist()
      == [[3], [4]]
      and val("T = table([1;2]); s = table2struct(T); "
              "v = s(2).Var1;", "v")[0, 0] == 2)
check("table horzcat/vertcat and row names",
      val("T = table([1;2], [3;4]); U = [T T]; w = width(U);",
          "w")[0, 0] == 4
      and val("T = table([1;2]); U = [T; T]; h = height(U);",
              "h")[0, 0] == 4
      and val("T = table([1;2], 'RowNames', {'r1','r2'}); "
              "U = T('r2', :); v = U.Var1;", "v").tolist() == [[2]])
import tempfile as _tf58
_dir58 = _tf58.mkdtemp()
check("writetable/readtable CSV and XLSX round trip with types",
      val(f"T = table([1;2], [\"a\";\"b\"], 'VariableNames', "
          f"{{'n','s'}}); writetable(T, '{_dir58}/t.csv'); "
          f"U = readtable('{_dir58}/t.csv'); v = U.n;",
          "v").tolist() == [[1], [2]]
      and val(f"U = readtable('{_dir58}/t.csv'); c = class(U.s);",
              "c") == "string"
      and val(f"T = table([1.5;2.5], [3;4]); "
          f"writetable(T, '{_dir58}/t.xlsx'); "
          f"U = readtable('{_dir58}/t.xlsx'); v = U.Var1;",
          "v").tolist() == [[1.5], [2.5]])
check("readtable infers logical/datetime columns",
      val(f"T = table([true;false], "
          f"datetime(2026,1,[1;2])); "
          f"writetable(T, '{_dir58}/d.csv'); "
          f"U = readtable('{_dir58}/d.csv'); c = class(U.Var2);",
          "c") == "datetime")
for _bad58 in ("T = table([1;2], [3;4;5]);",
               "T = table([1;2]); v = T.nope;",
               "T = table([1;2]); U = T(1);",
               "T = table([1;2]); U = addvars(T, [1;2;3]);",
               "T = readtable('no_such_table_xyz.csv');"):
    try:
        run_source(_bad58)
        check(f"bad table rejected: {_bad58}", False)
    except EvalError:
        check(f"bad table rejected: {_bad58}", True)

# --- phase 59: datetime and duration
check("datetime constructors: components, text, datevec, datenum",
      val("dt = datetime(2026, 1, 1); y = dt.Year;",
          "y")[0, 0] == 2026
      and val('dt = datetime("2026-01-15"); d = dt.Day;',
              "d")[0, 0] == 15
      and val("dt = datetime('01-Jan-2026'); m = month(dt);",
              "m")[0, 0] == 1
      and val("dt = datetime([2026 1 1; 2026 1 2]); "
              "h = size(dt, 1);", "h")[0, 0] == 2
      and val("dt = datetime(730486, 'ConvertFrom', 'datenum'); "
              "y = year(dt);", "y")[0, 0] == 2000
      and val("b = isdatetime(datetime('today'));", "b")[0, 0])
check("datetime fields, Format and weekday",
      val("dt = datetime(2026, 1, 1, 13, 30, 45); "
          "v = [dt.Hour dt.Minute dt.Second];", "v").tolist()
      == [[13, 30, 45]]
      and val("dt = datetime(2026, 1, 1); "
          "dt.Format = 'yyyy-MM-dd'; s = string(dt);",
          "s").data == [["2026-01-01"]]
      and val("[n, name] = weekday(datetime(2026, 1, 1));",
              "n")[0, 0] == 5
      and val("[n, name] = weekday(datetime(2026, 1, 1));",
              "name").data == [["Thursday"]])
check("datetime arithmetic and NaT",
      val("dt = datetime(2026, 1, 1) + days(2); d = dt.Day;",
          "d")[0, 0] == 3
      and val("d = datetime(2026, 1, 3) - datetime(2026, 1, 1); "
              "n = days(d);", "n")[0, 0] == 2
      and val("b = datetime(2026, 1, 1) < datetime(2026, 1, 2);",
              "b")[0, 0]
      and val("b = ismissing(NaT);", "b")[0, 0]
      and not val("b = NaT == NaT;", "b")[0, 0]
      and val("dt = datetime(2026, 1, 1) + 1; d = day(dt);",
              "d")[0, 0] == 2)
check("duration units, constructors, scaling and ratio",
      val("d = duration(1, 30, 0); n = minutes(d);",
          "n")[0, 0] == 90
      and val('d = duration("01:30:00"); n = hours(d);',
              "n")[0, 0] == 1.5
      and val("n = hours(days(2));", "n")[0, 0] == 48
      and abs(val("n = seconds(minutes(2));", "n")[0, 0]
              - 120) < 1e-9
      and val("d = hours(2) * 3; n = hours(d);", "n")[0, 0] == 6
      and val("r = days(3) / days(2);", "r")[0, 0] == 1.5
      and val("b = isduration(days(1));", "b")[0, 0]
      and abs(val("n = days(years(1));", "n")[0, 0]
              - 365.2425) < 1e-9)
check("datetime arrays: broadcast, sort, min/max, diff, unique",
      val("dt = datetime(2026, [1 2], 1); m = month(dt);",
          "m").tolist() == [[1, 2]]
      and val("dt = sort(datetime(2026, 1, [3 1])); "
              "d = day(dt);", "d").tolist() == [[1, 3]]
      and val("dt = min(datetime(2026, 1, [3 1])); "
              "d = day(dt);", "d")[0, 0] == 1
      and val("d = diff(datetime(2026, 1, [1 3 6])); "
              "n = days(d);", "n").tolist() == [[2, 3]]
      and val("dt = unique(datetime(2026, 1, [2 1 2])); "
              "d = day(dt);", "d").tolist() == [[1, 2]])
check("datenum/datevec/datestr round trip with datetime",
      val("n = datenum(datetime(2000, 1, 1));", "n")[0, 0]
      == 730486
      and val("v = datevec(datetime(2026, 1, 2, 3, 4, 5));",
              "v").tolist() == [[2026, 1, 2, 3, 4, 5]]
      and val("s = datestr(datetime(2026, 1, 1), 'yyyy-mm-dd');",
              "s") == "2026-01-01")
check("datetime column in a table, sortrows by it",
      val("T = table(datetime(2026, 1, [2;1]), [20;10]); "
          "S = sortrows(T, 'Var1'); v = S.Var2;",
          "v").tolist() == [[10], [20]]
      and val("T = table(datetime(2026, 1, [1;2])); "
          "c = class(T.Var1);", "c") == "datetime")
check("mean/sum of durations, mean of datetimes",
      val("d = mean(days([1 3])); n = days(d);", "n")[0, 0] == 2
      and val("d = sum(hours([1 2])); n = hours(d);",
              "n")[0, 0] == 3
      and val("dt = mean(datetime(2026, 1, [1 3])); "
              "d = day(dt);", "d")[0, 0] == 2)
check("string/sprintf of datetime and duration",
      val("s = string(datetime(2026, 1, 1));", "s").data
      == [["01-Jan-2026"]]
      and val("s = string(days(2));", "s").data == [["2 days"]]
      and val("s = sprintf('%s', datetime(2026, 1, 1));", "s")
      == "01-Jan-2026")
for _bad59 in ("dt = datetime(2026, 13, 1);",
               "d = days('x');",
               "dt = datetime(2026, 1, 1) + datetime(2026, 1, 1);",
               "d = duration(1, 2);",
               "y = year(3);"):
    try:
        run_source(_bad59)
        check(f"bad datetime rejected: {_bad59}", False)
    except EvalError:
        check(f"bad datetime rejected: {_bad59}", True)

# --- phase 60: containers.Map
check("map construct, sorted keys/values, lookup and assign",
      val("m = containers.Map({'b', 'a'}, {2, 1}); m('c') = 3; "
          "k = keys(m);", "k").data == [["a", "b", "c"]]
      and [x[0, 0] for x in val(
          "m = containers.Map({'b', 'a'}, {2, 1}); m('c') = 3; "
          "v = values(m);", "v").data[0]] == [1, 2, 3]
      and val("m = containers.Map(); m('x') = 9; y = m('x');",
              "y")[0, 0] == 9
      and val("m = containers.Map({'a'}, {1}); n = m.Count;",
              "n")[0, 0] == 1)
check("map is a handle: alias writes are shared, eq is identity",
      val("m = containers.Map(); m2 = m; m2('a') = 1; "
          "n = m.Count;", "n")[0, 0] == 1
      and val("m = containers.Map(); m2 = m; b = (m == m2);",
              "b")[0, 0]
      and not val("a = containers.Map(); b2 = containers.Map(); "
                  "b = (a == b2);", "b")[0, 0]
      and val("function setit(mm)\n mm('k') = 5;\nend\n"
              "m = containers.Map(); setit(m); y = m('k');",
              "y")[0, 0] == 5)
check("map double keys sort numerically",
      val("m = containers.Map([10 2], {'ten', 'two'}); "
          "k = keys(m);", "k").data == [[2.0, 10.0]]
      and val("m = containers.Map('KeyType', 'double', "
              "'ValueType', 'any'); m(2) = 'x'; s = m(2);",
              "s") == "x"
      and val("m = containers.Map([1 2], [10 20]); y = m(2);",
              "y")[0, 0] == 20)
check("map isKey/remove/length/isempty, method forms",
      val("m = containers.Map({'a', 'b'}, {1, 2}); "
          "b = isKey(m, {'a', 'z'});", "b").tolist() == [[True, False]]
      and val("m = containers.Map({'a', 'b'}, {1, 2}); "
              "m.remove('a'); n = m.length();", "n")[0, 0] == 1
      and val("m = containers.Map(); b = isempty(m);", "b")[0, 0]
      and val("m = containers.Map({'a'}, {1}); k = m.keys();",
              "k").data == [["a"]]
      and val("m = containers.Map({'a'}, {1}); remove(m, 'zz'); "
              "n = length(m);", "n")[0, 0] == 1)
check("map KeyType/ValueType, uniform values enforced",
      val("m = containers.Map({'a'}, {1}); t = m.ValueType;",
          "t") == "double"
      and val("m = containers.Map(); t = m.KeyType;", "t") == "char"
      and val("m = containers.Map({'a'}, {1}, 'UniformValues', "
              "false); m('b') = 'x'; s = m('b');", "s") == "x"
      and val("m = containers.Map({'a', 'b'}, {1, 'x'}); "
              "t = m.ValueType;", "t") == "any")
check("map class/isa and values with a key set",
      val("m = containers.Map(); c = class(m);", "c")
      == "containers.Map"
      and val("m = containers.Map(); "
              "b = isa(m, 'containers.Map');", "b")[0, 0]
      and [x[0, 0] for x in val(
          "m = containers.Map({'a', 'b'}, {1, 2}); "
          "v = values(m, {'b', 'a'});", "v").data[0]] == [2, 1])
check("map stored value copies out (no write-through)",
      val("m = containers.Map('KeyType', 'char', 'ValueType', "
          "'any'); m('v') = [1 2]; a = m('v'); a(1) = 99; "
          "b = m('v'); y = b(1);", "y")[0, 0] == 1
      and val("s = struct('m', containers.Map({'a'}, {1})); "
              "y = s.m('a');", "y")[0, 0] == 1)
check("map display lists properties and entries",
      "containers.Map" in run_source(
          "m = containers.Map({'a'}, {1}); disp(m)").output[0]
      and "'a' -> 1" in run_source(
          "m = containers.Map({'a'}, {1}); disp(m)").output[0])
for _bad60 in ("m = containers.Map({'a'}, {1}); y = m('zz');",
               "m = containers.Map({'a'}, {1}); m('b') = 'x';",
               "m = containers.Map({'a', 'b'}, {1});",
               "m = containers.Map('KeyType', 'int32');",
               "m = containers.Map(); m(3) = 1;",
               "k = keys(3);"):
    try:
        run_source(_bad60)
        check(f"bad map rejected: {_bad60}", False)
    except EvalError:
        check(f"bad map rejected: {_bad60}", True)

# --- phase 61: global and persistent
check("global shared between script and functions",
      val("global g\ng = 10;\n"
          "function y = bump(d)\n global g\n g = g + d; y = g;\nend\n"
          "a = bump(5); b = g;", "a")[0, 0] == 15
      and val("global g\ng = 10;\n"
              "function y = bump(d)\n global g\n g = g + d; "
              "y = g;\nend\na = bump(5); b = g;", "b")[0, 0] == 15
      and val("function setg()\n global g\n g = 7;\nend\n"
              "function y = getg()\n global g\n y = g;\nend\n"
              "setg(); y = getg();", "y")[0, 0] == 7)
check("global unset reads as [], several names at once",
      val("global fresh\nb = isempty(fresh);", "b")[0, 0]
      and val("global x y\nx = 1; y = 2; s = x + y;", "s")[0, 0] == 3
      and val("function y = f()\n global a, b\n y = a + b;\nend\n"
              "global a b\na = 3; b = 4; y = f();", "y")[0, 0] == 7)
check("persistent counter survives calls, starts as []",
      val("function y = counter()\n persistent c\n"
          " if isempty(c), c = 0; end\n c = c + 1; y = c;\nend\n"
          "a = counter(); b = counter(); y = counter();",
          "y")[0, 0] == 3
      and val("function y = acc(x)\n persistent total\n"
              " if isempty(total), total = 0; end\n"
              " total = total + x; y = total;\nend\n"
              "a = acc(10); y = acc(5);", "y")[0, 0] == 15)
check("persistent is per function, and per nested instance",
      val("function y = f()\n persistent c\n"
          " if isempty(c), c = 0; end\n c = c + 1; y = c;\nend\n"
          "function y = g()\n persistent c\n"
          " if isempty(c), c = 100; end\n c = c + 1; y = c;\nend\n"
          "a = f(); a = f(); y = g();", "y")[0, 0] == 101
      and val("function h = make()\n"
              " function y = inc()\n  persistent c\n"
              "  if isempty(c), c = 0; end\n"
              "  c = c + 1; y = c;\n end\n h = @inc;\nend\n"
              "h1 = make(); h2 = make();\n"
              "a = h1(); a = h1(); y = h2();", "y")[0, 0] == 1)
check("global indexed/struct writes go through the store",
      val("global v\nv = [1 2 3];\n"
          "function poke()\n global v\n v(2) = 99;\nend\n"
          "poke(); y = v(2);", "y")[0, 0] == 99
      and val("global s\ns.x = 1;\n"
              "function poke()\n global s\n s.x = 2;\nend\n"
              "poke(); y = s.x;", "y")[0, 0] == 2
      and val("global v\nv = [1 2]; alias = v;\n"
              "function poke()\n global v\n v(1) = 99;\nend\n"
              "poke(); y = alias(1);", "y")[0, 0] == 1)
check("persistent in a method, global in a nested function",
      val("classdef Counter\n methods\n"
          "  function y = next(obj)\n   persistent c\n"
          "   if isempty(c), c = 0; end\n"
          "   c = c + 1; y = c;\n  end\n end\nend\n"
          "o = Counter(); a = o.next(); y = o.next();",
          "y")[0, 0] == 2
      and val("global g\ng = 1;\n"
              "function y = outer()\n"
              " function inner()\n  global g\n  g = 42;\n end\n"
              " inner(); y = 0;\nend\n"
              "a = outer(); y = g;", "y")[0, 0] == 42)
_r61 = ReplSession()
_r61.feed("function y = counter()")
_r61.feed("persistent c")
_r61.feed("if isempty(c), c = 0; end")
_r61.feed("c = c + 1; y = c;")
_r61.feed("end")
_r61.feed("a = counter();")
_r61.feed("a = counter();")
check("repl clear f resets persistent, clear all resets global",
      _r61.interp.env["a"][0, 0] == 2
      and _r61.feed("clear counter") == []
      and _r61.feed("a = counter();") == []
      and _r61.interp.env["a"][0, 0] == 1)
for _bad61 in ("persistent c",
               "function y = f(c)\n persistent c\n y = c;\nend\n"
               "y = f(1);",
               "function y = f()\n global y\n y = 1;\nend\ny = f();",
               "function y = f()\n global x\n persistent x\n"
               " y = 1;\nend\ny = f();",
               "global"):
    try:
        run_source(_bad61)
        check(f"bad declaration rejected: {_bad61[:30]}", False)
    except (EvalError, ParseError):
        check(f"bad declaration rejected: {_bad61[:30]}", True)

# --- phase 62: arguments block
check("arguments size/class/validator and positional default",
      val("function y = f(x, k)\n arguments\n"
          "  x (1,1) double {mustBePositive}\n"
          "  k (1,1) double = 10\n end\n y = x * k;\nend\n"
          "y = f(3);", "y")[0, 0] == 30
      and val("function y = f(x, k)\n arguments\n"
              "  x (1,:) double\n  k (1,1) double = 10\n end\n"
              " y = sum(x) + k;\nend\ny = f([1 2], 5);",
              "y")[0, 0] == 8)
check("arguments name-value options with defaults",
      val("function y = scale(x, opts)\n arguments\n"
          "  x (1,1) double\n  opts.Factor (1,1) double = 2\n"
          "  opts.Add (1,1) double = 0\n end\n"
          " y = x * opts.Factor + opts.Add;\nend\n"
          "y = scale(3);", "y")[0, 0] == 6
      and val("function y = scale(x, opts)\n arguments\n"
              "  x (1,1) double\n  opts.Factor (1,1) double = 2\n"
              " end\n y = x * opts.Factor;\nend\n"
              "y = scale(3, 'Factor', 10);", "y")[0, 0] == 30
      and val("function y = scale(x, opts)\n arguments\n"
              "  x (1,1) double\n  opts.Factor (1,1) double = 2\n"
              " end\n y = x * opts.Factor;\nend\n"
              "y = scale(3, struct('Factor', 5));", "y")[0, 0] == 15)
check("arguments converts char/string and logical/double",
      val("function y = f(s)\n arguments\n  s string\n end\n"
          " y = s + \"!\";\nend\ny = f('hi');",
          "y").data == [["hi!"]]
      and val("function y = f(b)\n arguments\n  b logical\n end\n"
              " y = b;\nend\ny = f(1);", "y")[0, 0]
      and val("function y = f(c)\n arguments\n  c char\n end\n"
              " y = c;\nend\ny = f(\"hi\");", "y") == "hi")
check("arguments validators: member, range, integer, nonempty",
      val("function y = f(m)\n arguments\n"
          "  m string {mustBeMember(m, [\"a\", \"b\"])}\n end\n"
          " y = m;\nend\ny = f(\"b\");", "y").data == [["b"]]
      and val("function y = f(x)\n arguments\n"
              "  x double {mustBeInRange(x, 0, 10), "
              "mustBeInteger}\n end\n y = x;\nend\ny = f(7);",
              "y")[0, 0] == 7
      and val("function y = f(x)\n arguments\n"
              "  x double {mustBeNonempty, mustBeFinite}\n end\n"
              " y = x;\nend\ny = f(1);", "y")[0, 0] == 1)
check("arguments (Repeating) validates varargin",
      val("function y = total(varargin)\n"
          " arguments (Repeating)\n  varargin (1,1) double\n end\n"
          " y = 0;\n for i = 1:length(varargin)\n"
          "  y = y + varargin{i};\n end\nend\n"
          "y = total(1, 2, 3);", "y")[0, 0] == 6)
check("arguments (Output) validates the return value",
      val("function y = f(x)\n arguments\n  x double\n end\n"
          " arguments (Output)\n"
          "  y (1,1) double {mustBeNonnegative}\n end\n"
          " y = x;\nend\ny = f(3);", "y")[0, 0] == 3)
check("arguments in a method and a nested function",
      val("classdef Box62\n properties\n  v = 2\n end\n methods\n"
          "  function y = mul(obj, k)\n   arguments\n"
          "    obj Box62\n    k (1,1) double = 10\n   end\n"
          "   y = obj.v * k;\n  end\n end\nend\n"
          "b = Box62(); y = b.mul();", "y")[0, 0] == 20
      and val("function y = outer(x)\n"
              " function z = inner(a, k)\n  arguments\n"
              "   a double\n   k double = 100\n  end\n"
              "  z = a + k;\n end\n y = inner(x);\nend\n"
              "y = outer(1);", "y")[0, 0] == 101)
for _bad62 in (
        "function y = f(x)\n arguments\n"
        "  x (1,1) double {mustBePositive}\n end\n y = x;\nend\n"
        "y = f(-1);",
        "function y = f(x)\n arguments\n  x (1,1) double\n end\n"
        " y = x;\nend\ny = f([1 2]);",
        "function y = f(x)\n arguments\n  x double\n end\n"
        " y = x;\nend\ny = f('a');",
        "function y = f(x, opts)\n arguments\n  x double\n"
        "  opts.A double = 1\n end\n y = x + opts.A;\nend\n"
        "y = f(1, 'B', 2);",
        "function y = f(x)\n arguments\n  x double = 1\n end\n"
        " arguments (Output)\n  y double {mustBePositive}\n end\n"
        " y = -x;\nend\ny = f();",
        "function y = f(x)\n arguments\n  x double {mustBeMagic}\n"
        " end\n y = x;\nend\ny = f(1);",
        "arguments\n x double\nend"):
    try:
        run_source(_bad62)
        check(f"bad arguments rejected: {_bad62[:30]}", False)
    except (EvalError, ParseError):
        check(f"bad arguments rejected: {_bad62[:30]}", True)

# --- phase 63: import and +pkg packages
_pkg63 = tempfile.mkdtemp()
os.makedirs(os.path.join(_pkg63, "+ie", "+sub"))
os.makedirs(os.path.join(_pkg63, "+ie", "private"))
os.makedirs(os.path.join(_pkg63, "+other"))
def _write63(rel, text):
    with open(os.path.join(_pkg63, rel), "w", encoding="utf-8") as _f:
        _f.write(text)
_write63("+ie/eoq2.m",
         "function q = eoq2(D, S, H)\n"
         " q = sqrt(2*D*S/H) + helper();\nend\n"
         "function h = helper()\n h = 0;\nend\n")
_write63("+ie/secret.m",
         "function y = secret(x)\n y = x + bonus();\nend\n")
_write63("+ie/private/bonus.m",
         "function y = bonus()\n y = 100;\nend\n")
_write63("+ie/+sub/deep.m",
         "function y = deep(x)\n y = x * 3;\nend\n")
_write63("+other/deep.m",
         "function y = deep(x)\n y = x * 100;\nend\n")
_write63("+ie/Widget.m",
         "classdef Widget\n properties\n  v = 1\n end\n"
         " properties (Constant)\n  K = 7\n end\n methods\n"
         "  function obj = Widget(v)\n"
         "   if nargin > 0\n    obj.v = v;\n   end\n  end\n"
         "  function y = double(obj)\n   y = obj.v * 2;\n  end\n"
         " end\n methods (Static)\n"
         "  function y = make()\n   y = ie.Widget(5);\n  end\n"
         " end\nend\n")
_write63("plainfn.m", "function y = plainfn(x)\n y = x + 1;\nend\n")
_write63("script63.m", "scripted63 = 11;\n")
_cwd63 = os.getcwd()
os.chdir(_pkg63)
try:
    check("qualified package call pkg.f and pkg.sub.f",
          abs(val("q = ie.eoq2(10000, 50, 2);", "q")[0, 0]
              - 707.1067811865476) < 1e-9
          and val("y = ie.sub.deep(4);", "y")[0, 0] == 12)
    check("import pkg.f brings the short name in",
          abs(val("import ie.eoq2\nq = eoq2(10000, 50, 2);",
                  "q")[0, 0] - 707.1067811865476) < 1e-9
          and val("import ie.sub.deep ie.eoq2\ny = deep(2);",
                  "y")[0, 0] == 6)
    check("import pkg.* wildcard, explicit import wins over it",
          val("import ie.*\ny = secret(1);", "y")[0, 0] == 101
          and val("import other.*\nimport ie.sub.deep\n"
                  "y = deep(2);", "y")[0, 0] == 6)
    check("private/ is callable inside the package only",
          val("y = ie.secret(1);", "y")[0, 0] == 101)
    check("package class: constructor, method, constant, static",
          val("w = ie.Widget(21); y = w.double();", "y")[0, 0] == 42
          and val("k = ie.Widget.K;", "k")[0, 0] == 7
          and val("w = ie.Widget.make(); y = w.v;", "y")[0, 0] == 5
          and val("w = ie.Widget(1); c = class(w);", "c")
          == "ie.Widget"
          and val("w = ie.Widget(1); b = isa(w, 'ie.Widget');",
                  "b")[0, 0])
    check("imported class constructs and takes statics by short name",
          val("import ie.Widget\nw = Widget(3); y = w.double();",
              "y")[0, 0] == 6
          and val("import ie.Widget\nw = Widget.make(); y = w.v;",
                  "y")[0, 0] == 5)
    check("handle @pkg.f, nargin and help of a package function",
          val("h = @ie.sub.deep; y = h(10);", "y")[0, 0] == 30
          and val("n = nargin(@ie.eoq2);", "n")[0, 0] == 3
          and "ie.eoq2" in val("s = help('ie.eoq2');", "s"))
    check("function file and script file on the path run by name",
          val("y = plainfn(41);", "y")[0, 0] == 42
          and val("script63; y = scripted63;", "y")[0, 0] == 11)
    check("import inside a function stays inside it",
          val("function y = f63(x)\n import ie.sub.deep\n"
              " y = deep(x);\nend\ny = f63(2);", "y")[0, 0] == 6)
    check("which/exist see package functions and builtins",
          val("s = which('ie.eoq2');", "s").endswith(
              os.path.join("+ie", "eoq2.m"))
          and val("s = which('sqrt');", "s") == "built-in"
          and val("s = which('nope63');", "s") == ""
          and val("e = exist('ie.eoq2');", "e")[0, 0] == 2
          and run_source("which sqrt").output == ["built-in"])
    check("a variable shadows the package name",
          val("ie = struct('eoq2', 5); y = ie.eoq2;", "y")[0, 0] == 5)
    _write63("+ie/+sub/deep.m",
             "function y = deep(x)\n y = x * 30;\nend\n")
    check("edited package file reloads on next call",
          val("y = ie.sub.deep(2);", "y")[0, 0] == 60)
    for _bad63 in ("y = ie.nope(1);", "import nope.f",
                   "import ie.nope", "y = ie.private.bonus();",
                   "y = helper();", "import ie.sub.deep other.deep",
                   "import deep"):
        try:
            run_source(_bad63)
            check(f"bad package use rejected: {_bad63}", False)
        except (EvalError, ParseError):
            check(f"bad package use rejected: {_bad63}", True)
finally:
    os.chdir(_cwd63)
check("addpath/path/rmpath round trip from outside the folder",
      val(f"addpath('{_pkg63}'); y = ie.sub.deep(2);", "y")[0, 0]
      == 60
      and _pkg63 in val(f"addpath('{_pkg63}'); p = path();", "p")
      and val(f"addpath('{_pkg63}'); rmpath('{_pkg63}');"
              " p = path();", "p") == "")


# --- phase 64: matrix functions expm/logm/sqrtm/funm
check("expm nilpotent and diagonal",
      np.allclose(val("E = expm([0 1; 0 0]);", "E"),
                  [[1, 1], [0, 1]])
      and np.allclose(val("E = expm(diag([1 2]));", "E"),
                      np.diag([np.e, np.e ** 2])))
check("expm rotation generator is the rotation",
      np.allclose(val("E = expm([0, -pi/2; pi/2, 0]);", "E"),
                  [[0, -1], [1, 0]], atol=1e-12))
check("logm inverts expm, exitflag 0",
      np.allclose(val("A = [1 2; 0 3]; L = logm(expm(A));", "L"),
                  [[1, 2], [0, 3]], atol=1e-10)
      and val("[L, f] = logm([exp(1) 0; 0 1]);", "f")[0, 0] == 0
      and np.allclose(val("L = logm([exp(1) 0; 0 1]);", "L"),
                      [[1, 0], [0, 0]], atol=1e-12))
check("logm exitflag 1 for singular and negative eigenvalue",
      val("[L, f] = logm([1 0; 0 0]);", "f")[0, 0] == 1
      and val("[L, f] = logm(diag([-1 1]));", "f")[0, 0] == 1)
check("sqrtm squares back, principal root of a negative",
      np.allclose(val("X = sqrtm([4 0; 0 9]);", "X"),
                  [[2, 0], [0, 3]])
      and np.allclose(val("X = sqrtm([2 1; 1 2]); Y = X * X;",
                          "Y"), [[2, 1], [1, 2]], atol=1e-12)
      and np.allclose(val("X = sqrtm(diag([-1 1]));", "X"),
                      np.diag([1j, 1.0]), atol=1e-12))
check("funm by handle, name, anonymous and user function",
      np.allclose(val("F = funm(diag([0 pi]), @sin);", "F"),
                  np.zeros((2, 2)), atol=1e-12)
      and np.allclose(val("F = funm([0 1; 0 0], 'exp');", "F"),
                      [[1, 1], [0, 1]])
      and np.allclose(val("F = funm(diag([1 2]), @(x) x^2);",
                          "F"), np.diag([1.0, 4.0]))
      and np.allclose(
          val("function y = sq64(x)\n y = x * x;\nend\n"
              "F = funm(diag([3 4]), @sq64);", "F"),
          np.diag([9.0, 16.0])))
for _bad64 in ("E = expm([1 2 3; 4 5 6]);", "L = logm('a');",
               "X = sqrtm([1 2; 3 4], 2);", "F = funm(eye(2), 'nope');",
               "F = funm([1 2 3], @sin);"):
    try:
        run_source(_bad64)
        check(f"bad matrix function rejected: {_bad64}", False)
    except (EvalError, ParseError):
        check(f"bad matrix function rejected: {_bad64}", True)


# --- phase 65: linsolve, lsqminnorm, ND mldivide
check("linsolve triangular/POSDEF/SYM/TRANSA options",
      np.allclose(val("X = linsolve([2 0; 1 3], [2; 4],"
                      " struct('LT', true));", "X"), [[1], [1]])
      and np.allclose(val("X = linsolve([2 1; 0 3], [3; 3],"
                          " struct('UT', true));", "X"),
                      [[1], [1]])
      and np.allclose(val("X = linsolve([2 1; 1 2], [3; 3],"
                          " struct('POSDEF', true));", "X"),
                      [[1], [1]])
      and np.allclose(val("X = linsolve([0 1; 1 0], [2; 3],"
                          " struct('SYM', true));", "X"),
                      [[3], [2]])
      and np.allclose(val("X = linsolve([1 2; 0 1], [1; 1],"
                          " struct('TRANSA', true));", "X"),
                      [[1], [-1]]))
check("linsolve reciprocal condition and RECT least squares",
      abs(val("[X, R] = linsolve(diag([1 100]), [1; 100]);",
              "R")[0, 0] - 0.01) < 1e-12
      and val("[X, R] = linsolve([1 2; 2 4], [1; 2]);",
              "R")[0, 0] == 0
      and np.allclose(
          val("X = linsolve([1; 1; 1], [1; 2; 3],"
              " struct('RECT', true));", "X"), [[2]]))
check("lsqminnorm is minimum-norm where A\\b is basic",
      np.allclose(val("X = lsqminnorm([1 1], 2);", "X"),
                  [[1], [1]])
      and np.allclose(val("X = [1 1] \\ 2;", "X"), [[2], [0]])
      and np.allclose(
          val("X = lsqminnorm([1 2; 2 4], [3; 6]);", "X"),
          [[0.6], [1.2]], atol=1e-12))
check("mldivide ND: 2-D A with page B, page A with 2-D B",
      np.allclose(
          val("B = zeros(2, 1, 2); B(:,:,1) = [2; 4];"
              " B(:,:,2) = [6; 8]; X = diag([2 4]) \\ B;"
              " Y = X(:,:,2);", "Y"), [[3], [2]])
      and np.allclose(
          val("A = zeros(2, 2, 2); A(:,:,1) = eye(2);"
              " A(:,:,2) = 2*eye(2); X = A \\ [1; 2];"
              " Y = X(:,:,2);", "Y"), [[0.5], [1]])
      and val("B = zeros(2, 1, 3); X = eye(2) \\ B;"
              " s = size(X);", "s").ravel().tolist() == [2, 1, 3])
check("mrdivide ND and pagemldivide/pagemrdivide",
      np.allclose(
          val("B = zeros(1, 2, 2); B(:,:,1) = [2 4];"
              " B(:,:,2) = [6 8]; X = B / diag([2 4]);"
              " Y = X(:,:,2);", "Y"), [[3, 2]])
      and np.allclose(val("X = pagemldivide(2*eye(2), [2; 4]);",
                          "X"), [[1], [2]])
      and np.allclose(val("X = pagemrdivide([2 4], 2*eye(2));",
                          "X"), [[1, 2]])
      and np.allclose(val("X = mldivide([2 0; 0 4], [2; 8]);",
                          "X"), [[1], [2]])
      and np.allclose(val("X = mrdivide([2 8], diag([2 4]));",
                          "X"), [[1, 2]]))
check("linsolve and lsqminnorm take page B",
      np.allclose(
          val("B = zeros(2, 1, 2); B(:,:,1) = [2; 4];"
              " B(:,:,2) = [6; 8];"
              " X = linsolve(diag([2 4]), B); Y = X(:,:,1);",
              "Y"), [[1], [1]])
      and np.allclose(
          val("B = zeros(1, 1, 2); B(:,:,1) = 2; B(:,:,2) = 4;"
              " X = lsqminnorm([1 1], B); Y = X(:,:,2);",
              "Y"), [[2], [2]]))
for _bad65 in ("X = linsolve(eye(2), [1; 2], struct('NOPE', true));",
               "X = linsolve([1 2; 2 4], [1; 2],"
               " struct('POSDEF', true));",
               "X = lsqminnorm(eye(2), [1; 2; 3]);",
               "X = lsqminnorm(eye(2), [1; 2], -1);",
               "A = zeros(2, 2, 2); B = zeros(2, 1, 3); X = A \\ B;"):
    try:
        run_source(_bad65)
        check(f"bad solve rejected: {_bad65}", False)
    except (EvalError, ParseError):
        check(f"bad solve rejected: {_bad65}", True)


# --- phase 66: roots/poly/deconv/residue polynomial complete
check("roots real, complex pair, constant, leading zeros",
      np.allclose(np.sort(val("r = roots([1, -3, 2]);", "r").ravel()),
                  [1, 2])
      and np.allclose(np.sort_complex(
          val("r = roots([1 0 1]);", "r").ravel()), [-1j, 1j])
      and val("r = roots([5]); s = size(r);", "s").ravel().tolist()
      == [0, 1]
      and np.allclose(val("r = roots([0 1, -1]);", "r"), [[1]]))
check("poly from roots and characteristic polynomial",
      np.allclose(val("p = poly([1 2]);", "p"), [[1, -3, 2]])
      and np.allclose(val("p = poly([0, -1; 1, 0]);", "p"),
                      [[1, 0, 1]], atol=1e-12)
      and np.allclose(val("p = poly(roots([2, -6, 4]));", "p"),
                      [[1, -3, 2]], atol=1e-10))
check("deconv quotient/remainder and inverse of conv",
      np.allclose(val("[q, r] = deconv([1 0 1], [1 1]);", "q"),
                  [[1, -1]])
      and np.allclose(val("[q, r] = deconv([1 0 1], [1 1]);", "r"),
                      [[0, 0, 2]])
      and np.allclose(
          val("[q, r] = deconv(conv([1 2], [1, -1]), [1, -1]);"
              " s = q;", "s"), [[1, 2]]))
check("residue partial fractions, direct term, inverse",
      np.allclose(val("[r, p, k] = residue([1], [1 3 2]);", "r"),
                  [[1], [-1]])
      and np.allclose(val("[r, p, k] = residue([1], [1 3 2]);", "p"),
                      [[-1], [-2]])
      and val("[r, p, k] = residue([1], [1 3 2]);",
              "k").size == 0
      and np.allclose(val("[r, p, k] = residue([2 3], [1 1]);", "k"),
                      [[2]])
      and np.allclose(
          val("[b, a] = residue([1; -1], [-1; -2], []);", "b"),
          [[1]])
      and np.allclose(
          val("[b, a] = residue([1; -1], [-1; -2], []);", "a"),
          [[1, 3, 2]]))
check("residue repeated pole round-trips",
      np.allclose(
          val("[r, p, k] = residue([1], [1 2 1]);"
              " [b, a] = residue(r, p, k);", "a"), [[1, 2, 1]],
          atol=1e-10))
for _bad66 in ("r = roots([0 0]);", "r = roots([1 2; 3 4]);",
               "[q, r] = deconv([1 1], [0 0]);",
               "[r, p, k] = residue([1], [0]);",
               "p = poly([1 2; 3 4; 5 6]);"):
    try:
        run_source(_bad66)
        check(f"bad polynomial rejected: {_bad66}", False)
    except (EvalError, ParseError):
        check(f"bad polynomial rejected: {_bad66}", True)


# --- phase 67: spline/ppval/csape pp form
check("spline not-a-knot values and pp struct fields",
      abs(val("y = spline([0 1 2], [0 1 0], 0.5);", "y")[0, 0]
          - 0.75) < 1e-12
      and np.allclose(
          val("pp = spline([0 1 2], [0 1 0]);"
              " y = ppval(pp, [0 0.5 1 1.5 2]);", "y"),
          [[0, 0.75, 1, 0.75, 0]])
      and val("pp = spline([0 1 2], [0 1 0]); f = pp.form;",
              "f") == "pp"
      and val("pp = spline([0 1 2], [0 1 0]); p = pp.pieces;",
              "p")[0, 0] == 2
      and val("pp = spline([0 1 2], [0 1 0]); o = pp.order;",
              "o")[0, 0] == 4)
check("spline clamped end slopes and cubic reproduction",
      abs(val("y = spline([0 1 2], [0 0 1 0 0], 0.5);", "y")[0, 0]
          - 0.5) < 1e-12
      and np.allclose(
          val("x = [0 1 2 3]; y = spline(x, x.^3, [0.5 1.5 2.5]);",
              "y"), [[0.125, 3.375, 15.625]], atol=1e-10))
check("csape variational/complete/periodic/second conditions",
      abs(val("pp = csape([0 1 2], [0 1 0], 'variational');"
              " y = ppval(pp, 0.5);", "y")[0, 0] - 0.6875) < 1e-12
      and abs(val("pp = csape([0 1 2], [0 1 0], 'complete',"
                  " [0 0]); y = ppval(pp, 0.5);", "y")[0, 0]
              - 0.5) < 1e-12
      and abs(val("pp = csape([0 1 2 3], [0 1 0 0], 'periodic');"
                  " y = ppval(pp, 0.5);", "y")[0, 0]
              - 0.625) < 1e-12
      and abs(val("pp = csape([0 1 2], [0 1 0], 'second', [0 0]);"
                  " y = ppval(pp, 0.5);", "y")[0, 0]
              - 0.6875) < 1e-12)
check("pchip shape-preserving, mkpp/unmkpp round trip, fnder",
      abs(val("y = pchip([0 1 2], [0 1 1], 0.5);", "y")[0, 0]
          - 0.6875) < 1e-12
      and np.allclose(
          val("pp = mkpp([0 1 2], [1 0 0 0; 0 1 0 0]);"
              " y = ppval(pp, [0.5 1.5]);", "y"), [[0.125, 0.25]])
      and np.allclose(
          val("[b, c, p, o, d] = unmkpp(spline([0 1 2],"
              " [0 1 0]));", "b"), [[0, 1, 2]])
      and abs(val("pp = spline([0 1 2], [0 1 4]);"
                  " y = ppval(fnder(pp), 1);", "y")[0, 0]
              - 2) < 1e-10
      and abs(val("y = fnval(spline([0 1 2], [0 1 0]), 0.5);",
                  "y")[0, 0] - 0.75) < 1e-12)
check("spline vector-valued dim rows",
      np.allclose(
          val("y = spline([0 1 2], [0 1 0; 0 2 0], 0.5);", "y"),
          [[0.75], [1.5]]))
for _bad67 in ("y = spline([0 0 1], [0 1 2], 0.5);",
               "y = spline([0 1 2], [0 1], 0.5);",
               "pp = csape([0 1 2], [0 1 0], 'complete');",
               "pp = csape([0 1 2], [0 1 1], 'periodic');",
               "y = ppval([1 2], 0.5);",
               "pp = mkpp([0 1 2], [1 0 0 0]);"):
    try:
        run_source(_bad67)
        check(f"bad spline rejected: {_bad67}", False)
    except (EvalError, ParseError):
        check(f"bad spline rejected: {_bad67}", True)


# --- phase 68: ode15s stiff + bvp4c boundary value
check("ode15s stiff decay at requested points",
      np.allclose(
          val("[t, y] = ode15s(@(t, y) -100*y, [0 0.01 0.05 1], 1,"
              " odeset('RelTol', 1e-10, 'AbsTol', 1e-13));", "y")
          .ravel(),
          [1, np.exp(-1), np.exp(-5), np.exp(-100)], atol=1e-9))
check("ode15s sol struct, deval, Jacobian and Mass",
      abs(val("sol = ode15s(@(t, y) -y, [0 1], 1,"
              " odeset('RelTol', 1e-10, 'AbsTol', 1e-12));"
              " v = deval(sol, 1);", "v")[0, 0]
          - np.exp(-1)) < 1e-8
      and val("sol = ode15s(@(t, y) -y, [0 1], 1); s = sol.solver;",
              "s") == "ode15s"
      and abs(val("[t, y] = ode15s(@(t, y) [y(2); -100*y(1)],"
                  " [0 1], [1; 0], odeset('Jacobian',"
                  " [0 1; -100 0], 'RelTol', 1e-10,"
                  " 'AbsTol', 1e-12));"
                  " v = y(end, 1);", "v")[0, 0]
              - np.cos(10)) < 1e-7
      and abs(val("[t, y] = ode15s(@(t, y) -2*y, [0 1], 1,"
                  " odeset('Mass', 2, 'RelTol', 1e-10, 'AbsTol', 1e-12));"
                  " v = y(end);", "v")[0, 0] - np.exp(-1)) < 1e-8)
check("ode15s terminal event",
      abs(val("function [value, isterminal, direction] = ev68(t, y)\n"
              " value = y - 0.5; isterminal = 1; direction = -1;\n"
              "end\n"
              "[t, y, te, ye, ie] = ode15s(@(t, y) -y, [0 5], 1,"
              " odeset('Events', @ev68, 'RelTol', 1e-10, 'AbsTol', 1e-12));", "te")
          [0, 0] - np.log(2)) < 1e-7)
check("bvp4c sine boundary value with deval",
      np.allclose(
          val("sol = bvp4c(@(x, y) [y(2); -y(1)],"
              " @(ya, yb) [ya(1); yb(1) - 1],"
              " bvpinit([0 pi/2], [0; 1]),"
              " bvpset('RelTol', 1e-9)); v = deval(sol, pi/4);",
              "v").ravel(),
          [np.sin(np.pi / 4), np.cos(np.pi / 4)], atol=1e-6)
      and val("sol = bvp4c(@(x, y) [y(2); 2],"
              " @(ya, yb) [ya(1); yb(1) - 1],"
              " bvpinit([0 1], [0; 0])); s = sol.solver;", "s")
      == "bvp4c")
check("bvpinit function guess and reuse of a solution",
      abs(val("sol = bvp4c(@(x, y) [y(2); 2],"
              " @(ya, yb) [ya(1); yb(1) - 1],"
              " bvpinit([0 1], @(x) [x^2; 2*x]));"
              " v = deval(sol, 0.5);", "v")[0, 0] - 0.25) < 1e-6
      and abs(val("sol = bvp4c(@(x, y) [y(2); 2],"
                  " @(ya, yb) [ya(1); yb(1) - 1],"
                  " bvpinit([0 1], [0; 0]));"
                  " sol2 = bvp4c(@(x, y) [y(2); 2],"
                  " @(ya, yb) [ya(1); yb(1) - 4],"
                  " bvpinit(sol, [0 2])); v = deval(sol2, 1);",
                  "v")[0, 0] - 1) < 1e-6)
for _bad68 in ("[t, y] = ode15s(@(t, y) -y, [0 0], 1);",
               "[t, y] = ode15s(@(t, y) -y, [0 1], 1,"
               " odeset('Mass', [1 0; 0 1]));",
               "sol = bvp4c(@(x, y) [y(2); -y(1)],"
               " @(ya, yb) ya(1), bvpinit([0 1], [0; 0]));",
               "solinit = bvpinit([1 0], [0; 0]);",
               "o = bvpset('Nope', 1);"):
    try:
        run_source(_bad68)
        check(f"bad stiff/bvp rejected: {_bad68}", False)
    except (EvalError, ParseError):
        check(f"bad stiff/bvp rejected: {_bad68}", True)


# --- phase 69: double integrals integral2/quad2d/dblquad
check("integral2 rectangle, scalar-only and reversed limits",
      abs(val("q = integral2(@(x, y) x.*y, 0, 1, 0, 1);", "q")[0, 0]
          - 0.25) < 1e-10
      and abs(val("q = integral2(@(x, y) x^2*y^2, 0, 1, 0, 1);",
                  "q")[0, 0] - 1 / 9) < 1e-9
      and abs(val("q = integral2(@(x, y) x.*y, 1, 0, 0, 1);",
                  "q")[0, 0] + 0.25) < 1e-10)
check("integral2 nonrectangular region, both methods",
      abs(val("q = integral2(@(x, y) x.*y, 0, 1, 0, @(x) x);",
              "q")[0, 0] - 0.125) < 1e-9
      and abs(val("q = integral2(@(x, y) exp(x + y), 0, 1, 0, 1,"
                  " 'Method', 'iterated');", "q")[0, 0]
              - (np.e - 1) ** 2) < 1e-8
      and abs(val("q = integral2(@(x, y) exp(x + y), 0, 1, 0, 1,"
                  " 'Method', 'tiled', 'AbsTol', 1e-10,"
                  " 'RelTol', 1e-10);", "q")[0, 0]
              - (np.e - 1) ** 2) < 1e-8)
check("integral2 infinite limits and complex integrand",
      abs(val("q = integral2(@(x, y) exp(-x - y), 0, inf, 0, inf);",
              "q")[0, 0] - 1) < 1e-8
      and abs(val("q = integral2(@(x, y) x + 1i*y, 0, 1, 0, 1);",
                  "q")[0, 0] - (0.5 + 0.5j)) < 1e-9
      and run_source("disp(1 + 2i)").output == ["1 + 2i"])
check("quad2d tiled and dblquad legacy with tol",
      abs(val("q = quad2d(@(x, y) exp(x + y), 0, 1, 0, 1,"
              " 'AbsTol', 1e-10, 'RelTol', 1e-10, 'MaxFunEvals', 20000);", "q")[0, 0]
          - (np.e - 1) ** 2) < 1e-8
      and abs(val("q = quad2d(@(x, y) x.*y, 0, 1, 0, @(x) x);",
                  "q")[0, 0] - 0.125) < 1e-8
      and abs(val("q = dblquad(@(x, y) x.*y, 0, 1, 0, @(x) x,"
                  " 1e-10);", "q")[0, 0] - 0.125) < 1e-8)
for _bad69 in ("q = integral2(@(x, y) x.*y, 0, 1, 0);",
               "q = integral2(@(x, y) x.*y, 0, 1, 0, 1,"
               " 'Method', 'fast');",
               "q = integral2(@(x, y) x.*y, 0, 1, 0, 1, 'Nope', 1);",
               "q = quad2d(@(x, y) x.*y, 0, inf, 0, 1);",
               "q = dblquad(@(x, y) x.*y, 0, 1, 0, 1, -1);",
               "q = integral2(3, 0, 1, 0, 1);"):
    try:
        run_source(_bad69)
        check(f"bad double integral rejected: {_bad69}", False)
    except (EvalError, ParseError):
        check(f"bad double integral rejected: {_bad69}", True)


# --- phase 70: lsqnonlin and lsqcurvefit
check("lsqcurvefit exponential fit recovers parameters",
      np.allclose(
          val("t = [0; 1; 2; 3]; y = 2*exp(-0.5*t);"
              " [x, rn, r, ef] = lsqcurvefit("
              "@(x, xd) x(1)*exp(x(2)*xd), [1; 0], t, y);", "x")
          .ravel(), [2, -0.5], atol=1e-6)
      and val("t = [0; 1; 2; 3]; y = 2*exp(-0.5*t);"
              " [x, rn, r, ef] = lsqcurvefit("
              "@(x, xd) x(1)*exp(x(2)*xd), [1; 0], t, y);", "rn")
      [0, 0] < 1e-18
      and val("t = [0; 1; 2; 3]; y = 2*exp(-0.5*t);"
              " [x, rn, r, ef] = lsqcurvefit("
              "@(x, xd) x(1)*exp(x(2)*xd), [1; 0], t, y);", "ef")
      [0, 0] > 0)
check("lsqnonlin rosenbrock residual and jacobian shape",
      np.allclose(
          val("[x, rn, r, ef, o, lam, J] = lsqnonlin("
              "@(x) [10*(x(2) - x(1)^2); 1 - x(1)], [-1; 1]);", "x")
          .ravel(), [1, 1], atol=1e-6)
      and val("[x, rn, r, ef, o, lam, J] = lsqnonlin("
              "@(x) [10*(x(2) - x(1)^2); 1 - x(1)], [-1; 1]);"
              " s = size(J);", "s").ravel().tolist() == [2, 2]
      and val("[x, rn, r, ef, o, lam, J] = lsqnonlin("
              "@(x) [10*(x(2) - x(1)^2); 1 - x(1)], [-1; 1]);"
              " a = o.algorithm;", "a")
      == "trust-region-reflective")
check("lsqnonlin active bounds and lambda multipliers",
      np.allclose(
          val("[x, rn, r, ef, o, lam] = lsqnonlin("
              "@(x) [x(1) - 2; x(2) + 1], [0; 0], [0; 0], [1; 1]);",
              "x").ravel(), [1, 0], atol=1e-8)
      and val("[x, rn, r, ef, o, lam] = lsqnonlin("
              "@(x) [x(1) - 2; x(2) + 1], [0; 0], [0; 0], [1; 1]);"
              " u = lam.upper(1);", "u")[0, 0] > 0.5
      and val("[x, rn, r, ef, o, lam] = lsqnonlin("
              "@(x) [x(1) - 2; x(2) + 1], [0; 0], [0; 0], [1; 1]);"
              " l = lam.lower(2);", "l")[0, 0] > 0.5)
check("lsqcurvefit residual keeps ydata shape, options honoured",
      val("[x, rn, r] = lsqcurvefit(@(x, xd) x*xd, 1,"
          " [1 2 3], [2 4 6]); s = size(r);", "s")
      .ravel().tolist() == [1, 3]
      and abs(val("[x, rn, r, ef] = lsqnonlin(@(x) x - 3, 0,"
                  " [], [], optimset('MaxFunEvals', 1));", "ef")
              [0, 0]) == 0
      and val("o = optimset('lsqnonlin'); v = o.TolX;", "v")[0, 0]
      == 1e-6)
for _bad70 in ("x = lsqnonlin(@(x) x - 1);",
               "x = lsqnonlin(@(x) x - 1, 0, 2, 1);",
               "x = lsqcurvefit(@(x, xd) x*xd, 1, [1 2 3], [2 4]);",
               "x = lsqcurvefit(@(x, xd) [x; x], 1, [1 2 3],"
               " [2 4 6]);",
               "x = lsqnonlin(@(x) [x; 1i*x], 1);"):
    try:
        run_source(_bad70)
        check(f"bad lsq rejected: {_bad70}", False)
    except (EvalError, ParseError):
        check(f"bad lsq rejected: {_bad70}", True)


# --- phase 71: ga and simulannealbnd global optimisation
_ga71 = ("rng(42); [x, f, ef, o, pop, sc] = ga("
         "@(x) x(1)^2 + x(2)^2, 2, [], [], [], [], [-5 -5], [5 5]);")
check("ga sphere, population/scores shape, reproducible by rng",
      val(_ga71, "f")[0, 0] < 1e-4
      and val(_ga71 + " s = size(pop);", "s").ravel().tolist()
      == [50, 2]
      and val(_ga71 + " s = size(sc);", "s").ravel().tolist()
      == [50, 1]
      and np.allclose(val(_ga71, "x"), val(_ga71, "x")))
check("ga rastrigin with hybrid fminsearch polish",
      val("rng(7); [x, f] = ga(@(x) 20 + x(1)^2 + x(2)^2"
          " - 10*(cos(2*pi*x(1)) + cos(2*pi*x(2))), 2, [], [],"
          " [], [], [-5.12 -5.12], [5.12 5.12], [], [],"
          " gaoptimset('HybridFcn', 'fminsearch'));", "f")[0, 0]
      < 1e-6)
check("ga linear constraint and integer variables",
      abs(val("rng(3); [x, f] = ga(@(x) (x(1)-2)^2 + (x(2)-2)^2,"
              " 2, [1 1], 1, [], [], [0 0], [5 5]);", "f")[0, 0]
          - 4.5) < 0.01
      and val("rng(3); [x, f] = ga(@(x) (x(1)-2)^2 + (x(2)-2)^2,"
              " 2, [1 1], 1, [], [], [0 0], [5 5]);"
              " s = sum(x);", "s")[0, 0] <= 1 + 1e-9
      and val("rng(3); [x, f] = ga("
              "@(x) (x(1)-2.4)^2 + (x(2)-1.6)^2, 2, [], [], [],"
              " [], [0 0], [5 5], [], [1 2]);", "x")
      .ravel().tolist() == [2, 2])
check("ga nonlinear constraint through a user function",
      val("function [c, ceq] = nl71(x)\n"
          " c = x(1) + x(2) - 1; ceq = [];\nend\n"
          "rng(3); [x, f] = ga(@(x) (x(1)-2)^2 + (x(2)-2)^2, 2,"
          " [], [], [], [], [0 0], [5 5], @nl71);"
          " s = sum(x);", "s")[0, 0] <= 1 + 1e-9)
check("simulannealbnd sphere, bounds, reproducible by rng",
      val("rng(42); [x, f, ef] = simulannealbnd("
          "@(x) x(1)^2 + x(2)^2, [1 1], [-5 -5], [5 5]);",
          "f")[0, 0] < 1e-6
      and abs(val("rng(1); [x, f] = simulannealbnd("
                  "@(x) (x-10)^2, 0, -5, 5);", "x")[0, 0] - 5) < 0.01
      and np.allclose(
          val("rng(42); [x, f] = simulannealbnd("
              "@(x) x(1)^2 + x(2)^2, [1 1], [-5 -5], [5 5]);", "x"),
          val("rng(42); [x, f] = simulannealbnd("
              "@(x) x(1)^2 + x(2)^2, [1 1], [-5 -5], [5 5]);", "x")))
check("gaoptimset/saoptimset defaults and merge",
      val("o = gaoptimset('PopulationSize', 20);"
          " v = o.PopulationSize;", "v")[0, 0] == 20
      and val("o = gaoptimset(gaoptimset('PopulationSize', 20),"
              " 'Generations', 30); v = o.MaxGenerations;",
              "v")[0, 0] == 30
      and val("o = saoptimset(); v = o.InitialTemperature;",
              "v")[0, 0] == 100)
for _bad71 in ("x = ga(@(x) x(1)^2, 0);",
               "x = ga(@(x) x(1)^2, 1, [], [], [], [], [], [],"
               " [], 1);",
               "o = gaoptimset('Nope', 1);",
               "x = simulannealbnd(@(x) x^2, 0, 5, -5);",
               "x = ga(@(x) x(1)^2, 1, [], [], [], [], [-1], [1],"
               " [], [], gaoptimset('HybridFcn', 'fmincon'));"):
    try:
        run_source(_bad71)
        check(f"bad global optimisation rejected: {_bad71}", False)
    except (EvalError, ParseError):
        check(f"bad global optimisation rejected: {_bad71}", True)


# --- phase 72: full linprog (bounds, equality, lambda, problem)
check("linprog full outputs and lambda.ineqlin signs",
      np.allclose(val("[x, fv, ef, o, lam] = linprog([-3; -5],"
                      " [1 0; 0 2; 3 2], [4; 12; 18]);", "x")
                  .ravel(), [2, 6], atol=1e-9)
      and val("[x, fv] = linprog([-3; -5], [1 0; 0 2; 3 2],"
              " [4; 12; 18]);", "fv")[0, 0] == -36
      and np.allclose(
          val("[x, fv, ef, o, lam] = linprog([-3; -5],"
              " [1 0; 0 2; 3 2], [4; 12; 18]); li = lam.ineqlin;",
              "li").ravel(), [0, 1.5, 1], atol=1e-9)
      and val("[x, fv, ef, o] = linprog([-3; -5], [1 0; 0 2; 3 2],"
              " [4; 12; 18]); c = o.constrviolation;", "c")[0, 0] == 0
      and val("[x, fv, ef, o] = linprog([-3; -5], [1 0; 0 2; 3 2],"
              " [4; 12; 18]); c = o.firstorderopt;", "c")[0, 0] < 1e-9)
check("linprog equality and lambda.eqlin/lower signs",
      np.allclose(val("[x, fv] = linprog([1; 1], [], [], [1, -1], 1);",
                      "x").ravel(), [1, 0], atol=1e-9)
      and val("[x, fv, ef, o, lam] = linprog([1; 1], [], [],"
              " [1, -1], 1); le = lam.eqlin;", "le")[0, 0] == -1
      and np.allclose(
          val("[x, fv, ef, o, lam] = linprog([1; 1], [], [],"
              " [1, -1], 1); lo = lam.lower;", "lo").ravel(),
          [0, 2], atol=1e-9))
check("linprog bounds: scalar broadcast, free variable, upper lambda",
      val("[x, fv] = linprog([-1], [], [], [], [], [], 5);",
          "x")[0, 0] == 5
      and val("[x, fv, ef, o, lam] = linprog([-1], [], [], [], [],"
              " [], 5); u = lam.upper;", "u")[0, 0] == 1
      and val("[x, fv] = linprog([1; -2], [], [], [], [],"
              " [-3; 0], [3; 4]);", "x").ravel().tolist() == [-3, 4]
      and val("[x, fv] = linprog([1], [], [], [], [], 2, inf);",
              "x")[0, 0] == 2)
check("linprog infeasible -2 and unbounded -3 return []",
      val("[x, fv, ef] = linprog([1], [-1], -2, [], [], 0, 1);",
          "ef")[0, 0] == -2
      and val("[x, fv, ef] = linprog([1], [-1], -2, [], [], 0, 1);"
              " s = size(x);", "s").ravel().tolist() == [0, 0]
      and val("[x, fv, ef] = linprog([1], [], [], [], [], -inf, inf);",
              "ef")[0, 0] == -3
      and val("[x, fv, ef] = linprog([-1], [], []);", "ef")[0, 0] == -3)
check("linprog problem struct and optimset('linprog')",
      val("p = struct('f', [-3; -5], 'Aineq', [1 0; 0 2; 3 2],"
          " 'bineq', [4; 12; 18], 'solver', 'linprog');"
          " [x, fv] = linprog(p);", "fv")[0, 0] == -36
      and val("o = optimset('linprog'); a = o.Algorithm;", "a")
      == "dual-simplex"
      and np.allclose(
          val("[x, fv] = linprog([-3; -5], [1 0; 0 2; 3 2],"
              " [4; 12; 18], [], [], [0; 0], [inf; inf],"
              " optimset('Display', 'off'));", "x").ravel(), [2, 6],
          atol=1e-9))
check("linprog legacy x=linprog(f,A,b) unchanged",
      np.allclose(val("x = linprog([-3; -5], [1 0; 0 2; 3 2],"
                      " [4; 12; 18]);", "x").ravel(), [2, 6],
                  atol=1e-9))
for _bad72 in ("x = linprog([1; 1], [1 0], [1; 2]);",
               "x = linprog([1], [], [], [], [], 5, 1);",
               "x = linprog([1; 1], [1 0; 0 1]);",
               "[x, fv] = linprog(struct('Aineq', [1]));",
               "x = linprog([1], [], [], [], [], [], [],"
               " optimset('Algorithm', 'magic'));",
               "x = linprog([1; 1], [], [], [], [], [], [], [0]);"):
    try:
        run_source(_bad72)
        check(f"bad linprog rejected: {_bad72}", False)
    except (EvalError, ParseError):
        check(f"bad linprog rejected: {_bad72}", True)


# --- phase 73: discrete-event queue simulation desqueue
check("desqueue trace table, waits and exact time averages",
      np.allclose(val("[tbl, st] = desqueue([0 1 1], [2 2 2], 1);",
                      "tbl"),
                  [[1, 0, 0, 2, 0, 2, 1], [2, 1, 2, 4, 1, 3, 1],
                   [3, 2, 4, 6, 2, 4, 1]])
      and val("[tbl, st] = desqueue([0 1 1], [2 2 2], 1);"
              " v = st.meanWait;", "v")[0, 0] == 1
      and val("[tbl, st] = desqueue([0 1 1], [2 2 2], 1);"
              " v = st.meanQueue;", "v")[0, 0] == 0.5
      and val("[tbl, st] = desqueue([0 1 1], [2 2 2], 1);"
              " v = st.meanInSystem;", "v")[0, 0] == 1.5
      and val("[tbl, st] = desqueue([0 1 1], [2 2 2], 1);"
              " v = st.utilization;", "v")[0, 0] == 1
      and val("[tbl, st] = desqueue([0 1 1], [2 2 2], 1);"
              " v = st.throughput;", "v")[0, 0] == 0.5)
check("desqueue two servers remove the wait, Little's law holds",
      val("[tbl, st] = desqueue([0 1 1], [2 2 2], 2);"
          " v = st.meanWait;", "v")[0, 0] == 0
      and abs(val("[tbl, st] = desqueue([0 2 1 3], [3 1 2 1], 1);"
                  " v = st.meanInSystem - st.throughput"
                  " * st.meanSystem;", "v")[0, 0]) < 1e-12)
check("desqueue capacity loses arrivals, log records the event diary",
      val("[tbl, st] = desqueue([0 0 0], [5 5 5], 1, 2);"
          " v = st.lost;", "v")[0, 0] == 1
      and np.isnan(val("[tbl, st] = desqueue([0 0 0], [5 5 5], 1, 2);",
                       "tbl")[2, 3])
      and val("[tbl, st] = desqueue([0 0 0], [5 5 5], 1,"
              " 'Capacity', 2); v = st.nServed;", "v")[0, 0] == 2
      and np.allclose(
          val("[tbl, st, log] = desqueue([0 1 1], [2 2 2], 1);",
              "log")[:, 1], [1, 1, 2, 1, 2, 2]))
check("desqueue mm1 matches theory and rng seed reproduces it",
      3.0 < val("rng(42); [tbl, st] = desqueue('mm1', 0.8, 1, 20000);"
                " v = st.meanWait;", "v")[0, 0] < 5.5
      and abs(val("rng(42); [tbl, st] = desqueue('mm1', 0.8, 1,"
                  " 20000); v = st.utilization;", "v")[0, 0]
              - 0.8) < 0.03
      and np.allclose(
          val("rng(7); [tbl, st] = desqueue('mmc', 1.6, 1, 2, 500);",
              "tbl"),
          val("rng(7); [tbl, st] = desqueue('mmc', 1.6, 1, 2, 500);",
              "tbl")))
for _bad73 in ("[tbl, st] = desqueue([0 1], [1], 1);",
               "[tbl, st] = desqueue([0 -1], [1 1], 1);",
               "[tbl, st] = desqueue([0], [1], 0);",
               "[tbl, st] = desqueue('mm1', -1, 1, 10);",
               "[tbl, st] = desqueue('gg1', 1, 1, 10);",
               "[tbl, st] = desqueue([0], [1], 1, 0);"):
    try:
        run_source(_bad73)
        check(f"bad desqueue rejected: {_bad73}", False)
    except (EvalError, ParseError):
        check(f"bad desqueue rejected: {_bad73}", True)


# --- phase 74: dijkstra / floyd / dynprog / knapsack
_W74 = ("W = [0 7 9 0 0 14; 7 0 10 15 0 0; 9 10 0 11 0 2;"
        " 0 15 11 0 6 0; 0 0 0 6 0 9; 14 0 2 0 9 0]; ")
check("dijkstra classic graph distances, path and predecessors",
      np.allclose(val(_W74 + "[d, p, pr] = dijkstra(W, 1, 5);", "d")
                  .ravel(), [0, 7, 9, 20, 20, 11])
      and val(_W74 + "[d, p] = dijkstra(W, 1, 5);", "p")
      .ravel().tolist() == [1, 3, 6, 5]
      and val(_W74 + "[d, p, pr] = dijkstra(W, 1, 5);", "pr")
      .ravel().tolist() == [0, 1, 1, 3, 6, 3]
      and np.isinf(val("[d, p] = dijkstra([0 1; 0 0], 2, 1);", "d")
                   [0, 0])
      and val("[d, p] = dijkstra([0 1; 0 0], 2, 1); s = size(p);",
              "s").ravel().tolist() == [0, 0])
check("floyd all-pairs, next-hop and agreement with dijkstra",
      np.allclose(
          val("[D, n] = floyd([0 3 inf 7; 8 0 2 inf; 5 inf 0 1;"
              " 2 inf inf 0]);", "D"),
          [[0, 3, 5, 6], [5, 0, 2, 3], [3, 6, 0, 1], [2, 5, 7, 0]])
      and val("[D, n] = floyd([0 1 4; 0 0 2; 0 0 0]);", "n")
      .tolist() == [[1, 2, 2], [0, 2, 3], [0, 0, 3]]
      and np.allclose(
          val(_W74 + "[D, n] = floyd(W); r = D(3, :);", "r").ravel(),
          val(_W74 + "d = dijkstra(W, 3);", "d").ravel())
      and np.allclose(
          val("[D, n] = floyd([0, 1, inf; inf, 0, -2; inf, inf, 0]);", "D")
          .ravel()[[0, 1, 2]], [0, 1, -1]))
check("dynprog staged network cost, path and value function",
      val("[c, p, f] = dynprog([0 2 5 inf; inf 0 1 4;"
          " inf inf 0 1; inf inf inf 0]);", "c")[0, 0] == 4
      and val("[c, p] = dynprog([0 2 5 inf; inf 0 1 4;"
              " inf inf 0 1; inf inf inf 0]);", "p")
      .ravel().tolist() == [1, 2, 3, 4]
      and np.allclose(
          val("[c, p, f] = dynprog([0 2 5 inf; inf 0 1 4;"
              " inf inf 0 1; inf inf inf 0]);", "f").ravel(),
          [4, 2, 1, 0])
      and np.isinf(val("[c, p] = dynprog([0 inf; inf 0]);", "c")
                   [0, 0]))
check("knapsack 0/1 optimum, items and weight",
      val("[b, i, w] = knapsack([2 3 4 5], [3 4 5 6], 5);", "b")
      [0, 0] == 7
      and val("[b, i] = knapsack([2 3 4 5], [3 4 5 6], 5);", "i")
      .ravel().tolist() == [1, 2]
      and val("[b, i, w] = knapsack([2 3 4 5], [3 4 5 6], 5);", "w")
      [0, 0] == 5
      and val("[b, i] = knapsack([3 4], [5 6], 2); s = size(i);",
              "s").ravel().tolist() == [0, 0]
      and val("[b, i] = knapsack([1 2 3], [10 15 40], 6);", "b")
      [0, 0] == 65)
for _bad74 in ("d = dijkstra([0 -1; 0 0], 1);",
               "d = dijkstra([0 1 2; 0 0 1], 1);",
               "d = dijkstra([0 1; 0 0], 3);",
               "[D, n] = floyd([0 -1; -1 0]);",
               "[c, p] = dynprog([0 1; 1 0]);",
               "[b, i] = knapsack([1.5 2], [3 4], 3);",
               "[b, i] = knapsack([1 2], [3], 3);"):
    try:
        run_source(_bad74)
        check(f"bad shortest-path/DP rejected: {_bad74}", False)
    except (EvalError, ParseError):
        check(f"bad shortest-path/DP rejected: {_bad74}", True)



# --- phase 75: maxflow / min cut
_C75 = ("C = [0 16 13 0 0 0; 0 0 0 12 0 0; 0 4 0 0 14 0; "
        "0 0 9 0 0 20; 0 0 0 7 0 4; 0 0 0 0 0 0]; ")
check("maxflow CLRS network value 23 and feasible F",
      val(_C75 + "[f, F] = maxflow(C, 1, 6);", "f")[0, 0] == 23
      and bool(np.all(val(_C75 + "[f, F] = maxflow(C, 1, 6); "
                          "ok = all(all(F >= 0)) && "
                          "all(all(F <= C));", "ok"))))
check("maxflow conservation at intermediate nodes",
      np.allclose(val(_C75 + "[f, F] = maxflow(C, 1, 6); "
                      "bal = sum(F, 2) - sum(F, 1)';", "bal")
                  .ravel(), [23, 0, 0, 0, 0, -23]))
check("maxflow min cut capacity equals flow value",
      val("[f, F, cs, ct] = maxflow([0 3 2; 0 0 2; 0 0 0], 1, 3);",
          "cs").ravel().tolist() == [1, 2]
      and val("[f, F, cs, ct] = maxflow([0 3 2; 0 0 2; 0 0 0], "
              "1, 3);", "ct").ravel().tolist() == [3]
      and val("[f, F, cs, ct] = maxflow([0 3 2; 0 0 2; 0 0 0], "
              "1, 3);", "f")[0, 0] == 4)
check("maxflow no path gives zero and reachable cut side",
      val("[f, F, cs, ct] = maxflow([0 5 0; 0 0 0; 0 0 0], 1, 3);",
          "f")[0, 0] == 0
      and val("[f, F, cs, ct] = maxflow([0 5 0; 0 0 0; 0 0 0], "
              "1, 3);", "cs").ravel().tolist() == [1, 2])
check("maxflow antiparallel edges netted, still optimal",
      val("[f, F] = maxflow([0 10 0; 5 0 3; 0 0 0], 1, 3);",
          "f")[0, 0] == 3
      and val("[f, F] = maxflow([0 10 0; 5 0 3; 0 0 0], 1, 3);",
              "F")[1, 2] == 3)
check("maxflow bottleneck chain and single output",
      val("f = maxflow([0 7 0 0; 0 0 5 0; 0 0 0 9; 0 0 0 0], "
          "1, 4);", "f")[0, 0] == 5)
for _bad75 in ("f = maxflow([0 -1; 0 0], 1, 2);",
               "f = maxflow([0 inf; 0 0], 1, 2);",
               "f = maxflow([0 1; 0 0], 1, 1);",
               "f = maxflow([0 1; 0 0], 1, 3);",
               "f = maxflow([0 1 2; 0 0 1], 1, 3);"):
    try:
        run_source(_bad75)
        check(f"bad maxflow rejected: {_bad75}", False)
    except (EvalError, ParseError):
        check(f"bad maxflow rejected: {_bad75}", True)



# --- phase 76: mst / tsp heuristic
_W76 = ("W = [0 4 2 0 0 0; 4 0 1 5 0 0; 2 1 0 8 10 0; "
        "0 5 8 0 2 6; 0 0 10 2 0 3; 0 0 0 6 3 0]; ")
check("mst Kruskal total, edges and one component",
      val(_W76 + "[T, tot, e, nc] = mst(W);", "tot")[0, 0] == 13
      and val(_W76 + "[T, tot, e, nc] = mst(W);", "e").tolist()
      == [[2, 3, 1], [1, 3, 2], [4, 5, 2], [5, 6, 3], [2, 4, 5]]
      and val(_W76 + "[T, tot, e, nc] = mst(W);", "nc")[0, 0] == 1)
check("mst T symmetric and sums to twice total",
      val(_W76 + "[T, tot] = mst(W); s = sum(sum(T));", "s")
      [0, 0] == 26
      and bool(np.allclose(
          val(_W76 + "T = mst(W);", "T"),
          val(_W76 + "T = mst(W);", "T").T)))
check("mst disconnected graph gives minimum forest",
      val("[T, tot, e, nc] = mst([0 1 0 0; 1 0 0 0; "
          "0 0 0 2; 0 0 2 0]);", "nc")[0, 0] == 2
      and val("[T, tot, e, nc] = mst([0 1 0 0; 1 0 0 0; "
              "0 0 0 2; 0 0 2 0]);", "tot")[0, 0] == 3)
check("mst one-way entry still makes the undirected edge",
      val("[T, tot] = mst([0 5 0; 0 0 1; 0 0 0]);", "tot")
      [0, 0] == 6)
check("tsp asymmetric matrix reaches brute-force optimum",
      val("[tour, len] = tsp([0 2 9 10; 1 0 6 4; 15 7 0 8; "
          "6 3 12 0]);", "len")[0, 0] == 21
      and val("[tour, len] = tsp([0 2 9 10; 1 0 6 4; 15 7 0 8; "
              "6 3 12 0]);", "tour").ravel().tolist()
      == [1, 3, 4, 2, 1])
check("tsp coords square tour length 4",
      val("[tour, len] = tsp([0 0; 0 1; 1 1; 1 0], 'coords');",
          "len")[0, 0] == 4
      and sorted(val("[tour, len] = tsp([0 0; 0 1; 1 1; 1 0], "
                     "'coords');", "tour").ravel().tolist())
      == [1, 1, 2, 3, 4])
check("tsp two cities and one city",
      val("[tour, len] = tsp([0 3; 5 0]);", "len")[0, 0] == 8
      and val("[tour, len] = tsp([0]);", "tour").ravel()
      .tolist() == [1, 1])
for _bad76 in ("T = mst([0 -1; -1 0]);",
               "T = mst([0 1 2; 0 0 1]);",
               "[tour, len] = tsp([0 inf; 1 0]);",
               "[tour, len] = tsp([0 0; 1 0]);",
               "[tour, len] = tsp([0 1; 1 0], 'bogus');",
               "[tour, len] = tsp([0 nan; 1 1], 'coords');"):
    try:
        run_source(_bad76)
        check(f"bad mst/tsp rejected: {_bad76}", False)
    except (EvalError, ParseError):
        check(f"bad mst/tsp rejected: {_bad76}", True)



# --- phase 77: rcpsp heuristic
_P77 = ("P = [0 0 0 1 0; 0 0 0 1 0; 0 0 0 0 1; "
        "0 0 0 0 1; 0 0 0 0 0]; ")
_R77 = _P77 + "[tbl, ms, prof, info] = " \
    "rcpsp([2 2 3 2 1], P, [2 2 1 1 1], 3); "
check("rcpsp makespan hits brute-force optimum 7",
      val(_R77, "ms")[0, 0] == 7
      and val(_R77, "tbl").tolist()
      == [[1, 0, 2], [2, 2, 4], [3, 0, 3], [4, 4, 6], [5, 6, 7]])
check("rcpsp profile never exceeds capacity, precedence held",
      bool(np.all(val(_R77, "prof")[:, 1] <= 3))
      and val(_R77, "prof").shape == (7, 2)
      and val(_R77 + "ok = tbl(4,2) >= tbl(1,3) && "
              "tbl(4,2) >= tbl(2,3) && tbl(5,2) >= tbl(3,3) && "
              "tbl(5,2) >= tbl(4,3);", "ok")[0, 0] == 1)
check("rcpsp info: rule, cpmMakespan and lowerBound",
      val(_R77 + "r = info.rule;", "r") == "lft"
      and val(_R77 + "c = info.cpmMakespan;", "c")[0, 0] == 5
      and val(_R77 + "lb = info.lowerBound;", "lb")[0, 0] == 5)
check("rcpsp every single rule feasible on the instance",
      all(val(_P77 + f"[tbl, ms] = rcpsp([2 2 3 2 1], P, "
              f"[2 2 1 1 1], 3, '{_rule77}');", "ms")[0, 0] == 7
          for _rule77 in ("lft", "mtslk", "grpw", "lpt", "spt")))
check("rcpsp multi-resource, dummy activity, no precedence",
      val("[tbl, ms] = rcpsp([0 2 2], [], [0 0; 1 2; 2 1], "
          "[2 2]);", "ms")[0, 0] == 4
      and val("[tbl, ms, prof] = rcpsp([0 2 2], [], "
              "[0 0; 1 2; 2 1], [2 2]);", "prof").shape == (4, 3))
check("rcpsp unlimited capacity reaches CPM makespan",
      val(_P77 + "[tbl, ms] = rcpsp([2 2 3 2 1], P, "
          "[2 2 1 1 1], 100);", "ms")[0, 0] == 5)
for _bad77 in ("[tbl, ms] = rcpsp([2 2], [0 1; 1 0], [1 1], 2);",
               "[tbl, ms] = rcpsp([2 2], [], [3 1], 2);",
               "[tbl, ms] = rcpsp([2.5 2], [], [1 1], 2);",
               "[tbl, ms] = rcpsp([2 2], [0 2; 0 0], [1 1], 2);",
               "[tbl, ms] = rcpsp([2 2], [], [1 1], 2, 'bogus');",
               "[tbl, ms] = rcpsp([2 2], [], [1; 1; 1], 2);"):
    try:
        run_source(_bad77)
        check(f"bad rcpsp rejected: {_bad77}", False)
    except (EvalError, ParseError):
        check(f"bad rcpsp rejected: {_bad77}", True)



# --- phase 78: facility location pmedian + weber
_D78 = "D = abs([0;2;3;10] - [0 2 3 10]); "
check("pmedian line instance optimum sites 2 and 4, cost 3",
      val(_D78 + "[sites, cost, assign, loads] = pmedian(D, 2);",
          "sites").ravel().tolist() == [2, 4]
      and val(_D78 + "[sites, cost] = pmedian(D, 2);", "cost")[0, 0] == 3
      and val(_D78 + "[s, c, assign] = pmedian(D, 2);", "assign")
      .ravel().tolist() == [2, 2, 2, 4]
      and val(_D78 + "[s, c, a, loads] = pmedian(D, 2);", "loads")
      .ravel().tolist() == [3, 1])
check("pmedian weights flip the single site",
      val("[sites, cost] = pmedian([0 10; 10 0], 1, [5 1]);",
          "sites")[0, 0] == 1
      and val("[sites, cost] = pmedian([0 10; 10 0], 1, [1 5]);",
              "cost")[0, 0] == 10
      and val("[sites, cost] = pmedian([0 10; 10 0], 1, [1 5]);",
              "sites")[0, 0] == 2)
check("pmedian rectangular D and p equals n gives zero diagonal cost",
      val("[sites, cost, assign] = pmedian([0 5; 3 1; 4 4], 1);",
          "sites")[0, 0] == 1
      and val("[sites, cost] = pmedian([0 5; 5 0], 2);",
              "cost")[0, 0] == 0)
check("pmedian heuristic path (large n) stays feasible and beats greedy start",
      val("x = 0:29; D = abs(x' - x); [sites, cost, assign] = "
          "pmedian(D, 5); ok = length(sites) == 5 && "
          "length(unique(sites)) == 5 && cost < 60;", "ok")[0, 0] == 1)
check("weber square centre and cost 2*sqrt(2)",
      np.allclose(val("[loc, cost] = weber([0 0; 0 1; 1 1; 1 0]);",
                      "loc"), [[0.5, 0.5]], atol=1e-9)
      and abs(val("[loc, cost] = weber([0 0; 0 1; 1 1; 1 0]);",
                  "cost")[0, 0] - 2 * np.sqrt(2)) < 1e-9)
check("weber dominant weight returns that demand point exactly",
      np.allclose(val("[loc, cost] = weber([0 0; 10 0], [3 1]);",
                      "loc"), [[0, 0]])
      and val("[loc, cost] = weber([0 0; 10 0], [3 1]);",
              "cost")[0, 0] == 10)
check("weber single point and weighted segment interior optimum at endpoint",
      np.allclose(val("[loc, cost] = weber([3 4]);", "loc"), [[3, 4]])
      and val("[loc, cost] = weber([3 4]);", "cost")[0, 0] == 0)
for _bad78 in ("[s, c] = pmedian([0 1; 1 0], 3);",
               "[s, c] = pmedian([0 -1; 1 0], 1);",
               "[s, c] = pmedian([0 1; 1 0], 1.5);",
               "[s, c] = pmedian([0 1; 1 0], 1, [1 1 1]);",
               "[loc, c] = weber([0 0; inf 1]);",
               "[loc, c] = weber([0 0; 1 1], [0 0]);",
               "[loc, c] = weber([0 0; 1 1], [1 -1]);"):
    try:
        run_source(_bad78)
        check(f"bad pmedian/weber rejected: {_bad78}", False)
    except (EvalError, ParseError):
        check(f"bad pmedian/weber rejected: {_bad78}", True)



# --- phase 79: priority queue + server vacations
check("priqueue nonpreemptive Cobham hand values",
      np.allclose(val("[tbl, rho] = priqueue([1 2], 4);", "tbl"),
                  [[1, 1, 4, 0.25, 0.25, 0.5, 0.25, 0.5],
                   [2, 2, 4, 0.5, 1.0, 1.25, 2.0, 2.5]])
      and val("[tbl, rho] = priqueue([1 2], 4);", "rho")[0, 0] == 0.75)
check("priqueue preemptive: high class sees only itself",
      np.allclose(val("[tbl, rho] = priqueue([1 2], 4, "
                      "'preemptive');", "tbl")[:, 4:6],
                  [[1 / 12, 1 / 3], [13 / 12, 4 / 3]]))
check("priqueue conservation sum rho_k Wq_k both disciplines",
      abs(val("[tbl, rho] = priqueue([1 2 1], [5 5 4]); "
              "s = sum(tbl(:,4) .* tbl(:,5));", "s")[0, 0]
          - val("[tbl, rho] = priqueue([1 2 1], [5 5 4], "
                "'preemptive'); s = sum(tbl(:,4) .* tbl(:,5));",
                "s")[0, 0]) < 1e-12)
check("priqueue single class reduces to mm1 waits",
      np.allclose(val("tbl = priqueue(2, 4);", "tbl")[0, 4:8],
                  [0.25, 0.5, 0.5, 1.0]))
check("vacqueue exponential vacation hand values",
      np.allclose(val("row = vacqueue(2, 4, 1);", "row"),
                  [[0.5, 1.25, 1.5, 2.5, 3.0, 1.0]]))
check("vacqueue deterministic vacation halves the residual",
      np.allclose(val("row = vacqueue(2, 4, 1, 0);", "row"),
                  [[0.5, 0.75, 1.0, 1.5, 2.0, 0.5]]))
check("vacqueue vanishing vacation recovers mm1",
      abs(val("row = vacqueue(2, 4, 1e-9, 0);", "row")[0, 1]
          - 0.25) < 1e-8)
for _bad79 in ("tbl = priqueue([3 3], 4);",
               "tbl = priqueue([1 2], [4 4 4]);",
               "tbl = priqueue([1 2], 4, 'bogus');",
               "tbl = priqueue([-1 2], 4);",
               "row = vacqueue(4, 4, 1);",
               "row = vacqueue(2, 4, 0);",
               "row = vacqueue(2, 4, 1, -1);"):
    try:
        run_source(_bad79)
        check(f"bad priqueue/vacqueue rejected: {_bad79}", False)
    except (EvalError, ParseError):
        check(f"bad priqueue/vacqueue rejected: {_bad79}", True)



# --- phase 80: age replacement + group replacement
_T80 = val("[T, g, gFail, R] = agerep(1000, 2, 100, 500);", "T")[0, 0]
_g80 = val("[T, g, gFail, R] = agerep(1000, 2, 100, 500);", "g")[0, 0]
check("agerep optimum beats run-to-failure and neighbours",
      0 < _T80 < 1000 and _g80 < 500 / (1000 * 0.886226925452758)
      and abs(val("[T, g, gFail] = agerep(1000, 2, 100, 500);",
                  "gFail")[0, 0]
              - 500 / (1000 * 0.886226925452758)) < 1e-9)
check("agerep rate matches independent numerical integration",
      abs(_g80 - (100 * np.exp(-(_T80 / 1000) ** 2)
                  + 500 * (1 - np.exp(-(_T80 / 1000) ** 2)))
          / np.trapz(
              np.exp(-(np.linspace(0, _T80, 200001) / 1000) ** 2),
              np.linspace(0, _T80, 200001))) < 1e-6)
check("agerep beta<=1 or cp>=cf means run to failure, T=Inf",
      val("[T, g, gFail] = agerep(1000, 1, 100, 500);", "T")[0, 0]
      == np.inf
      and val("[T, g] = agerep(1000, 0.5, 100, 500);", "g")[0, 0]
      > 0
      and val("[T, g] = agerep(1000, 2, 500, 500);", "T")[0, 0]
      == np.inf)
check("agerep cheaper planned replacement moves T earlier",
      val("T = agerep(1000, 2, 10, 500);", "T")[0, 0] < _T80
      < val("T = agerep(1000, 2, 400, 500);", "T")[0, 0])
check("grouprep hand renewal table and interior optimum T=2",
      val("[T, cost, tbl] = grouprep(100, [0.1 0.3 0.6], 2, 5);",
          "T")[0, 0] == 2
      and np.allclose(
          val("[T, cost, tbl] = grouprep(100, [0.1 0.3 0.6], 2, 5);",
              "tbl"),
          [[1, 250, 10], [2, 202.5, 41], [3, 245.16666666666666,
                                           107.1]]))
check("grouprep extremes: costly individual -> T=1, cheap -> T=3",
      val("T = grouprep(100, [0.1 0.3 0.6], 1, 10);", "T")[0, 0] == 1
      and val("T = grouprep(100, [0.1 0.3 0.6], 5, 1);",
              "T")[0, 0] == 3)
for _bad80 in ("T = agerep(0, 2, 100, 500);",
               "T = agerep(1000, -2, 100, 500);",
               "T = agerep(1000, 2, 0, 500);",
               "T = grouprep(0, [0.1 0.9], 2, 5);",
               "T = grouprep(100, [0.6 0.6], 2, 5);",
               "T = grouprep(100, [0.1 -0.1], 2, 5);",
               "T = grouprep(100, [0.1 0.9], -2, 5);"):
    try:
        run_source(_bad80)
        check(f"bad agerep/grouprep rejected: {_bad80}", False)
    except (EvalError, ParseError):
        check(f"bad agerep/grouprep rejected: {_bad80}", True)



# --- phase 81: (s,S) policy + periodic review
# independent brute force: IP uniform on {s+1..S}, net = IP - Pois(2)
import math as _math81
def _sscost81(s, S):
    pmf = [_math81.exp(-2) * 2 ** d / _math81.factorial(d)
           for d in range(60)]
    tot = 0.0
    for ip in range(s + 1, S + 1):
        tot += sum(max(ip - d, 0) * pmf[d] for d in range(60)) \
            + 9 * sum(max(d - ip, 0) * pmf[d] for d in range(60))
    return 10 * 2 / (S - s) + tot / (S - s)
_best81 = min((_sscost81(s, S), s, S)
              for s in range(-3, 16) for S in range(s + 1, s + 18))
check("sspolicy matches independent Poisson brute force",
      val("[s, S, cost] = sspolicy(2, 1, 10, 1, 9);", "s")[0, 0]
      == _best81[1]
      and val("[s, S, cost] = sspolicy(2, 1, 10, 1, 9);", "S")[0, 0]
      == _best81[2]
      and abs(val("[s, S, cost] = sspolicy(2, 1, 10, 1, 9);",
                  "cost")[0, 0] - _best81[0]) < 1e-9)
check("sspolicy K=0 L=0 is base stock s=-1 S=0 cost 0",
      val("[s, S, cost, ei, eb] = sspolicy(1, 0, 0, 1, 9);",
          "s")[0, 0] == -1
      and val("[s, S, cost] = sspolicy(1, 0, 0, 1, 9);",
              "S")[0, 0] == 0
      and val("[s, S, cost] = sspolicy(1, 0, 0, 1, 9);",
              "cost")[0, 0] == 0)
check("sspolicy costlier shortage raises s, costlier K widens S-s",
      val("s = sspolicy(2, 1, 10, 1, 99);", "s")[0, 0]
      > val("s = sspolicy(2, 1, 10, 1, 9);", "s")[0, 0]
      and (val("[s, S] = sspolicy(2, 1, 100, 1, 9);", "S")[0, 0]
           - val("[s, S] = sspolicy(2, 1, 100, 1, 9);", "s")[0, 0])
      > (val("[s, S] = sspolicy(2, 1, 1, 1, 9);", "S")[0, 0]
         - val("[s, S] = sspolicy(2, 1, 1, 1, 9);", "s")[0, 0]))
check("sspolicy expInv-expBack = mean IP - mean lead demand",
      abs((val("[s, S, c, ei, eb] = sspolicy(2, 1, 10, 1, 9);",
               "ei")[0, 0]
           - val("[s, S, c, ei, eb] = sspolicy(2, 1, 10, 1, 9);",
                 "eb")[0, 0])
          - ((1 + 9 + 1) / 2 - 2)) < 1e-9)
# periodic review: Phi(z) = 1 - hR/p = 0.9, protection sigma 3*sqrt(3)
from statistics import NormalDist as _ND81
_z81 = _ND81().inv_cdf(0.9)
_sp81 = 3 * _math81.sqrt(3)
_phi81 = _math81.exp(-0.5 * _z81 ** 2) / _math81.sqrt(2 * _math81.pi)
_es81 = _sp81 * (_phi81 - _z81 * 0.1)
check("periodicrev S, safety, shortage and cost by hand formulas",
      abs(val("[S, cost, safety, es, ai] = "
              "periodicrev(10, 3, 2, 1, 50, 1, 20);", "S")[0, 0]
          - (30 + _z81 * _sp81)) < 1e-9
      and abs(val("[S, cost, safety, es, ai] = "
                  "periodicrev(10, 3, 2, 1, 50, 1, 20);",
                  "es")[0, 0] - _es81) < 1e-9
      and abs(val("[S, cost, safety, es, ai] = "
                  "periodicrev(10, 3, 2, 1, 50, 1, 20);",
                  "cost")[0, 0]
              - (25 + (10 + _z81 * _sp81) + 20 * _es81 / 2)) < 1e-9)
check("periodicrev sigma=0 deterministic, longer R raises S",
      val("[S, cost, safety] = periodicrev(10, 0, 2, 1, 50, 1, 20);",
          "S")[0, 0] == 30
      and val("[S, cost] = periodicrev(10, 0, 2, 1, 50, 1, 20);",
              "cost")[0, 0] == 35
      and val("S = periodicrev(10, 3, 4, 1, 50, 1, 20);", "S")[0, 0]
      > val("S = periodicrev(10, 3, 2, 1, 50, 1, 20);", "S")[0, 0])
for _bad81 in ("s = sspolicy(0, 1, 10, 1, 9);",
               "s = sspolicy(2, -1, 10, 1, 9);",
               "s = sspolicy(2, 1, 10, 0, 9);",
               "S = periodicrev(10, 3, 0, 1, 50, 1, 20);",
               "S = periodicrev(10, -3, 2, 1, 50, 1, 20);",
               "S = periodicrev(10, 3, 2, 1, 50, 1, 0);"):
    try:
        run_source(_bad81)
        check(f"bad sspolicy/periodicrev rejected: {_bad81}", False)
    except (EvalError, ParseError):
        check(f"bad sspolicy/periodicrev rejected: {_bad81}", True)


# --- phase 82: ACF/PACF + ARIMA
# [1..6]: mean 3.5, ss 17.5, lag1 numerator 8.75, lag2 numerator 1
check("acf hand values and white-noise bound",
      np.allclose(val("[r, b] = acf([1 2 3 4 5 6], 3);", "r"),
                  [[1, 0.5, 1 / 17.5, -19 / 70]])
      and abs(val("[r, b] = acf([1 2 3 4 5 6], 3);", "b")[0, 0]
              - 1.96 / np.sqrt(6)) < 1e-12)
check("pacf Durbin-Levinson hand values",
      np.allclose(val("r = pacf([1 2 3 4 5 6], 2);", "r"),
                  [[1, 0.5, (1 / 17.5 - 0.25) / 0.75]]))
check("acf of alternating series is negative at lag 1",
      val("r = acf([1,-1,1,-1,1,-1,1,-1], 1);", "r")[0, 1] < -0.8)
check("arima AR(1) noiseless recovers c=2 phi=0.5, fc -> 4",
      np.allclose(val("x = zeros(1,20); "
                      "for i = 2:20, x(i) = 2 + 0.5*x(i-1); end; "
                      "[fc, coef, sigma] = arima(x, 1, 0, 0, 3);",
                      "coef"), [[2, 0.5]], atol=1e-9)
      and abs(val("x = zeros(1,20); "
                  "for i = 2:20, x(i) = 2 + 0.5*x(i-1); end; "
                  "[fc, coef] = arima(x, 1, 0, 0, 3);",
                  "fc")[0, 2] - 4) < 1e-4)
check("arima d=1 drift forecasts 7 8 9, d=2 quadratic continues",
      np.allclose(val("fc = arima([1 2 3 4 5 6], 0, 1, 0, 3);",
                      "fc"), [[7, 8, 9]])
      and np.allclose(
          val("fc = arima([1 4 9 16 25 36], 0, 2, 0, 2);", "fc"),
          [[49, 64]]))
check("arima MA(1) seeded recovery theta near 0.6",
      abs(val("rng(42); e = randn(1,400); "
              "y = e(2:end) - 0.6*e(1:end-1); "
              "[fc, coef] = arima(y, 0, 0, 1, 2);",
              "coef")[0, 1] - 0.6) < 0.1)
check("arima AIC prefers true AR(1) over white noise on AR data",
      val("rng(3); e = randn(1,300); x = zeros(1,300); "
          "for i = 2:300, x(i) = 0.8*x(i-1) + e(i); end; "
          "[fc, coef, sigma, aic] = arima(x, 1, 0, 0);",
          "aic")[0, 0]
      < val("rng(3); e = randn(1,300); x = zeros(1,300); "
            "for i = 2:300, x(i) = 0.8*x(i-1) + e(i); end; "
            "[fc, coef, sigma, aic] = arima(x, 0, 0, 0);",
            "aic")[0, 0])
for _bad82 in ("r = acf([1 1 1 1]);",
               "r = acf([1 2 3], 5);",
               "r = pacf([1 2]);",
               "fc = arima([1 2 3 4 5], 1, 3, 0);",
               "fc = arima([1 2 3 4 5], -1, 0, 0);",
               "fc = arima([1 2 3 4 5], 3, 0, 3);"):
    try:
        run_source(_bad82)
        check(f"bad acf/pacf/arima rejected: {_bad82}", False)
    except (EvalError, ParseError):
        check(f"bad acf/pacf/arima rejected: {_bad82}", True)


# --- phase 83: DOE full factorial + N-way ANOVA
check("fullfact MATLAB order, first factor fastest",
      np.array_equal(val("D = fullfact([2 3]);", "D"),
                     [[1, 1], [2, 1], [1, 2], [2, 2],
                      [1, 3], [2, 3]]))
check("ff2n(3) is 8x3 -1/+1 with orthogonal columns",
      val("D = ff2n(3);", "D").shape == (8, 3)
      and np.allclose(val("D = ff2n(3); G = D' * D;", "G"),
                      8 * np.eye(3))
      and np.array_equal(val("D = ff2n(2);", "D"),
                         [[-1, -1], [1, -1], [-1, 1], [1, 1]]))
# y = 10 + 2 x1 + 3 x2, reps differ by 1: SS X1 32, X2 72,
# interaction 0, error 2 on 4 df (hand-computed)
_src83 = ("D = [ff2n(2); ff2n(2)]; "
          "y = 10 + 2*D(:,1) + 3*D(:,2) "
          "+ [0.5;-0.5;0.5;-0.5;-0.5;0.5;-0.5;0.5]; "
          "[p, tbl, stats] = anovan(y, D);")
_tbl83 = val(_src83, "tbl")
check("anovan 2^2 replicated SS/df by hand, interaction p=1",
      [row[0] for row in _tbl83.data]
      == ["Source", "X1", "X2", "X1*X2", "Error", "Total"]
      and np.allclose([_tbl83.data[i][1][0, 0] for i in range(1, 6)],
                      [32, 72, 0, 2, 106])
      and np.allclose([_tbl83.data[i][2][0, 0] for i in range(1, 6)],
                      [1, 1, 1, 4, 7])
      and val(_src83, "p")[0, 2] == 1
      and val(_src83, "p")[0, 0] < 0.01
      and abs(val(_src83, "stats").data[0][0]["s"][0, 0]
              - np.sqrt(0.5)) < 1e-12)
check("anovan unreplicated 2^3 pools X1*X2*X3 as error",
      [row[0] for row in val(
          "D = ff2n(3); y = 5 + D(:,1) + [0.1;-0.1;0.2;-0.2;"
          "0.15;-0.15;0.05;-0.05]; [p, tbl] = anovan(y, D);",
          "tbl").data]
      == ["Source", "X1", "X2", "X3", "X1*X2", "X1*X3",
          "X2*X3", "Error", "Total"]
      and val("D = ff2n(3); y = 5 + 3*D(:,1) + 0.1*D(:,2); "
              "[p, tbl] = anovan(y, D);", "p").shape == (1, 6))
check("anovan agrees with anova2 on a balanced 2-factor layout",
      abs(val("y = [10 14; 11 15; 12 16; 13 17]; "
              "[p, tbl] = anova2(y, 2);", "p")[0, 0]
          - val("D = [ff2n(2); ff2n(2)]; "
                "[p, tbl] = anovan([10;12;14;16;11;13;15;17], D);",
                "p")[0, 1]) < 1e-9)
for _bad83 in ("D = fullfact([2 1]);",
               "D = ff2n(0);",
               "D = ff2n(17);",
               "[p, tbl] = anovan([1 2 3], [1 1; 1 2; 2 1]);",
               "[p, tbl] = anovan([1 2], [1; 2]);"):
    try:
        run_source(_bad83)
        check(f"bad fullfact/ff2n/anovan rejected: {_bad83}", False)
    except (EvalError, ParseError):
        check(f"bad fullfact/ff2n/anovan rejected: {_bad83}", True)

# --- phase 84: response surface RSM + sequential optimisation
check("ccdesign(2) rotatable alpha sqrt(2), 4+4+3 rows",
      val("D = ccdesign(2);", "D").shape == (11, 2)
      and abs(np.max(np.abs(val("D = ccdesign(2);", "D")))
              - np.sqrt(2)) < 1e-12
      and np.allclose(val("D = ccdesign(2);", "D")[:4],
                      [[-1, -1], [1, -1], [-1, 1], [1, 1]])
      and np.allclose(val("D = ccdesign(2);", "D")[8:], 0))
check("ccdesign face/inscribed stay in [-1,1], center [nf nc]",
      np.max(np.abs(val(
          "D = ccdesign(3, 'type', 'face');", "D"))) == 1
      and abs(np.max(np.abs(val(
          "D = ccdesign(2, 'type', 'inscribed');", "D"))) - 1) < 1e-12
      and abs(val("D = ccdesign(2, 'type', 'inscribed');",
                  "D")[0, 0] + 1 / np.sqrt(2)) < 1e-12
      and val("D = ccdesign(2, 'center', [2 1]);", "D").shape
      == (11, 2)
      and np.allclose(val("D = ccdesign(2, 'center', [2 1]);",
                          "D")[4:6], 0))
check("bbdesign(3) 12 edge runs + 3 centres, no cube corner",
      val("D = bbdesign(3);", "D").shape == (15, 3)
      and np.allclose(np.sum(np.abs(val("D = bbdesign(3);", "D")),
                             axis=1)[:12], 2)
      and np.allclose(np.sum(val("D = bbdesign(3);", "D"),
                             axis=0), 0))
_src84 = ("X = ccdesign(2); "
          "y = 10 + 2*X(:,1) - 3*X(:,2) - X(:,1).^2 "
          "- 2*X(:,2).^2 + 0.5*X(:,1).*X(:,2); "
          "mdl = rsmfit(X, y);")
check("rsmfit recovers exact quadratic, stationary maximum",
      np.allclose(val(_src84 + " c = mdl.Coefficients;", "c"),
                  [[10], [2], [-3], [-1], [-2], [0.5]], atol=1e-9)
      and abs(val(_src84 + " r = mdl.RSquared;", "r")[0, 0] - 1)
      < 1e-12
      and np.allclose(val(_src84 + " xs = mdl.StationaryPoint;",
                          "xs"),
                      [[0.8387096774, -0.6451612903]], atol=1e-9)
      and val(_src84 + " s = mdl.Nature;", "s") == "maximum"
      and np.all(val(_src84 + " e = mdl.Eigenvalues;", "e") < 0))
check("rsmpredict at centre and stationary point",
      np.allclose(val(_src84 + " yh = rsmpredict(mdl, [0 0; 1 0]);",
                      "yh"), [[10], [11]], atol=1e-9)
      and abs(val(_src84
                  + " yh = rsmpredict(mdl, mdl.StationaryPoint);",
                  "yh")[0, 0]
              - val(_src84 + " p = mdl.PredictedStationary;",
                    "p")[0, 0]) < 1e-9)
check("rsmfit saddle nature from mixed eigenvalues",
      val("X = ccdesign(2); mdl = rsmfit(X, X(:,1).^2 - X(:,2).^2);"
          " s = mdl.Nature;", "s") == "saddle")
check("steepest ascent direction 3-4-5, path and descent",
      np.allclose(val("[path, dir, coef] = steepest(ff2n(2), "
                      "[0;6;8;14], 'Step', 2, 'Steps', 3);", "dir"),
                  [[0.6, 0.8]])
      and np.allclose(val("[path, dir] = steepest(ff2n(2), "
                          "[0;6;8;14], 'Step', 2, 'Steps', 3);",
                          "path"),
                      [[0, 0], [1.2, 1.6], [2.4, 3.2],
                       [3.6, 4.8]])
      and np.allclose(val("[path, dir] = steepest(ff2n(2), "
                          "[0;6;8;14], 'Direction', 'descent');",
                          "dir"), [[-0.6, -0.8]]))
for _bad84 in ("D = ccdesign(0);",
               "D = ccdesign(2, 'type', 'bogus');",
               "D = bbdesign(2);",
               "mdl = rsmfit(ff2n(2), [1;2;3;4]);",
               "mdl = rsmfit(ccdesign(2), [1;2;3]);",
               "yh = rsmpredict(3, [0 0]);",
               "path = steepest(ff2n(2), [1;1;1;1]);",
               "path = steepest(ff2n(2), [0;6;8;14], 'Step', -1);"):
    try:
        run_source(_bad84)
        check(f"bad RSM rejected: {_bad84}", False)
    except (EvalError, ParseError):
        check(f"bad RSM rejected: {_bad84}", True)

# --- phase 85: six sigma pareto/histogram/multivariate capability
check("pareto descending with cumulative percent and labels",
      np.allclose(val("[s, c, lab] = pareto([10 40 25 15 10]);",
                      "s"), [[40, 25, 15, 10, 10]])
      and np.allclose(val("[s, c] = pareto([40 25 15 10 10]);",
                          "c"), [[40, 65, 80, 90, 100]])
      and val("[s, c, lab] = pareto([10 40 25], {'a','b','c'});",
              "lab").data == [["b", "c", "a"]]
      and any("80.0%" in line for line in run_source(
          "[s, c] = pareto([40 25 15 10 10]);").output))
check("histogram counts/edges Sturges and BinWidth, text drawn",
      np.allclose(val("[n, e] = histogram([1 1 2 2 2 3 3 4], 4);",
                      "n"), [[2, 3, 2, 1]])
      and np.allclose(val("[n, e] = histogram([1 1 2 2 2 3 3 4]);",
                          "e"), [[1, 1.75, 2.5, 3.25, 4]])
      and np.allclose(val(
          "n = histogram([1 1 2 2 2 3 3 4], 'BinWidth', 1);", "n"),
          [[2, 3, 2, 1]])
      and len(run_source("histogram([1 2 3], 2);").output) == 2
      and run_source("n = histcounts([1 2 3], 2);").output == [])
check("dpmo and sigma level textbook anchors",
      val("d = dpmo(34, 10000, 10);", "d")[0, 0] == 340
      and abs(val("s = sigmalevel(3.4);", "s")[0, 0] - 6) < 0.001
      and abs(val("s = sigmalevel(66807);", "s")[0, 0] - 3) < 0.001)
# orthogonal +/-sqrt(3)/2 columns: mean 0, sample var 1, cov 0,
# so Cp=Cpk=1 and yield=(2*Phi(3)-1)^2 by hand
_src85 = ("a = sqrt(3)/2; X = [-a,-a; -a,a; a,-a; a,a]; "
          "mdl = mcapability(X, [-3,-3], [3,3]);")
check("mcapability independent exact Cp/Cpk/yield/DPMO",
      np.allclose(val(_src85 + " c = mdl.Cpk;", "c"), [[1, 1]],
                  atol=1e-12)
      and abs(val(_src85 + " y = mdl.Yield;", "y")[0, 0]
              - 0.9973002039367398 ** 2) < 1e-9
      and abs(val(_src85 + " d = mdl.DPMO;", "d")[0, 0]
              - 5392.303227737205) < 1e-6
      and abs(val(_src85 + " s = mdl.SigmaLevel;", "s")[0, 0]
              - 4.049601656490468) < 1e-9)
check("mcapability one-sided NaN spec",
      val("a = sqrt(3)/2; X = [-a,-a; -a,a; a,-a; a,a]; "
          "mdl = mcapability(X, [NaN,-3], [3,3]); y = mdl.Yield;",
          "y")[0, 0] > val(_src85 + " y = mdl.Yield;", "y")[0, 0])
for _bad85 in ("[s, c] = pareto([0 0]);",
               "[s, c] = pareto([1 -2]);",
               "[s, c, l] = pareto([1 2], {'a'});",
               "n = histogram([1 2], 0);",
               "n = histogram([1 2], 'BinWidth', -1);",
               "d = dpmo(11, 10, 1);",
               "s = sigmalevel(1000000);",
               "mdl = mcapability([1 2; 3 4], [-3,-3], [3,3]);",
               "a = sqrt(3)/2; X = [-a,-a; -a,-a; a,a; a,a]; "
               "mdl = mcapability(X, [-3,-3], [3,3]);"):
    try:
        run_source(_bad85)
        check(f"bad six-sigma rejected: {_bad85}", False)
    except (EvalError, ParseError):
        check(f"bad six-sigma rejected: {_bad85}", True)

# --- phase 86: subplot / multiple figures / legend
_out86 = run_source(
    "subplot(1,2,1); plot([1 2]); title('Left'); "
    "subplot(1,2,2); plot([2 1]); title('Right'); "
    "sgtitle('Both');").output
check("subplot side by side with sgtitle and per-panel titles",
      _out86[0] == "Both"
      and any("Left" in line and "Right" in line
              for line in _out86)
      and sum(line.count("+---") for line in _out86) == 2)
check("subplot compact code and panel replacement without hold",
      any("Only" in line for line in run_source(
          "subplot(221); plot([1 2]); title('Gone'); "
          "plot([2 1]); title('Only');").output)
      and not any("Gone" in line for line in run_source(
          "subplot(221); plot([1 2]); title('Gone'); "
          "plot([2 1]); title('Only');").output))
check("multiple figures print in number order, gcf tracks",
      val("figure(5); n = gcf();", "n")[0, 0] == 5
      and val("n = figure(); m = figure();", "m")[0, 0]
      == val("n = figure(); m = figure();", "n")[0, 0] + 1
      and len(run_source(
          "figure(2); plot([3 1]); title('Two'); "
          "figure(1); plot([1 2]); title('One');").output) > 30)
check("close discards without printing, close all too",
      run_source("figure(1); plot([1 2]); close(1);").output == []
      and run_source("plot([1 2]); figure(); plot([2 1]); "
                     "close('all');").output == []
      and run_source("plot([1 2]); clf();").output == [])
check("legend labels with markers, off removes, cell form",
      run_source("plot([1 2]); hold('on'); plot([2 1]); "
                 "legend('up', 'down');").output[-2:]
      == ["  * up", "  o down"]
      and not any("up" in line for line in run_source(
          "plot([1 2]); legend('up'); legend('off');").output)
      and run_source("plot([1 2]); legend({'solo'});")
      .output[-1] == "  * solo")
# subplot + legend survive into SVG as nested panels
import tempfile as _tf86
with _tf86.TemporaryDirectory() as _d86:
    _f86 = os.path.join(_d86, "sub.svg")
    run_source("subplot(1,2,1); plot([1 2]); legend('up'); "
               "subplot(1,2,2); plot([2 1]); sgtitle('Both'); "
               f"saveas('{_f86}');")
    _svg86 = open(_f86, encoding="utf-8").read()
check("saveas SVG nests subplot panels with legend and sgtitle",
      _svg86.count("<svg") == 3 and "Both" in _svg86
      and ">up<" in _svg86)
for _bad86 in ("subplot(2,2,5);",
               "subplot(0,2,1);",
               "subplot(2,2);",
               "figure(0);",
               "figure(1.5);",
               "close(9);",
               "close('bogus');",
               "legend(3);",
               "sgtitle(3);"):
    try:
        run_source(_bad86)
        check(f"bad figure/subplot rejected: {_bad86}", False)
    except (EvalError, ParseError):
        check(f"bad figure/subplot rejected: {_bad86}", True)

# --- phase 87: save/load .mat (Taraz format)
import tempfile as _tf87
with _tf87.TemporaryDirectory() as _d87:
    _f87 = os.path.join(_d87, "ws.mat")
    run_source(
        "A = [1 NaN Inf; -Inf 2.5 3]; z = 1 + 2i; lg = [true false]; "
        "ch = 'abc'; st = string('hi'); ms = missing; "
        "C = {1, 'a', {2}}; S = struct('a', 1, 'b', 'x'); "
        "T = table([1;2], {'a';'b'}, 'VariableNames', {'n','s'}); "
        "dt = datetime(2026, 1, 2); du = days(3); "
        "m = containers.Map(); m('k') = 7; "
        "h = @(t) t^2 + A(1,1); g = @sqrt; "
        f"save('{_f87}');")
    _env87 = run_source(
        f"load('{_f87}'); q = h(3); r = g(16); mv = m('k');").env
    check("save/load round-trips every value type exactly",
          _env87["A"][0, 0] == 1 and np.isnan(_env87["A"][0, 1])
          and np.isinf(_env87["A"][0, 2])
          and _env87["z"][0, 0] == 1 + 2j
          and _env87["lg"].dtype == bool
          and _env87["ch"] == "abc"
          and _env87["st"].data == [["hi"]]
          and _env87["ms"].data == [[None]]
          and _env87["C"].data[0][2].data[0][0][0, 0] == 2
          and _env87["S"].data[0][0]["b"] == "x"
          and _env87["T"].names == ["n", "s"]
          and _env87["dt"].data == [[739984.0]]
          and _env87["du"].data == [[3.0]]
          and _env87["q"][0, 0] == 10 and _env87["r"][0, 0] == 4
          and _env87["mv"][0, 0] == 7)
    check("load with output returns struct, named load is selective",
          val(f"S = load('{_f87}', 'ch'); x = S.ch;", "x") == "abc"
          and "A" not in run_source(f"load('{_f87}', 'ch');").env)
    run_source(f"extra = 5; save {_f87} extra -append;")
    check("command-syntax save with -append keeps old variables",
          val(f"S = load('{_f87}'); x = S.extra;", "x")[0, 0] == 5
          and val(f"load {_f87} extra;", "extra")[0, 0] == 5)
    check("whos('-file') lists without loading",
          any(line.startswith("extra") for line in run_source(
              f"whos('-file', '{_f87}');").output)
          and "extra" not in run_source(
              f"whos('-file', '{_f87}');").env)
    _bad87 = os.path.join(_d87, "bad.mat")
    open(_bad87, "wb").write(b"MATLAB 5.0 MAT-file, Platform: GLNXA64")
    for _src87 in (f"load('{_bad87}');",
                   f"load('{_d87}/nope.mat');",
                   f"save('{_f87}', 'undefined_var');",
                   f"load('{_f87}', 'undefined_var');",
                   f"save('{_f87}', '-v7.3');"):
        try:
            run_source(_src87)
            check(f"bad save/load rejected: {_src87}", False)
        except (EvalError, ParseError):
            check(f"bad save/load rejected: {_src87}", True)

# --- phase 88: diary / echo / format
check("format long/bank/rat/hex/shortE change display, short restores",
      run_source("format long; disp(pi);").output
      == ["3.14159265358979"]
      and run_source("format bank; disp(1/3);").output == ["0.33"]
      and run_source("format rat; disp(355/113);").output == ["355/113"]
      and run_source("format hex; disp(1);").output
      == ["3ff0000000000000"]
      and run_source("format shortE; disp(12345);").output
      == ["1.2345e+04"]
      and run_source("format long; format short; disp(pi);").output
      == ["3.14159"]
      and val("format long; s = format;", "s") == "long")
_r88 = ReplSession()
_r88.feed("format loose")
check("format loose blanks the echo, compact restores it",
      _r88.feed("x = 2") == ["x =\n\n    2\n"]
      and _r88.feed("format compact") == []
      and _r88.feed("x = 3") == ["x =\n    3"])
check("echo on prints script lines before they run, echo off stops",
      run_source("echo on\nx = 1;\ndisp(x)\necho off\ny = 2;").output
      == ["x = 1;", "disp(x)", "1", "echo off"]
      and val("s = echo;", "s") == "off")
import tempfile as _tf88
with _tf88.TemporaryDirectory() as _d88:
    _log88 = os.path.join(_d88, "log.txt")
    _r88b = ReplSession()
    _r88b.feed(f"diary('{_log88}')")
    _r88b.feed("x = 2 + 3")
    _r88b.feed("disp('hello')")
    _r88b.feed("diary off")
    _r88b.feed("y = 9")
    _diary88 = open(_log88, encoding="utf-8").read()
check("diary mirrors input and output, stops at diary off",
      ">> x = 2 + 3" in _diary88 and "x =\n    5" in _diary88
      and "hello" in _diary88 and "y = 9" not in _diary88)
for _bad88 in ("format bogus;", "echo sideways;",
               "diary('a', 'b');", "format(3);"):
    try:
        run_source(_bad88)
        check(f"bad diary/echo/format rejected: {_bad88}", False)
    except (EvalError, ParseError):
        check(f"bad diary/echo/format rejected: {_bad88}", True)

# --- phase 89: debugger dbstop/dbcont in the REPL
def _debug_session(lines):
    it = iter(lines)
    prompts, printed = [], []

    def read(prompt):
        prompts.append(prompt)
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None
    rc = run_repl(input_fn=read, print_fn=printed.append,
                  interactive=False)
    return rc, prompts, printed


_rc89, _pr89, _out89 = _debug_session(
    ["function y = f(x)", "y = x + 1;", "y = y * 10;", "end",
     "dbstop in f at 2", "z = f(3)", "x", "dbstep", "y", "dbcont",
     "z", "exit"])
check("dbstop pauses at K>>, inspect locals, dbstep, dbcont",
      _rc89 == 0 and _pr89.count("K>> ") == 4
      and any("توقف در f خط 2" in line for line in _out89)
      and "ans =\n    3" in _out89
      and any("توقف در f خط 3 (dbstep)" in line for line in _out89)
      and "ans =\n    4" in _out89 and "z =\n    40" in _out89)
_rc89, _pr89, _out89 = _debug_session(
    ["function y = g(x)", "y = x + undefined_var;", "end",
     "dbstop if error", "z = g(1)", "dbstack", "x", "dbquit",
     "w = 5", "exit"])
check("dbstop if error pauses, dbstack shows frame, dbquit unwinds",
      _rc89 == 0 and any("error:" in line for line in _out89)
      and any(line.startswith("g خط 2") for line in _out89)
      and "ans =\n    1" in _out89 and "w =\n    5" in _out89)
_rc89, _pr89, _out89 = _debug_session(
    ["function y = h(x)", "y = x * 2;", "end",
     "dbstop in h at 2 if x>10", "a = h(3)", "b = h(20)",
     "dbcont", "dbclear all", "dbstatus", "exit"])
check("conditional breakpoint fires only when the condition holds",
      _rc89 == 0 and _pr89.count("K>> ") == 1
      and "a =\n    6" in _out89 and "b =\n    40" in _out89
      and "نقطهٔ توقفی نیست" in _out89)
check("script-mode breakpoint is noted, execution continues",
      any("نقطهٔ توقف" in line for line in run_source(
          "function y = f(x)\n y = x + 1;\nend\n"
          "dbstop in f at 2; z = f(3);").output)
      and val("function y = f(x)\n y = x + 1;\nend\n"
              "dbstop in f at 2; z = f(3);", "z")[0, 0] == 4
      and val("dbstop in f at 2; s = dbstatus; n = s.line;",
              "n")[0, 0] == 2)
for _bad89 in ("dbstop;", "dbstop in f;", "dbstop in f at 0;",
               "dbstop if warning;", "dbclear;", "dbcont;",
               "dbstep;", "dbquit;"):
    try:
        run_source(_bad89)
        check(f"bad debugger call rejected: {_bad89}", False)
    except (EvalError, ParseError):
        check(f"bad debugger call rejected: {_bad89}", True)



# --- phase 90: matlab.unittest base (TestCase, verify*, runtests)
_T90 = (
    "classdef CalcTest < matlab.unittest.TestCase\n"
    " properties\n  base = 0\n  setups = 0\n end\n"
    " methods (TestClassSetup)\n"
    "  function classSetup(testCase)\n   testCase.base = 40;\n"
    "  end\n end\n"
    " methods (TestMethodSetup)\n"
    "  function methodSetup(testCase)\n"
    "   testCase.setups = testCase.setups + 1;\n  end\n end\n"
    " methods (Test)\n"
    "  function testAdd(testCase)\n"
    "   testCase.verifyEqual(testCase.base + 2, 42);\n"
    "   testCase.verifyEqual(testCase.setups, 1);\n  end\n"
    "  function testSecond(testCase)\n"
    "   testCase.verifyEqual(testCase.setups, 2);\n  end\n"
    " end\nend\n")
_r90 = run_source(_T90 + "r = runtests('CalcTest');")
check("unittest class/method setup state, result struct, summary",
      [d["Name"] for d in _r90.env["r"].data[0]]
      == ["CalcTest/testAdd", "CalcTest/testSecond"]
      and all(bool(d["Passed"].flat[0])
              and d["Duration"].flat[0] >= 0
              for d in _r90.env["r"].data[0])
      and _r90.env["r"].fields == ["Name", "Passed", "Failed",
                                   "Incomplete", "Duration",
                                   "Details"]
      and any("2 گذشت، 0 شکست" in line for line in _r90.output))
_T90B = (
    "classdef MixTest < matlab.unittest.TestCase\n"
    " methods (Test)\n"
    "  function testVerifyContinues(testCase)\n"
    "   testCase.verifyEqual(1, 2);\n"
    "   testCase.verifyTrue(false);\n"
    "   testCase.verifyEqual(3, 3);\n  end\n"
    "  function testAssertStops(testCase)\n"
    "   testCase.assertEqual(1, 2);\n"
    "   testCase.verifyEqual(1, 2);\n  end\n"
    "  function testAssume(testCase)\n"
    "   testCase.assumeTrue(false);\n"
    "   testCase.verifyEqual(1, 2);\n  end\n"
    "  function testError(testCase)\n   error('boom');\n  end\n"
    " end\nend\n")
_r90 = run_source(_T90B + "r = runtests('MixTest');").env["r"]
_d90 = {d["Name"].split("/")[1]: d for d in _r90.data[0]}
check("verify records and continues, assert stops, assume incomplete",
      bool(_d90["testVerifyContinues"]["Failed"].flat[0])
      and _d90["testVerifyContinues"]["Details"].count("verify") == 2
      and bool(_d90["testAssertStops"]["Failed"].flat[0])
      and "assertEqual" in _d90["testAssertStops"]["Details"]
      and "verifyEqual" not in _d90["testAssertStops"]["Details"]
      and bool(_d90["testAssume"]["Incomplete"].flat[0])
      and not bool(_d90["testAssume"]["Failed"].flat[0])
      and bool(_d90["testError"]["Failed"].flat[0])
      and "boom" in _d90["testError"]["Details"])
_T90C = (
    "classdef QualTest < matlab.unittest.TestCase\n"
    " methods (Test)\n"
    "  function testQualifications(testCase)\n"
    "   testCase.verifyEqual(1.001, 1, 'AbsTol', 0.01);\n"
    "   testCase.verifyEqual(101, 100, 'RelTol', 0.02);\n"
    "   testCase.verifyEqual([1 NaN], [1 NaN]);\n"
    "   testCase.verifyNotEqual(1, true);\n"
    "   testCase.verifyEqual({1, 'a'}, {1, 'a'});\n"
    "   testCase.verifyFalse(false);\n"
    "   testCase.verifyEmpty([]);\n"
    "   testCase.verifyNotEmpty([1]);\n"
    "   testCase.verifySize(zeros(2, 3), [2 3]);\n"
    "   testCase.verifyLength([1 2 3], 3);\n"
    "   testCase.verifyClass(1, 'double');\n"
    "   testCase.verifySubstring('taraz', 'ara');\n"
    "   testCase.verifyGreaterThan(3, 2);\n"
    "   testCase.verifyLessThanOrEqualTo(2, 2);\n"
    "   testCase.verifyError(@() error('taraz:x', 'bad'),"
    " 'taraz:x');\n"
    "  end\n end\nend\n")
check("verify tolerances, NaN, logical class, size/class/error",
      all(bool(d["Passed"].flat[0]) for d in
          run_source(_T90C + "r = runtests('QualTest');")
          .env["r"].data[0]))
check("runtests() runs every defined test class, filter by method",
      len(run_source(_T90 + _T90C + "r = runtests();")
          .env["r"].data[0]) == 3
      and [d["Name"] for d in run_source(
          _T90 + "r = runtests('CalcTest/testAdd');")
          .env["r"].data[0]] == ["CalcTest/testAdd"])
check("assertSuccess passes clean results, gates on failure",
      run_source(_T90 + "assertSuccess(runtests('CalcTest'));")
      is not None)
try:
    run_source(_T90B + "assertSuccess(runtests('MixTest'));")
    check("assertSuccess raises on failed/incomplete", False)
except EvalError as _e90:
    check("assertSuccess raises on failed/incomplete",
          "testVerifyContinues" in str(_e90))
check("isa TestCase, methods/ismethod list verifyEqual",
      np.allclose(val(_T90 + "t = CalcTest();"
                      " r = [isa(t, 'matlab.unittest.TestCase'),"
                      " ismethod(t, 'verifyEqual'),"
                      " ismethod(t, 'testAdd')];", "r"),
                  [[1, 1, 1]])
      and "verifyEqual" in [row[0] for row in
                            val(_T90 + "r = methods('CalcTest');",
                                "r").data])
import tempfile as _tf90
with _tf90.TemporaryDirectory() as _d90dir:
    with open(os.path.join(_d90dir, "FileTest.m"), "w",
              encoding="utf-8") as _f90:
        _f90.write(
            "classdef FileTest < matlab.unittest.TestCase\n"
            " methods (Test)\n"
            "  function testFile(testCase)\n"
            "   testCase.verifyEqual(eoq(10000, 50, 2),"
            " 707.1067811865476, 'AbsTol', 1e-9);\n"
            "  end\n end\nend\n")
    _r90 = run_source(
        f"addpath('{_d90dir}'); r = runtests('FileTest');")
check("runtests loads a test class file from the search path",
      bool(_r90.env["r"].data[0][0]["Passed"].flat[0]))
_T90D = (
    "global T90COUNT; T90COUNT = 0;\n"
    "classdef TeardownTest < matlab.unittest.TestCase\n"
    " methods (TestMethodTeardown)\n"
    "  function tear(testCase)\n"
    "   global T90COUNT; T90COUNT = T90COUNT + 1;\n  end\n end\n"
    " methods (Test)\n"
    "  function testBoom(testCase)\n   error('x');\n  end\n"
    " end\nend\n"
    "r = runtests('TeardownTest'); n = T90COUNT;\n")
check("method teardown runs even when the test errors",
      val(_T90D, "n")[0, 0] == 1
      and bool(val(_T90D, "r").data[0][0]["Failed"].flat[0]))
_T90E = (
    "classdef BrokenSetupTest < matlab.unittest.TestCase\n"
    " methods (TestClassSetup)\n"
    "  function setup(testCase)\n   error('no fixture');\n"
    "  end\n end\n"
    " methods (Test)\n"
    "  function testA(testCase)\n"
    "   testCase.verifyTrue(true);\n  end\n"
    "  function testB(testCase)\n"
    "   testCase.verifyTrue(true);\n  end\n"
    " end\nend\n")
_r90 = run_source(_T90E + "r = runtests('BrokenSetupTest');").env["r"]
check("class setup failure fails every test with the reason",
      len(_r90.data[0]) == 2
      and all(bool(d["Failed"].flat[0])
              and "no fixture" in d["Details"]
              for d in _r90.data[0]))
check("subclass override of verifyEqual wins over the builtin",
      all(bool(d["Passed"].flat[0]) for d in run_source(
          "classdef OverrideTest < matlab.unittest.TestCase\n"
          " methods\n"
          "  function verifyEqual(testCase, a, b)\n  end\n end\n"
          " methods (Test)\n"
          "  function testIt(testCase)\n"
          "   testCase.verifyEqual(1, 2);\n  end\n end\nend\n"
          "r = runtests('OverrideTest');").env["r"].data[0]))
for _bad90 in ("runtests('NoSuchTest');",
               "classdef P\nend\nruntests('P');",
               "classdef P\n methods (Test)\n"
               "  function t(obj)\n  end\n end\nend\n",
               _T90 + "t = CalcTest(); t.verifyEqual(1, 2);",
               "assertSuccess(3);",
               "runtests(3);",
               _T90 + "runtests('CalcTest/nope');"):
    try:
        run_source(_bad90)
        check(f"bad unittest use rejected: {_bad90[:30]}", False)
    except (EvalError, ParseError):
        check(f"bad unittest use rejected: {_bad90[:30]}", True)


# --- phase 91: IE course examples chapter by chapter in README
_readme91 = open(os.path.join(_here49, "README.md"),
                 encoding="utf-8").read()
_blocks91 = _re50.findall(r"```taraz\n(.*?)```", _readme91, _re50.S)
check("README IE examples: 12 chapter blocks, every one runs",
      len(_blocks91) >= 12
      and all(run_source(_b91) is not None for _b91 in _blocks91)
      and all(_b91.count("assert(") >= 2 for _b91 in _blocks91))
check("README IE examples: chapters 1-12 in curriculum order",
      all(f"### {n}." in _readme91 for n in range(1, 13))
      and all(_w91 in _readme91 for _w91 in
              ("Inventory control", "Queueing theory",
               "Project scheduling", "Production planning",
               "Operations research", "Demand forecasting",
               "Quality control", "Reliability",
               "Decision analysis", "Simulation",
               "Design of experiments")))

# --- phase 92: seeded fuzz of expressions and matrices
# The expected value is computed in Python while the expression
# tree is generated, independently of the interpreter; the seed
# is fixed so a failure reproduces exactly.
import random as _random92


def _fuzz_expr(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        v = rng.choice([0, 1, 2, 3, 5, 0.5, 1.5, -2, -0.25, 10])
        return repr(v), float(v)
    kind = rng.choice(["+", "-", "*", "/", "neg", "abs", "sqrt",
                       "sin", "cos", "sq", "min", "max"])
    if kind in ("neg", "abs", "sqrt", "sin", "cos", "sq"):
        s, v = _fuzz_expr(rng, depth - 1)
        if kind == "neg":
            return f"(-({s}))", -v
        if kind == "abs":
            return f"abs({s})", abs(v)
        if kind == "sqrt":
            return f"sqrt(abs({s}))", abs(v) ** 0.5
        if kind == "sin":
            return f"sin({s})", float(np.sin(v))
        if kind == "cos":
            return f"cos({s})", float(np.cos(v))
        return f"(({s})^2)", v * v
    a, va = _fuzz_expr(rng, depth - 1)
    b, vb = _fuzz_expr(rng, depth - 1)
    if kind == "+":
        return f"(({a}) + ({b}))", va + vb
    if kind == "-":
        return f"(({a}) - ({b}))", va - vb
    if kind == "*":
        return f"(({a}) * ({b}))", va * vb
    if kind == "/":
        return f"(({a}) / (abs({b}) + 1))", va / (abs(vb) + 1)
    if kind == "min":
        return f"min([{a} {b}])", min(va, vb)
    return f"max([{a} {b}])", max(va, vb)


for _batch92 in range(3):
    _rng92 = _random92.Random(20261222 + _batch92)
    _bad92 = []
    for _case92 in range(100):
        _src92, _want92 = _fuzz_expr(_rng92, 4)
        _got92 = val(f"x = {_src92};", "x")[0, 0]
        if abs(_got92 - _want92) > 1e-9 * max(1.0, abs(_want92)):
            _bad92.append((_src92, _want92, _got92))
    check(f"fuzz scalar expressions batch {_batch92 + 1} "
          "(100 seeded cases vs Python)",
          not _bad92)


def _mat92(a):
    return "[" + "; ".join(
        " ".join(repr(int(x)) for x in row) for row in a) + "]"


_rng92 = _random92.Random(77003)
_bad92 = []
for _case92 in range(60):
    _m92, _n92, _p92 = (_rng92.randint(1, 4) for _ in range(3))
    _a92 = np.array([[_rng92.randint(-3, 3) for _ in range(_n92)]
                     for _ in range(_m92)], dtype=float)
    _b92 = np.array([[_rng92.randint(-3, 3) for _ in range(_p92)]
                     for _ in range(_n92)], dtype=float)
    _c92 = np.array([[_rng92.randint(-3, 3) for _ in range(_n92)]
                     for _ in range(_m92)], dtype=float)
    _env92 = run_source(
        f"A = {_mat92(_a92)}; B = {_mat92(_b92)}; "
        f"C = {_mat92(_c92)}; P = A*B; E = A.*C; S = A + C; "
        "T = A'; col = sum(A, 1); row = sum(A, 2); mu = mean(A); "
        "flat = reshape(A, 1, []); mask = A(A > 0);").env
    if not (np.allclose(_env92["P"], _a92 @ _b92)
            and np.allclose(_env92["E"], _a92 * _c92)
            and np.allclose(_env92["S"], _a92 + _c92)
            and np.allclose(_env92["T"], _a92.T)
            and np.allclose(_env92["col"], _a92.sum(axis=0,
                                                    keepdims=True))
            and np.allclose(_env92["row"], _a92.sum(axis=1,
                                                    keepdims=True))
            and abs(_env92["mu"][0, 0] - _a92.mean()) < 1e-12
            and np.allclose(_env92["flat"],
                            _a92.ravel(order="F")[None, :])
            and np.allclose(np.sort(_env92["mask"].ravel()),
                            np.sort(_a92[_a92 > 0]))):
        _bad92.append(_case92)
check("fuzz matrices: product/elementwise/sum/mean/reshape/mask "
      "(60 seeded cases vs numpy)", not _bad92)

_rng92 = _random92.Random(4102)
_bad92 = []
for _case92 in range(40):
    _n92 = _rng92.randint(2, 4)
    _a92 = np.array([[_rng92.randint(-3, 3) for _ in range(_n92)]
                     for _ in range(_n92)], dtype=float) \
        + 4 * _n92 * np.eye(_n92)  # strictly diagonally dominant
    _env92 = run_source(
        f"A = {_mat92(_a92)}; I = inv(A)*A; d = det(A); "
        "t = trace(A); dg = diag(A); "
        "r = A(2, :); c = A(:, 1); e = A(end);").env
    if not (np.allclose(_env92["I"], np.eye(_n92), atol=1e-9)
            and abs(_env92["d"][0, 0] - np.linalg.det(_a92))
            < 1e-8 * max(1.0, abs(np.linalg.det(_a92)))
            and _env92["t"][0, 0] == np.trace(_a92)
            and np.allclose(_env92["dg"].ravel(), np.diag(_a92))
            and np.allclose(_env92["r"], _a92[1:2, :])
            and np.allclose(_env92["c"], _a92[:, 0:1])
            and _env92["e"][0, 0] == _a92[-1, -1]):
        _bad92.append(_case92)
check("fuzz square matrices: inv/det/trace/diag/slices/end "
      "(40 seeded cases vs numpy)", not _bad92)

_rng92 = _random92.Random(991)
_bad92 = []
for _case92 in range(40):
    _n92 = _rng92.randint(1, 30)
    _k92 = _rng92.randint(1, 5)
    _env92 = run_source(
        f"s = sum(1:{_n92}); q = sum((1:{_n92}).^2); "
        f"v = {_k92}:{_k92}:{_k92 * _n92}; "
        "acc = 0; for i = 1:length(v)\n acc = acc + v(i);\nend").env
    if not (_env92["s"][0, 0] == _n92 * (_n92 + 1) / 2
            and _env92["q"][0, 0]
            == _n92 * (_n92 + 1) * (2 * _n92 + 1) / 6
            and np.allclose(_env92["v"],
                            _k92 * np.arange(1, _n92 + 1)[None, :])
            and _env92["acc"][0, 0]
            == _k92 * _n92 * (_n92 + 1) / 2):
        _bad92.append(_case92)
check("fuzz ranges and loop accumulation (40 seeded cases)",
      not _bad92)


check("bracket whitespace: [0 (3-10)] is two elements, A(1) glued",
      np.allclose(val("x = [0 (3-10)];", "x"), [[0, -7]])
      and np.allclose(val("x = [1 (2) 3];", "x"), [[1, 2, 3]])
      and np.allclose(val("A = [1 2]; x = [A (1)];", "x"),
                      [[1, 2, 1]])
      and np.allclose(val("A = [1 2]; x = [0 A(1)];", "x"),
                      [[0, 1]])
      and np.allclose(val("A = [1 2; 3 4]; x = A (2, 1);", "x"),
                      [[3]])
      and np.allclose(val("x = [1 -2];", "x"), [[1, -2]])
      and np.allclose(val("x = [1 - 2];", "x"), [[-1]])
      and np.allclose(val("x = [1 +2];", "x"), [[1, 2]])
      and np.allclose(val("a = 5; x = [1 -a];", "x"), [[1, -5]]))


# phase 93: vectorized sum/mean/prod/cumsum/cumprod, vecdim/omitnan
check("sum/mean vecdim, 'all' and omitnan (vectorized)",
      np.allclose(val("x = sum([1 2; 3 4], [1 2]);", "x"), [[10]])
      and np.allclose(val("x = sum([1 2; 3 4], 'all');", "x"), [[10]])
      and np.allclose(val("x = sum([1 NaN 3], 'omitnan');", "x"), [[4]])
      and np.isnan(val("x = sum([1 NaN 3]);", "x")[0, 0])
      and np.allclose(val("x = mean([1 NaN 3], 'omitnan');", "x"), [[2]])
      and np.allclose(
          val("x = mean([1 NaN; 3 4], 1, 'omitnan');", "x"), [[2, 4]])
      and np.isnan(val("x = mean([NaN NaN], 'omitnan');", "x")[0, 0])
      and np.allclose(val("x = sum([1 2; 3 4], 3);", "x"),
                      [[1, 2], [3, 4]])
      and np.allclose(val("x = sum(1:1000000);", "x"),
                      [[500000500000.0]]))
check("prod/cumsum/cumprod with dim, omitnan, reverse",
      np.allclose(val("x = prod([2 3 4]);", "x"), [[24]])
      and np.allclose(val("x = prod([2 NaN; 3 4], 1, 'omitnan');", "x"),
                      [[6, 4]])
      and np.allclose(val("x = cumsum([1 2 3]);", "x"), [[1, 3, 6]])
      and np.allclose(val("x = cumsum([1 2; 3 4], 2);", "x"),
                      [[1, 3], [3, 7]])
      and np.allclose(val("x = cumprod([2; 3; 4]);", "x"),
                      [[2], [6], [24]])
      and np.allclose(val("x = cumsum([1 2 3], 'reverse');", "x"),
                      [[6, 5, 3]]))
_x93 = val("x = cumsum([1 NaN 3], 'omitnan');", "x")
check("cumsum omitnan keeps NaN slot, resumes after it",
      _x93[0, 0] == 1 and np.isnan(_x93[0, 1]) and _x93[0, 2] == 4)
def _raises93(src):
    try:
        run_source(src)
    except (EvalError, ParseError):
        return True
    return False
check("sum/mean bad option and bad dim are Persian errors",
      _raises93("x = sum([1 2], 'bogus');")
      and _raises93("x = mean([1 2], 0);")
      and _raises93("x = cumsum([1 2], [1 2]);")
      and _raises93("x = sum([1 2], 1, 'all');"))
import bench as _bench93
_rows93 = _bench93.run_benchmarks(repeats=1, scale=0.01)
check("bench cases incl. vectorized reductions verify results",
      len(_rows93) == 11
      and {r["name"] for r in _rows93} >= {
          "vectorized sum", "vectorized mean omitnan",
          "vectorized cumsum", "matrix sum dim 1"}
      and all(r["median_ms"] > 0 for r in _rows93))



# phase 94: MATLAB-compatibility builtins + COMPAT-fa.md probes
check("compat builtins rem/fix/eps/limits/isequal(n)",
      val("x = rem(-3, 2);", "x")[0, 0] == -1
      and val("x = mod(-3, 2);", "x")[0, 0] == 1
      and val("x = fix(-1.7);", "x")[0, 0] == -1
      and val("x = eps;", "x")[0, 0] == 2.220446049250313e-16
      and val("x = eps(2);", "x")[0, 0] == 4.440892098500626e-16
      and val("x = flintmax;", "x")[0, 0] == 2 ** 53
      and val("x = intmax;", "x")[0, 0] == 2147483647
      and bool(val("x = isequal([1 2], [1 2]);", "x")[0, 0])
      and not bool(val("x = isequal([1 NaN], [1 NaN]);", "x")[0, 0])
      and bool(val("x = isequaln([1 NaN], [1 NaN]);", "x")[0, 0])
      and not bool(val("x = isequal(1, true);", "x")[0, 0])
      and not bool(val("x = isequal('a', \"a\");", "x")[0, 0]))
check("compat builtins flip/rot90/tril/triu/linspace/logspace",
      np.allclose(val("x = flip([1 2 3]);", "x"), [[3, 2, 1]])
      and np.allclose(val("x = fliplr([1 2; 3 4]);", "x"),
                      [[2, 1], [4, 3]])
      and np.allclose(val("x = flipud([1 2; 3 4]);", "x"),
                      [[3, 4], [1, 2]])
      and np.allclose(val("x = rot90([1 2; 3 4]);", "x"),
                      [[2, 4], [1, 3]])
      and np.allclose(val("x = tril([1 2; 3 4]);", "x"),
                      [[1, 0], [3, 4]])
      and np.allclose(val("x = triu([1 2; 3 4], 1);", "x"),
                      [[0, 2], [0, 0]])
      and np.allclose(val("x = linspace(0, 1, 5);", "x"),
                      [[0, 0.25, 0.5, 0.75, 1]])
      and np.allclose(val("x = logspace(0, 2, 3);", "x"),
                      [[1, 10, 100]]))
check("compat builtins isnan/isinf/isfinite/gcd/lcm",
      np.array_equal(val("x = isnan([1 NaN]);", "x"),
                     [[False, True]])
      and np.array_equal(val("x = isinf([1 Inf -Inf]);", "x"),
                         [[False, True, True]])
      and np.array_equal(val("x = isfinite([1 Inf NaN]);", "x"),
                         [[True, False, False]])
      and val("x = gcd(12, 18);", "x")[0, 0] == 6
      and val("x = gcd(0, 0);", "x")[0, 0] == 0
      and np.allclose(val("x = lcm([4 6], [6 8]);", "x"), [[12, 24]]))

def _err94(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
import re as _re94
_compat94 = open("COMPAT-fa.md", encoding="utf-8").read()
_pdf94 = os.path.join(tempfile.mkdtemp(), "d19.pdf")
run_source("plot([1 2]); title('سلام');"
           f" saveas('{_pdf94}');")
_codes94 = set(_re94.findall(r"\| (D\d\d) \|", _compat94))
_probes94 = {
    "D01": val("x = sum([1 2; 3 4]);", "x")[0, 0] == 10
        and val("x = mean([1 2; 3 4]);", "x")[0, 0] == 2.5,
    "D02": val("x = min([1 2; 3 4]);", "x")[0, 0] == 1
        and val("[m, i] = min([3 1 2]); x = m * 10 + i;",
                "x")[0, 0] == 12,
    "D03": "TARAZ-MAT" in open("mr.py", encoding="utf-8").read(),
    "D04": val("x = gcf;", "x")[0, 0] == 1
        and bool(run_source("plot([1 2])").output),
    "D05": np.allclose(
        val("rng(42); x = rand(1, 3);", "x"),
        [[0.7739560485559633, 0.4388784397520523,
          0.8585979199113825]]),
    "D06": np.allclose(val("[x, f, e] = linprog([1], [], []);", "x"),
                       [[0]]),
    "D07": "ارث‌بری چندگانه" in _err94(
        "classdef C94 < handle & handle; end"),
    "D09": bool(_err94("syms x;"))
        and val("x = issparse(sparse(eye(2)));", "x")[0, 0],
    "D10": np.allclose(val("x = find([0 5 0 6]);", "x"), [[2, 4]]),
    "D11": "int8" in _err94("x = int8(3);"),
    "D12": any("\u0600" <= ch <= "\u06ff"
               for ch in _err94("x = nosuchfn94(1);")),
    "D13": run_source("disp([1 2; 3 4])").output == ["1  2\n3  4"],
    "D14": val("x = mean([1 2 3], [1 1 2]);", "x")[0, 0] == 2,
    "D15": os.path.exists("bench.py")
        and val("x = sum(1:1000000);", "x")[0, 0] == 500000500000.0,
    "D16": bool(_err94("run('nosuch94.mlx')")),
    "D17": val("x = existsOnGPU(gpuArray([1 2]));", "x")[0, 0]
        and val("x = gpuDeviceCount;", "x")[0, 0] == 0,
    "D19": "D19" in _compat94 and "(????)" in open(
        _pdf94, "rb").read().decode("latin-1"),
    "D18": np.allclose(val("x = std([1 2; 3 4]);", "x"),
                       [[2 ** 0.5, 2 ** 0.5]])
        and val("x = sum([1 2; 3 4]);", "x")[0, 0] == 10,
}
check("COMPAT-fa.md: every listed difference has a passing probe",
      _codes94 == set(_probes94) and len(_codes94) == 18
      and all(_probes94.values()))



# phase 95: enumeration and events in classdef
_env95 = run_source("""
classdef Color95
  properties
    code = 0
  end
  enumeration
    Red(1)
    Green(2)
    Blue(3)
  end
  methods
    function obj = Color95(c)
      if nargin > 0
        obj.code = c;
      end
    end
  end
end
r = Color95.Red;
eq = (r == Color95.Red);
ne = (r == Color95.Green);
code = r.code;
m = enumeration('Color95');
n = length(m);
second = m(2).code;
disp(r)
switch Color95.Blue
  case Color95.Red
    sw = 1;
  case Color95.Blue
    sw = 3;
  otherwise
    sw = 0;
end
""").env
check("enumeration members: singleton, ctor args, eq, switch, list",
      bool(_env95["eq"][0, 0]) and not bool(_env95["ne"][0, 0])
      and _env95["code"][0, 0] == 1 and _env95["n"][0, 0] == 3
      and _env95["second"][0, 0] == 2 and _env95["sw"][0, 0] == 3)
_it95 = run_source("""
classdef Bell95 < handle
  properties
    count = 0
  end
  events
    Rang
  end
  methods
    function ring(obj)
      obj.count = obj.count + 1;
      notify(obj, 'Rang', obj.count);
    end
  end
end
b = Bell95();
l = addlistener(b, 'Rang', @(s, e) disp(e.Data));
b.ring();
n1 = notify(b, 'Rang', 99);
l.Enabled = false;
n2 = notify(b, 'Rang', 100);
delete(l);
l.Enabled = true;
n3 = notify(b, 'Rang', 101);
other = Bell95();
n4 = notify(other, 'Rang', 7);
""")
check("events: addlistener/notify/Enabled/delete, per-object",
      _it95.output == ["1", "99"]
      and _it95.env["n1"][0, 0] == 1 and _it95.env["n2"][0, 0] == 0
      and _it95.env["n3"][0, 0] == 0 and _it95.env["n4"][0, 0] == 0)
def _err95(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("events/enumeration misuse is a Persian error",
      "handle" in _err95("classdef V95; events; E; end; end")
      and "private" in _err95("""
classdef Vault95 < handle
  events (NotifyAccess = private)
    Opened
  end
end
v = Vault95();
notify(v, 'Opened');
""")
      and bool(_err95("classdef C95; enumeration; A; A; end; end"))
      and bool(_err95("""
classdef B95 < handle
  events
    Rang
  end
end
b = B95();
l = addlistener(b, 'Nope', @(s, e) disp(1));
""")))


# phase 96: abstract and Sealed classdef
_env96 = run_source("""
classdef (Abstract) Shape96
  properties (Abstract)
    name
  end
  properties
    id = 7
  end
  methods (Abstract)
    a = area(obj)
    [p, q] = dims(obj, scale)
  end
  methods (Sealed)
    function s = label(obj)
      s = obj.name;
    end
  end
end
classdef Square96 < Shape96
  properties
    name = 'sq'
    side = 3
  end
  methods
    function a = area(obj)
      a = obj.side ^ 2;
    end
    function [p, q] = dims(obj, scale)
      p = obj.side * scale;
      q = 4 * obj.side * scale;
    end
  end
end
s = Square96();
a = s.area();
[p, q] = s.dims(2);
lab = s.label();
idv = s.id;
isaShape = isa(s, 'Shape96');
""").env
check("abstract class: subclass implements methods+property",
      _env96["a"][0, 0] == 9 and _env96["p"][0, 0] == 6
      and _env96["q"][0, 0] == 24 and _env96["lab"] == "sq"
      and _env96["idv"][0, 0] == 7 and bool(_env96["isaShape"][0, 0]))
def _err96(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("abstract/Sealed misuse is a Persian error",
      "Abstract" in _err96(
          "classdef (Abstract) A96; methods (Abstract); "
          "y = f(obj); end; end; a = A96();")
      and "f" in _err96("""
classdef (Abstract) A96
  methods (Abstract)
    y = f(obj)
  end
end
classdef B96 < A96
end
b = B96();
""")
      and "Sealed" in _err96(
          "classdef (Sealed) S96; end; classdef T96 < S96; end")
      and "Sealed" in _err96("""
classdef A96
  methods (Sealed)
    function y = f(obj)
      y = 1;
    end
  end
end
classdef B96 < A96
  methods
    function y = f(obj)
      y = 2;
    end
  end
end
""")
      and bool(_err96(
          "classdef (Abstract, Sealed) A96; end")))


# phase 97: copy and matlab.mixin.Copyable
_env97 = run_source("""
classdef Inner97 < handle
  properties
    v = 1
  end
end
classdef Box97 < matlab.mixin.Copyable
  properties
    x = 1
    inner
  end
  methods
    function obj = Box97()
      obj.inner = Inner97();
    end
  end
  methods (Access = protected)
    function cp = copyElement(obj)
      cp = copyElement@matlab.mixin.Copyable(obj);
      cp.x = obj.x + 100;
    end
  end
end
b = Box97();
cp = copy(b);
cp0x = cp.x;
cp.x = 9;
b.inner.v = 42;
sameInner = cp.inner.v;
bx = b.x;
isC = isa(b, 'matlab.mixin.Copyable');
isH = isa(b, 'handle');
arr = [b b];
arrCp = arr.copy();
arrCp(1).x = 5;
arrX = arr(1).x;
arrCp2x = arrCp(2).x;
""").env
check("Copyable: shallow copy, copyElement, array copy",
      _env97["cp0x"][0, 0] == 101 and _env97["bx"][0, 0] == 1
      and _env97["sameInner"][0, 0] == 42
      and bool(_env97["isC"][0, 0]) and bool(_env97["isH"][0, 0])
      and _env97["arrX"][0, 0] == 1
      and _env97["arrCp2x"][0, 0] == 101)
def _err97(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("copy misuse is a Persian error",
      "Copyable" in _err97(
          "classdef H97 < handle; properties; x = 1; end; end; "
          "h = H97(); c = copy(h);")
      and "Copyable" in _err97(
          "classdef V97; properties; x = 1; end; end; "
          "v = V97(); c = v.copy();")
      and bool(_err97("c = copy(3);")))


# phase 98: timetable with row times and retime
_env98 = run_source("""
t = datetime(2026, 1, 1) + days([0; 2; 4]);
x = [0; 20; 60];
lab = ["a"; "b"; "c"];
TT = timetable(t, x, lab);
isTT = istimetable(TT);
isT = istable(TT);
h = height(TT);
sub = TT(2:3, 'x');
subx = sub.x;
subIsTT = istimetable(sub);
mid = retime(TT, datetime(2026, 1, 2), 'linear');
midx = mid.x;
prev = retime(TT, datetime(2026, 1, 2), 'previous');
prevx = prev.x;
prevLabOk = prev.lab == "a";
reg = retime(TT, 'regular', 'linear', 'TimeStep', days(1));
regx = reg.x;
regh = height(reg);
fill = retime(TT, datetime(2026, 1, [1; 2; 3]), 'fillwithmissing');
fillx = fill.x;
hd = head(TT, 1);
hdx = hd.x;
cls = class(TT);
""").env
check("timetable: row times, subset, retime linear/regular",
      bool(_env98["isTT"][0, 0]) and bool(_env98["isT"][0, 0])
      and _env98["h"][0, 0] == 3
      and np.allclose(_env98["subx"], [[20], [60]])
      and bool(_env98["subIsTT"][0, 0])
      and _env98["midx"][0, 0] == 10
      and _env98["prevx"][0, 0] == 0
      and bool(_env98["prevLabOk"][0, 0])
      and np.allclose(_env98["regx"],
                      [[0], [10], [20], [40], [60]])
      and _env98["regh"][0, 0] == 5
      and _env98["fillx"][0, 0] == 0
      and np.isnan(_env98["fillx"][1, 0])
      and _env98["fillx"][2, 0] == 20
      and _env98["hdx"][0, 0] == 0
      and _env98["cls"] == "timetable")
def _err98(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("timetable/retime misuse is a Persian error",
      "صعودی" in _err98(
          "TT = timetable(datetime(2026, 1, [2; 1]), [1; 2]);")
      and bool(_err98("TT = timetable([1; 2], [1; 2]);"))
      and "retime" in _err98("""
t = datetime(2026, 1, 1) + days([0; 1]);
TT = timetable(t, [1; 2]);
R = retime(TT, datetime(2026, 1, 3), 'cubic');
"""))


# phase 99: categorical with categories and ismember
_env99 = run_source("""
C = categorical({'red';'blue';'red';'x'}, {'red','blue','green'});
cats = categories(C);
n = countcats(C);
u = isundefined(C);
eq = C == 'red';
[mem, loc] = ismember(C, {'blue','green'});
O = categorical({'low';'high';'mid'}, {'low','mid','high'}, 'Ordinal', true);
lt = O < 'high';
srt = sort(O);
codes = double(O);
isO = isordinal(O);
isC = iscategorical(C);
C2 = removecats(addcats(C, {'pink'}));
C3 = renamecats(C, 'red', 'crimson');
C4 = mergecats(C, {'red','blue'}, 'rb');
C5 = setcats(C, {'red','z'});
uniq = unique(C);
num = categorical([1;2;2;9], [1 2], {'low','high'});
C(2) = 'pink';
cls = class(C);
T = table(C, [1;2;3;4]);
sub = T(1:2, :);
""").env
check("categorical: categories, count, undefined, ismember, ordinal",
      [r[0] for r in _env99["cats"].data] == ["red", "blue", "green"]
      and np.allclose(_env99["n"], [[2], [1], [0]])
      and list(_env99["u"].ravel()) == [False, False, False, True]
      and list(_env99["eq"].ravel()) == [True, False, True, False]
      and list(_env99["mem"].ravel()) == [False, True, False, False]
      and np.allclose(_env99["loc"], [[0], [1], [0], [0]])
      and list(_env99["lt"].ravel()) == [True, False, True]
      and [r[0] for r in _env99["srt"].data] == ["low", "mid", "high"]
      and np.allclose(_env99["codes"], [[1], [3], [2]])
      and bool(_env99["isO"][0, 0]) and bool(_env99["isC"][0, 0])
      and _env99["C2"].cats == ("red", "blue")
      and _env99["C3"].data[0][0] == "crimson"
      and _env99["C4"].cats == ("rb", "green")
      and _env99["C5"].data[1][0] is None
      and [r[0] for r in _env99["uniq"].data] == ["red", "blue", None]
      and _env99["num"].data[3][0] is None
      and _env99["C"].cats[-1] == "pink"
      and _env99["cls"] == "categorical"
      and _env99["sub"].height == 2)
def _err99(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("categorical misuse is a Persian error",
      "ترتیبی" in _err99(
          "C = categorical({'a';'b'}); x = C < 'b';")
      and bool(_err99(
          "C = categorical({'a'}, {'a','a'});"))
      and bool(_err99("n = countcats({'a'});")))


# phase 100: dictionary (modern key/value, value semantics)
_env100 = run_source("""
d = dictionary(["a";"b"], [1;2]);
x = d("b");
d("c") = 3;
d2 = d;
d2("a") = 99;
orig = d("a");
ks = keys(d);
vs = values(d);
n = numEntries(d);
T = entries(d);
has = isKey(d, "c");
miss = lookup(d, "z", -1);
n3 = numEntries(remove(d, "a"));
n4 = numEntries(insert(d, "z", 26));
e = dictionary;
conf = isConfigured(e);
e("x") = "hi";
conf2 = isConfigured(e);
num = dictionary([10;20], ["ten";"twenty"]);
nv = num(20);
cfg = configureDictionary('string', 'double');
cfg("k") = 5;
kv = cfg("k");
cls = class(d);
meth = d.numEntries();
eq = d == d;
""").env
check("dictionary: value semantics, keys/values/entries, lookup",
      _env100["x"][0, 0] == 2 and _env100["orig"][0, 0] == 1
      and [r[0] for r in _env100["ks"].data] == ["a", "b", "c"]
      and np.allclose(_env100["vs"], [[1], [2], [3]])
      and _env100["n"][0, 0] == 3 and _env100["T"].height == 3
      and _env100["T"].names == ["Key", "Value"]
      and bool(_env100["has"][0, 0])
      and _env100["miss"][0, 0] == -1
      and _env100["n3"][0, 0] == 2 and _env100["n4"][0, 0] == 4
      and not bool(_env100["conf"][0, 0])
      and bool(_env100["conf2"][0, 0])
      and _env100["nv"].data[0][0] == "twenty"
      and _env100["kv"][0, 0] == 5
      and _env100["cls"] == "dictionary"
      and _env100["meth"][0, 0] == 3
      and bool(_env100["eq"][0, 0]))
def _err100(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("dictionary misuse is a Persian error",
      "dictionary" in _err100('d = dictionary("a", 1); x = d("z");')
      and bool(_err100(
          "d = configureDictionary('string', 'double'); "
          'd("a") = "x";'))
      and bool(_err100('d = dictionary("a", 1); d2 = insert(d, "a", 2);')))


# phase 101: tall arrays and datastore over tabular files
import tempfile as _tf101
_dir101 = _tf101.mkdtemp()
_fa101 = os.path.join(_dir101, "a.csv")
_fb101 = os.path.join(_dir101, "b.csv")
_env101 = run_source(f"""
x = [1;2;3;4]; y = [10;20;30;40];
writetable(table(x, y), '{_fa101}');
writetable(table([5;6], [50;60], 'VariableNames', {{'x','y'}}), '{_fb101}');
ds = datastore({{'{_fa101}','{_fb101}'}}, 'ReadSize', 3);
t = tall(ds);
isT = istall(t);
w = width(t);
h = height(t);
s = gather(sum(t.x));
m = gather(mean(t.y));
sd = gather(std(t.x));
big = gather(t(t.x > 2, :));
bh = height(big);
prev = preview(t);
ph = height(prev);
chunk1 = read(ds);
c1h = height(chunk1);
has = hasdata(ds);
reset(ds);
ah = height(readall(ds));
cls = class(ds);
tn = tall([1;2;3]);
ns = gather(sum(tn * 2));
""").env
check("tall/datastore: lazy gather, filter, preview, chunked read",
      bool(_env101["isT"][0, 0]) and _env101["w"][0, 0] == 2
      and np.isnan(_env101["h"][0, 0])
      and _env101["s"][0, 0] == 21
      and _env101["m"][0, 0] == 35
      and abs(_env101["sd"][0, 0] - np.std([1,2,3,4,5,6], ddof=1)) < 1e-12
      and _env101["bh"][0, 0] == 4
      and np.allclose(_env101["big"].cols[0], [[3],[4],[5],[6]])
      and _env101["ph"][0, 0] == 6
      and _env101["c1h"][0, 0] == 3
      and bool(_env101["has"][0, 0])
      and _env101["ah"][0, 0] == 6
      and _env101["cls"] == "tabularTextDatastore"
      and _env101["ns"][0, 0] == 12)
def _err101(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("tall/datastore misuse is a Persian error",
      "gather" in _err101("t = tall([1;2]); x = t + 1; y = double(t);")
      and bool(_err101("ds = spreadsheetDatastore('x.csv');"))
      and bool(_err101("t = tall('abc');")))


# phase 102: generalised eig(A,B) and eigs (largest eigenvalues)
_env102 = run_source("""
d = eig([2 0; 0 3], [1 0; 0 2]);
A = [2 1; 1 2]; B = [2 0; 0 1];
[V, D, W] = eig(A, B);
resid = norm(A*V - B*V*D);
borth = norm(V'*B*V - eye(2));
lresid = norm(W'*A - D*W'*B);
[Vv, dv] = eig(A, B, 'vector');
dinf = eig(eye(2), diag([1 0]));
big = eigs(diag([5 1 3 -4]), 2);
small = eigs(diag([5 1 3]), 2, 'smallestabs');
near = eigs(diag([5 1 3]), 2, 2.9);
lr = eigs([0 -1; 1 0], 1, 'largestreal');
[Vg, Dg, flag] = eigs(diag([5 1 3]), diag([1 1 3]), 2);
[Vf, Df] = eigs(@(x) [2 0; 0 3]*x, 2, 1);
deflt = eigs(diag([5 1 3]));
""").env
check("eig(A,B) generalised, left vectors, Inf; eigs selection",
      np.allclose(_env102["d"], [[1.5], [2]])
      and np.allclose(np.diag(_env102["D"]),
                      [(6-np.sqrt(12))/4, (6+np.sqrt(12))/4])
      and _env102["resid"][0, 0] < 1e-12
      and _env102["borth"][0, 0] < 1e-12
      and _env102["lresid"][0, 0] < 1e-10
      and np.allclose(_env102["dv"].ravel(), np.diag(_env102["D"]))
      and np.isinf(_env102["dinf"]).any()
      and np.allclose(_env102["big"], [[5], [-4]])
      and np.allclose(_env102["small"], [[1], [3]])
      and np.allclose(_env102["near"], [[3], [1]])
      and abs(_env102["lr"][0, 0] - 1j) < 1e-12
      and np.allclose(np.diag(_env102["Dg"]), [5, 1])
      and _env102["flag"][0, 0] == 0
      and np.allclose(_env102["Df"], [[3]])
      and np.allclose(_env102["deflt"], [[5], [3], [1]]))
def _err102(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("eig/eigs misuse is a Persian error",
      "eig(A, B)" in _err102("d = eig([1 0;0 1], eye(3));")
      and "sigma" in _err102("d = eigs(eye(3), 2, 'middle');")
      and bool(_err102("d = eigs(eye(3), 0);")))


# phase 103: sparse matrices, svds, sparse QR
_env103 = run_source("""
S = sparse([1 2 2], [2 1 1], [3 4 5], 2, 2);
F = full(S);
isS = issparse(S);
nz = nnz(S);
nzm = nzmax(S);
vals = nonzeros(S);
cls = class(S);
sz = size(S);
prod = S * sparse([1; 1]);
prodf = full(prod);
denseProd = S * [1; 1];
sumS = full(S + S');
x = S \ [3; 9];
bothSparse = issparse(S \ sparse([3; 9]));
elem = S(1, 2);
col = S(:, 1);
colf = full(col);
S(3, 3) = 5;
grown = size(S);
S2 = S; S2(1, 1) = 99;
orig = S(1, 1);
S(:, 2) = [];
afterDel = full(S);
A = sparse([1 0; 0 2]);
gt = A > 0;
gtSparse = issparse(gt);
plusScalarDense = issparse(A + 1);
colSum = sum(A, 1);
dg = full(diag(A));
catS = [A speye(2); speye(2) A];
catSize = size(catS);
catSparse = issparse(catS);
[fi, fj, fv] = find(A);
sv = svds(diag([5 1 3]), 2);
[U, Sv, V, sflag] = svds(sparse(diag([5 1 3])), 1, 'smallest');
[Q, R, E] = qr(sparse([1 2; 3 4]));
qrSparse = issparse(Q) && issparse(R);
qrProd = full(Q * R * E');
Dg = spdiags([1; 2; 3], 0, 3, 3);
[Bd, dd] = spdiags(sparse([2 1 0; 1 2 1; 0 1 2]));
rng(1); R1 = sprand(4, 4, 0.25);
rng(1); R2 = sprand(4, 4, 0.25);
randNnz = nnz(R1);
randSame = norm(full(R1 - R2));
empty = sparse(2, 3);
emptyNnz = nnz(empty);
""").env
check("sparse: build/ops/index/grow/delete, svds, sparse qr",
      np.allclose(_env103["F"], [[0, 3], [9, 0]])
      and bool(_env103["isS"][0, 0])
      and _env103["nz"][0, 0] == 2 and _env103["nzm"][0, 0] == 2
      and np.allclose(_env103["vals"], [[9], [3]])
      and _env103["cls"] == "double"
      and np.allclose(_env103["sz"], [[2, 2]])
      and np.allclose(_env103["prodf"], [[3], [9]])
      and np.allclose(_env103["denseProd"], [[3], [9]])
      and np.allclose(_env103["sumS"], [[0, 12], [12, 0]])
      and np.allclose(_env103["x"], [[1], [1]])
      and bool(_env103["bothSparse"][0, 0])
      and _env103["elem"][0, 0] == 3
      and np.allclose(_env103["colf"], [[0], [9]])
      and np.allclose(_env103["grown"], [[3, 3]])
      and _env103["orig"][0, 0] == 0
      and np.allclose(_env103["afterDel"], [[0, 0], [9, 0], [0, 5]])
      and bool(_env103["gtSparse"][0, 0])
      and not bool(_env103["plusScalarDense"][0, 0])
      and np.allclose(_env103["colSum"], [[1, 2]])
      and np.allclose(_env103["dg"], [[1], [2]])
      and np.allclose(_env103["catSize"], [[4, 4]])
      and bool(_env103["catSparse"][0, 0])
      and np.allclose(_env103["fi"], [[1], [2]])
      and np.allclose(_env103["fv"], [[1], [2]])
      and np.allclose(_env103["sv"], [[5], [3]])
      and np.allclose(_env103["Sv"], [[1]])
      and _env103["sflag"][0, 0] == 0
      and bool(_env103["qrSparse"][0, 0])
      and np.allclose(_env103["qrProd"], [[1, 2], [3, 4]])
      and np.allclose(_env103["Dg"].full(), np.diag([1, 2, 3]))
      and np.allclose(_env103["dd"], [[-1, 0, 1]])
      and _env103["randNnz"][0, 0] == 4
      and _env103["randSame"][0, 0] == 0
      and _env103["emptyNnz"][0, 0] == 0)
def _err103(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("sparse misuse is a Persian error",
      "sparse(i, j, v)" in _err103("S = sparse([1 2], [1], [3 4]);")
      and bool(_err103("S = sparse([0], [1], [3], 2, 2);"))
      and "svds" in _err103("s = svds(eye(2), 1, 'middle');"))


# phase 104: iterative solvers pcg / gmres / bicgstab
_env104 = run_source("""
A = [4 1; 1 3]; b = [1; 2];
[x, flag, relres, iter, resvec] = pcg(A, b, 1e-12, 10);
[xp, flagp] = pcg(A, b, 1e-12, 10, diag(diag(A)));
[xh, flagh] = pcg(@(v) A*v, b, 1e-12, 10);
[xs, flags] = pcg(sparse(A), b, 1e-12, 10);
[xm, flagm] = pcg(A, b, 1e-14, 1);
[x0e, flag0, rr0, iter0] = pcg(A, b, 1e-12, 10, [], [], A\\b);
G = [0 1; -1 2]; g = [1; 0];
[xg, flagg, rrg, iterg, rvg] = gmres(G, g, 2, 1e-12, 5);
[xb, flagb, rrb, iterb] = bicgstab([2 1; -1 2], g, 1e-12, 10);
n = 30;
T = 2*eye(n) - diag(ones(n-1, 1), 1) - diag(ones(n-1, 1), -1);
tb = ones(n, 1);
[xt, flagt, rrt, itert] = pcg(T, tb, 1e-10, 100);
texact = T\\tb;
terr = norm(xt - texact);
[xgb, flaggb] = gmres(T, tb, 10, 1e-10, 50);
gerr = norm(xgb - texact);
[xbb, flagbb] = bicgstab(T, tb, 1e-10, 100);
berr = norm(xbb - texact);
[xsing, flagsing] = pcg(A, b, 1e-12, 10, zeros(2));
""").env
check("pcg/gmres/bicgstab converge, flags, preconditioner, handle",
      np.allclose(_env104["x"], [[1/11], [7/11]], atol=1e-10)
      and _env104["flag"][0, 0] == 0
      and _env104["relres"][0, 0] <= 1e-12
      and _env104["iter"][0, 0] == 2
      and len(_env104["resvec"]) == 3
      and np.allclose(_env104["xp"], _env104["x"], atol=1e-10)
      and np.allclose(_env104["xh"], _env104["x"], atol=1e-10)
      and np.allclose(_env104["xs"], _env104["x"], atol=1e-10)
      and _env104["flagm"][0, 0] == 1
      and _env104["iter0"][0, 0] == 0
      and np.allclose(_env104["xg"], [[2], [1]], atol=1e-10)
      and _env104["flagg"][0, 0] == 0
      and np.allclose(_env104["iterg"], [[1, 2]])
      and np.allclose(_env104["xb"], [[0.4], [0.2]], atol=1e-10)
      and _env104["flagb"][0, 0] == 0
      and _env104["terr"][0, 0] < 1e-7
      and _env104["flagt"][0, 0] == 0
      and _env104["gerr"][0, 0] < 1e-6
      and _env104["flaggb"][0, 0] == 0
      and _env104["berr"][0, 0] < 1e-7
      and _env104["flagbb"][0, 0] == 0
      and _env104["flagsing"][0, 0] == 2)
def _err104(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("iterative solver misuse is a Persian error",
      "بردار ستونی" in _err104("x = pcg(eye(2), [1 2]);")
      and "tol" in _err104("x = gmres(eye(2), [1;2], 2, -1);")
      and bool(_err104("x = bicgstab(eye(3), [1;2]);")))

# phase 105: stiff ode23s / ode23t / ode23tb
_env105 = run_source("""
opts = odeset('RelTol', 1e-8, 'AbsTol', 1e-10);
[ts, ys] = ode23s(@(t, y) [-1000*y(1); -y(2)], [0 1], [1; 1], opts);
[tt, yt] = ode23t(@(t, y) [-1000*y(1); -y(2)], [0 1], [1; 1], opts);
[tb, yb] = ode23tb(@(t, y) [-1000*y(1); -y(2)], [0 1], [1; 1], opts);
sol = ode23tb(@(t, y) [-0.04*y(1) + 1e4*y(2)*y(3); ...
    0.04*y(1) - 1e4*y(2)*y(3) - 3e7*y(2)^2; 3e7*y(2)^2], ...
    [0 0.4], [1; 0; 0], opts);
rsum = sum(sol.y(:, end));
rmin = min(min(sol.y));
[tm, ym] = ode23s(@(t, y) -2*y, [0 1], 1, ...
    odeset('Mass', 2, 'Jacobian', -2, 'RelTol', 1e-8, 'AbsTol', 1e-10));
""").env
check("ode23s/ode23t/ode23tb stiff decay, Robertson, Mass/Jacobian",
      abs(_env105["ys"][-1, 1] - np.exp(-1)) < 1e-6
      and abs(_env105["yt"][-1, 1] - np.exp(-1)) < 1e-6
      and abs(_env105["yb"][-1, 1] - np.exp(-1)) < 1e-6
      and abs(_env105["ys"][-1, 0]) < 1e-20
      and abs(_env105["yb"][-1, 0]) < 1e-20
      and abs(_env105["rsum"][0, 0] - 1) < 1e-9
      and _env105["rmin"][0, 0] >= -1e-12
      and abs(_env105["ym"][-1, 0] - np.exp(-1)) < 1e-6)
def _err105(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("ode23tb sol/deval/event and misuse is a Persian error",
      abs(val("sol = ode23tb(@(t, y) -y, [0 1], 1, "
              "odeset('RelTol', 1e-9, 'AbsTol', 1e-11)); "
              "v = deval(sol, 1);", "v")[0, 0] - np.exp(-1)) < 1e-7
      and val("sol = ode23t(@(t, y) -y, [0 1], 1); s = sol.solver;",
              "s") == "ode23t"
      and abs(val("function [value, isterminal, direction] = ev105(t, y)\n"
                  " value = y - 0.5; isterminal = 1; direction = -1;\n"
                  "end\n"
                  "[t, y, te, ye, ie] = ode23s(@(t, y) -y, [0 5], 1, "
                  "odeset('Events', @ev105, 'RelTol', 1e-9, "
                  "'AbsTol', 1e-11));", "te")[0, 0]
              - np.log(2)) < 1e-6
      and "tspan" in _err105("[t, y] = ode23s(@(t, y) -y, [0 0], 1);")
      and bool(_err105("[t, y] = ode23tb(@(t, y) [y; y], [0 1], 1);")))

# phase 106: dde23 delay differential equations
_env106 = run_source("""
sol = dde23(@(t, y, Z) -Z(:, 1), 1, 1, [0 2], ...
    ddeset('RelTol', 1e-10, 'AbsTol', 1e-12));
v1 = deval(sol, 0.5); v2 = deval(sol, 1.5); v3 = deval(sol, 2);
sol2 = dde23(@(t, y, Z) -0.5*exp(-1)*Z(:, 1) - 0.5*exp(-2)*Z(:, 2), ...
    [1 2], @(t) exp(-t), [0 3], ddeset('RelTol', 1e-10, 'AbsTol', 1e-12));
w = deval(sol2, 3);
sol3 = dde23(@(t, y, Z) -Z(:, 1), 1, sol, [2 3], ...
    ddeset('RelTol', 1e-10, 'AbsTol', 1e-12));
u0 = sol3.y(1);
""").env
check("dde23 method of steps, two lags, history from sol",
      abs(_env106["v1"][0, 0] - 0.5) < 1e-8
      and abs(_env106["v2"][0, 0] + 0.375) < 1e-8
      and abs(_env106["v3"][0, 0] + 0.5) < 1e-8
      and abs(_env106["w"][0, 0] - np.exp(-3)) < 1e-8
      and abs(_env106["u0"][0, 0] + 0.5) < 1e-8)
def _err106(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("dde23 event/InitialY and misuse is a Persian error",
      abs(val("function [value, isterminal, direction] = ev106(t, y)\n"
              " value = y; isterminal = 1; direction = -1;\n"
              "end\n"
              "[t, y, te, ye, ie] = dde23(@(t, y, Z) -Z(:, 1), 1, 1, "
              "[0 2], ddeset('Events', @ev106, 'RelTol', 1e-10, "
              "'AbsTol', 1e-12));", "te")[0, 0] - 1) < 1e-7
      and abs(val("sol = dde23(@(t, y, Z) -Z(:, 1), 1, 1, [0 0.5], "
                  "ddeset('InitialY', 2, 'RelTol', 1e-10, "
                  "'AbsTol', 1e-12)); v = deval(sol, 0.5);",
                  "v")[0, 0] - 1.5) < 1e-8
      and "lags" in _err106("sol = dde23(@(t, y, Z) -Z(:, 1), -1, 1, [0 2]);")
      and bool(_err106("sol = dde23(@(t, y, Z) -Z(:, 1), 1, 1, [2 0]);")))

# phase 107: pdepe one-dimensional parabolic PDE
_env107 = run_source("""
function [c, f, s] = heat107(x, t, u, DuDx)
 c = 1; f = DuDx; s = 0;
end
function [pl, ql, pr, qr] = bc107(xl, ul, xr, ur, t)
 pl = ul; ql = 0; pr = ur; qr = 0;
end
function [pl, ql, pr, qr] = bc107b(xl, ul, xr, ur, t)
 pl = 0; ql = 1; pr = ur; qr = 0;
end
function [c, f, s] = decay107(x, t, u, DuDx)
 c = 1; f = DuDx; s = -u;
end
function [pl, ql, pr, qr] = bc107c(xl, ul, xr, ur, t)
 pl = 0; ql = 1; pr = 0; qr = 1;
end
x = linspace(0, 1, 21);
sol = pdepe(0, @heat107, @(x) sin(pi*x), @bc107, x, [0 0.1], ...
    odeset('RelTol', 1e-8, 'AbsTol', 1e-10));
mid = sol(2, 11, 1);
sol2 = pdepe(0, @heat107, @(x) cos(pi*x/2), @bc107b, x, [0 0.2], ...
    odeset('RelTol', 1e-8, 'AbsTol', 1e-10));
left = sol2(2, 1, 1);
sol3 = pdepe(1, @decay107, @(x) 1, @bc107c, x, [0 1], ...
    odeset('RelTol', 1e-9, 'AbsTol', 1e-11));
uni = sol3(2, 11, 1);
""").env
check("pdepe heat Dirichlet/Neumann and cylindrical decay",
      _env107["sol"].shape == (2, 21, 1)
      and abs(_env107["mid"][0, 0] - np.exp(-np.pi ** 2 * 0.1)) < 2e-3
      and abs(_env107["left"][0, 0]
              - np.exp(-(np.pi / 2) ** 2 * 0.2)) < 1e-3
      and abs(_env107["uni"][0, 0] - np.exp(-1)) < 1e-6)
def _err107(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("pdepe misuse is a Persian error",
      "m یکی" in _err107(
          "function [c, f, s] = h107(x, t, u, d)\n c = 1; f = d; s = 0;\nend\n"
          "function [pl, ql, pr, qr] = b107(xl, ul, xr, ur, t)\n"
          " pl = ul; ql = 0; pr = ur; qr = 0;\nend\n"
          "sol = pdepe(3, @h107, @(x) 1, @b107, [0 0.5 1], [0 1]);")
      and "صعودی" in _err107(
          "function [c, f, s] = h107(x, t, u, d)\n c = 1; f = d; s = 0;\nend\n"
          "function [pl, ql, pr, qr] = b107(xl, ul, xr, ur, t)\n"
          " pl = ul; ql = 0; pr = ur; qr = 0;\nend\n"
          "sol = pdepe(0, @h107, @(x) 1, @b107, [1 0.5 0], [0 1]);")
      and "c = 0" in _err107(
          "function [c, f, s] = h107(x, t, u, d)\n c = 0; f = d; s = 0;\nend\n"
          "function [pl, ql, pr, qr] = b107(xl, ul, xr, ur, t)\n"
          " pl = ul; ql = 0; pr = ur; qr = 0;\nend\n"
          "sol = pdepe(0, @h107, @(x) 1, @b107, [0 0.5 1], [0 1]);"))


# phase 108: fir1/butter/freqz filter design and windows
_env108 = run_source("""
w_ham = hamming(5); w_hann = hann(5); w_blk = blackman(5);
w_per = hann(4, 'periodic');
b_fir = fir1(4, 0.5);
b_hp = fir1(3, 0.5, 'high');
b_bp = fir1(20, [0.3 0.7]);
[h_bp, w_bp] = freqz(b_bp, 1, [pi/2 pi]);
b_rect = fir1(2, 0.5, ones(3, 1));
[bb, aa] = butter(2, 0.5);
[zz, pp, kk] = butter(2, 0.5);
[ba, aaa] = butter(2, 1, 's');
[A108, B108, C108, D108] = butter(1, 1, 's');
[b_band, a_band] = butter(2, [0.2 0.6]);
[h108, w108] = freqz([1 1]/2, 1, 4);
[h108b, f108] = freqz([1 1]/2, 1, [0 250], 1000);
[h108c, w108c] = freqz([1 1]/2, 1, 8, 'whole');
""").env
_k108 = np.arange(5) - 2
_ideal108 = 0.5 * np.sinc(0.5 * _k108) * np.array(
    [0.08, 0.54, 1.0, 0.54, 0.08])
_ideal108 = _ideal108 / _ideal108.sum()
check("windows hamming/hann/blackman symmetric and periodic",
      np.allclose(_env108["w_ham"].ravel(),
                  [0.08, 0.54, 1, 0.54, 0.08])
      and np.allclose(_env108["w_hann"].ravel(), [0, 0.5, 1, 0.5, 0])
      and np.allclose(_env108["w_blk"].ravel(),
                      [0, 0.34, 1, 0.34, 0], atol=1e-12)
      and np.allclose(_env108["w_per"].ravel(), [0, 0.5, 1, 0.5]))
check("fir1 window method, odd-order raise, bandpass centre gain",
      np.allclose(_env108["b_fir"].ravel(), _ideal108)
      and abs(_env108["b_fir"].sum() - 1) < 1e-12
      and _env108["b_hp"].shape == (1, 5)
      and abs(np.sum(_env108["b_hp"].ravel()
                     * (-1.0) ** np.arange(5)) - 1) < 1e-9
      and abs(abs(_env108["h_bp"][0, 0]) - 1) < 1e-9
      and np.allclose(_env108["b_rect"].ravel(),
                      np.array([1 / np.pi, 0.5, 1 / np.pi])
                      / (0.5 + 2 / np.pi)))
check("butter digital/analog/zpk/state-space forms",
      np.allclose(_env108["bb"], [[0.29289322, 0.58578644, 0.29289322]])
      and np.allclose(_env108["aa"], [[1, 0, 0.17157288]])
      and np.allclose(_env108["zz"], [[-1], [-1]])
      and np.allclose(np.abs(_env108["pp"]), 0.41421356)
      and abs(_env108["kk"][0, 0] - 0.29289322) < 1e-8
      and np.allclose(_env108["ba"], [[0, 0, 1]])
      and np.allclose(_env108["aaa"], [[1, np.sqrt(2), 1]])
      and np.allclose(_env108["A108"], [[-1]])
      and np.allclose(_env108["B108"], [[1]])
      and np.allclose(_env108["C108"], [[1]])
      and np.allclose(_env108["D108"], [[0]])
      and _env108["b_band"].shape == (1, 5))
check("freqz points, frequency vector, fs and whole, bare plot",
      np.allclose(_env108["w108"].ravel(),
                  np.pi * np.arange(4) / 4)
      and abs(_env108["h108"][0, 0] - 1) < 1e-12
      and abs(_env108["h108"][2, 0] - (0.5 - 0.5j)) < 1e-12
      and np.allclose(_env108["f108"].ravel(), [0, 250])
      and abs(_env108["h108b"][1, 0] - (0.5 - 0.5j)) < 1e-12
      and len(_env108["w108c"]) == 8
      and abs(_env108["w108c"][-1, 0] - 2 * np.pi * 7 / 8) < 1e-12
      and any("freqz" in line for line in
              run_source("freqz([1 1]/2, 1, 64);").output))
def _err108(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("fir1/butter/freqz misuse is a Persian error",
      "Wn" in _err108("b = fir1(4, 1);")
      and "Wn" in _err108("b = fir1(4, [0.3 0.7], 'low');")
      and "Wn" in _err108("[b, a] = butter(2, [0.2 0.6], 'high');")
      and "a(1)" in _err108("[h, w] = freqz([1 1], [0 1]);")
      and bool(_err108("w = hamming(5, 'bogus');")))


# phase 109: pwelch/periodogram/spectrogram spectral estimation
_env109 = run_source("""
[pxx_dc, f_dc] = periodogram([1 1 1 1]', [], 4, 4);
t109 = (0:255)';
x109 = cos(2*pi*10*t109/256);
[p109, f109] = pwelch(x109, 64, 32, 256, 256);
[p109b, f109b] = pwelch([x109, 2*x109], 64, 32, 256, 256);
[p109c, f109c] = pwelch(x109, 64, 32, 64, 256, 'centered');
[p109d, f109d] = pwelch(x109);
[s109, fs109, tt109, ps109] = spectrogram(x109, 64, 32, 64, 256);
[s109b, f109e, t109b] = spectrogram(ones(8, 1), ones(4, 1), 0, 4, 4);
[p109e, f109f] = periodogram(x109(1:64), hamming(64), 64, 256, 'power');
""").env
check("periodogram DC exact and pwelch tone peak and power integral",
      np.allclose(_env109["pxx_dc"].ravel(), [1, 0, 0])
      and np.allclose(_env109["f_dc"].ravel(), [0, 1, 2])
      and _env109["f109"][np.argmax(_env109["p109"][:, 0]), 0] == 10
      and abs(np.sum(_env109["p109"]) * 1.0 - 0.5) < 0.02
      and _env109["p109b"].shape == (129, 2)
      and np.allclose(_env109["p109b"][:, 1],
                      4 * _env109["p109b"][:, 0]))
check("pwelch centered and normalised-frequency defaults",
      _env109["p109c"].shape == (64, 1)
      and _env109["f109c"][0, 0] == -128
      and _env109["f109c"][-1, 0] == 124
      and _env109["p109d"].shape == (129, 1)
      and abs(_env109["f109d"][-1, 0] - np.pi) < 1e-12)
check("spectrogram shape, centres, PSD peak and DC segment",
      _env109["s109"].shape == (33, 7)
      and _env109["ps109"].shape == (33, 7)
      and abs(_env109["tt109"][0, 0] - 31.5 / 256) < 1e-12
      and abs(_env109["tt109"][0, 1] - 63.5 / 256) < 1e-12
      and _env109["fs109"][np.argmax(
          _env109["ps109"].max(axis=1)), 0] in (8.0, 12.0)
      and np.allclose(_env109["s109b"][0, :], [4, 4])
      and np.allclose(_env109["t109b"], [[1.5 / 4, 5.5 / 4]]))
_w109 = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(64) / 63)
_x109 = np.cos(2 * np.pi * 10 * np.arange(64) / 256)
_fft109 = np.fft.fft(_w109 * _x109)
_pow109 = np.abs(_fft109[:33]) ** 2 / np.sum(_w109) ** 2
_pow109[1:-1] *= 2
check("periodogram power scaling and bare text plots",
      np.allclose(_env109["p109e"].ravel(), _pow109)
      and any("pwelch" in line for line in run_source(
          "pwelch(cos(2*pi*0.1*(0:255)'), 64, 32, 64, 1000);").output)
      and any("spectrogram" in line for line in run_source(
          "spectrogram(cos(2*pi*0.1*(0:255)'), 64, 32, 64, 1000);"
          ).output))
def _err109(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("pwelch/spectrogram misuse is a Persian error",
      "noverlap" in _err109("p = pwelch(ones(64,1), 32, 32);")
      and "fs" in _err109("p = pwelch(ones(64,1), 32, 16, 64, -1);")
      and "گزینه" in _err109(
          "p = pwelch(ones(64,1), 32, 16, 64, 10, 'bogus');")
      and "بردار" in _err109("s = spectrogram(ones(64,2), 32, 16);")
      and "window" in _err109(
          "p = periodogram(ones(8,1), ones(4,1));"))


# phase 110: interp2/griddata/scatteredInterpolant/meshgrid
_env110 = run_source("""
[X110, Y110] = meshgrid(1:3, 1:2);
[Xn110, Yn110] = ndgrid(1:3, 1:2);
x110 = 0:0.5:2; y110 = 0:0.5:2;
[Xg110, Yg110] = meshgrid(x110, y110);
V110 = Xg110.^2 + Yg110.^2;
v_lin = interp2([0 1], [0 1], [0 1; 2 3], 0.5, 0.5);
v_spl = interp2(x110, y110, V110, 0.3, 0.7, 'spline');
v_cub = interp2(x110, y110, V110, 0.3, 0.7, 'cubic');
v_mak = interp2(x110, y110, V110, 0.3, 0.7, 'makima');
v_near = interp2(x110, y110, V110, 0.3, 0.7, 'nearest');
v_out = interp2(x110, y110, V110, 5, 5);
v_fill = interp2(x110, y110, V110, 5, 5, 'linear', -1);
v_ref = interp2([0 1; 2 3], 1);
v_gridq = interp2(x110, y110, V110, [0 1 2], [0; 1]);
g_lin = griddata([0 1 0 1 0.5]', [0 0 1 1 0.5]', ...
    [0 1 2 3 1.5]', 0.25, 0.25);
g_nat = griddata([0 1 0 1]', [0 0 1 1]', [0 1 2 3]', ...
    0.3, 0.7, 'natural');
g_cub = griddata([0 1 0 1 0.5]', [0 0 1 1 0.5]', ...
    [0 1 2 3 1.5]', 0.5, 0.5, 'cubic');
g_out = griddata([0 1 0 1]', [0 0 1 1]', [0 1 2 3]', 2, 2);
F110 = scatteredInterpolant([0 1 0 1]', [0 0 1 1]', [0 1 2 3]');
f_q = F110(0.5, 0.5); f_out = F110(2, 2);
f_pts = F110([0.5 0.5; 0 0]);
G110 = F110; G110.Method = 'nearest';
f_near = G110(0.4, 0.4); f_still = F110(0.4, 0.4);
H110 = griddedInterpolant(x110, y110, V110, 'spline', 'none');
h_q = H110(0.3, 0.7); h_out = H110(5, 5);
h_cls = class(F110); h_meth = F110.Method;
""").env
check("meshgrid/ndgrid orientation and interp2 linear/refine/grid query",
      np.allclose(_env110["X110"], [[1, 2, 3], [1, 2, 3]])
      and np.allclose(_env110["Y110"], [[1, 1, 1], [2, 2, 2]])
      and _env110["Xn110"].shape == (3, 2)
      and abs(_env110["v_lin"][0, 0] - 1.5) < 1e-12
      and np.allclose(_env110["v_ref"],
                      [[0, 0.5, 1], [1, 1.5, 2], [2, 2.5, 3]])
      and _env110["v_gridq"].shape == (2, 3)
      and abs(_env110["v_gridq"][1, 2] - 5) < 1e-12)
check("interp2 spline/cubic exact on quadratic, makima close, fill",
      abs(_env110["v_spl"][0, 0] - 0.58) < 1e-9
      and abs(_env110["v_cub"][0, 0] - 0.58) < 1e-9
      and abs(_env110["v_mak"][0, 0] - 0.58) < 0.02
      and abs(_env110["v_near"][0, 0] - 0.5) < 1e-12
      and np.isnan(_env110["v_out"][0, 0])
      and _env110["v_fill"][0, 0] == -1)
check("griddata linear/natural exact on a plane, cubic, hull NaN",
      abs(_env110["g_lin"][0, 0] - 0.75) < 1e-9
      and abs(_env110["g_nat"][0, 0] - 1.7) < 1e-9
      and abs(_env110["g_cub"][0, 0] - 1.5) < 1e-9
      and np.isnan(_env110["g_out"][0, 0]))
check("scattered/gridded interpolant call, properties, value copy",
      abs(_env110["f_q"][0, 0] - 1.5) < 1e-12
      and abs(_env110["f_out"][0, 0] - 6) < 1e-9
      and np.allclose(_env110["f_pts"], [[1.5], [0]])
      and _env110["f_near"][0, 0] == 0
      and abs(_env110["f_still"][0, 0] - 1.2) < 1e-9
      and abs(_env110["h_q"][0, 0] - 0.58) < 1e-9
      and np.isnan(_env110["h_out"][0, 0])
      and _env110["h_cls"] == "scatteredInterpolant"
      and _env110["h_meth"] == "linear")
def _err110(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("interp2/griddata misuse is a Persian error",
      "V باید" in _err110("v = interp2([0 1], [0 1], [0 1], 0, 0);")
      and "روش" in _err110(
          "v = griddata([0 1 0]', [0 0 1]', [0 1 2]', 0, 0, 'bogus');")
      and "هم‌خط" in _err110(
          "v = griddata([0 1 2]', [0 1 2]', [0 1 2]', 0.5, 0.5);")
      and "روش" in _err110(
          "F = scatteredInterpolant([0 1 0]', [0 0 1]', "
          "[0 1 2]', 'cubic');")
      and bool(_err110("[X, Y] = meshgrid([1 2; 3 4]);")))



# --- phase 111: glmfit / fitglm / glmval
_env111 = run_source("""
[b111, dev111, st111] = glmfit([zeros(10,1); ones(10,1)], ...
    [1;1;0;0;0;0;0;0;0;0; 1;1;1;1;1;1;1;1;0;0], 'binomial');
[b111c, dev111c] = glmfit([0; 1], [2 10; 8 10], 'binomial');
[bp111, devp111] = glmfit(zeros(4,0), [2;4;4;6], 'poisson');
x111 = (1:6)';
[bn111, devn111, stn111] = glmfit(x111, 1 + 2*x111 + ...
    [0.1;-0.2;0.15;-0.1;0.05;0.0], 'normal');
[br111, ~, ~, ~, ~] = regress(1 + 2*x111 + ...
    [0.1;-0.2;0.15;-0.1;0.05;0.0], [ones(6,1) x111]);
mdl111 = fitglm([zeros(10,1); ones(10,1)], ...
    [1;1;0;0;0;0;0;0;0;0; 1;1;1;1;1;1;1;1;0;0], 'binomial');
p111 = predict(mdl111, [0; 1]);
[yh111, lo111, hi111] = glmval(b111, [0; 1], 'logit', st111);
[bg111, devg111, stg111] = glmfit([0;0;0;1;1;1], ...
    [1.9;2.1;2.0;3.9;4.2;4.0], 'gamma', 'log');
[bo111, devo111] = glmfit([1;2;3;4], [3;5;7;9], 'poisson', ...
    'identity', 'Constant', 'off');
""").env
check("glmfit logistic 2x2 exact log-odds, counts form agrees",
      np.allclose(_env111["b111"].ravel(),
                  [np.log(0.25), np.log(16)], atol=1e-8)
      and np.allclose(_env111["b111c"], _env111["b111"], atol=1e-8)
      and abs(_env111["dev111c"][0, 0]) < 1e-8
      and _env111["dev111"][0, 0] > 19
      and _env111["st111"].data[0][0]["estdisp"][0, 0] == 1
      and _env111["st111"].data[0][0]["dfe"][0, 0] == 18
      and _env111["st111"].data[0][0]["p"][1, 0] < 0.02)
check("glmfit poisson intercept is log mean, identity no-const",
      abs(_env111["bp111"][0, 0] - np.log(4)) < 1e-8
      and abs(_env111["bo111"][0, 0] - 2.4) < 1e-6)
check("glmfit normal equals regress, dispersion is MSE",
      np.allclose(_env111["bn111"], _env111["br111"], atol=1e-8)
      and abs(_env111["stn111"].data[0][0]["estdisp"][0, 0]
              - _env111["devn111"][0, 0] / 4) < 1e-10)
check("fitglm/predict and glmval give group probabilities + CI",
      np.allclose(_env111["p111"].ravel(), [0.2, 0.8], atol=1e-8)
      and np.allclose(_env111["yh111"], _env111["p111"], atol=1e-10)
      and np.all(_env111["lo111"] > 0)
      and np.all(_env111["hi111"] > 0)
      and _env111["mdl111"].data[0][0]["Link"] == "logit")
check("glmfit gamma log link recovers group log-means",
      abs(_env111["bg111"][0, 0] - np.log(2.0)) < 0.01
      and abs(_env111["bg111"][1, 0] - np.log(2.0)) < 0.02
      and _env111["stg111"].data[0][0]["estdisp"][0, 0] > 0)
def _err111(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("glmfit misuse is a Persian error",
      "توزیع" in _err111("b = glmfit([1;2;3], [1;2;3], 'bogus');")
      and "binomial" in _err111(
          "b = glmfit([1;2;3;4], [0;1;2;1], 'binomial');")
      and "پیوند" in _err111(
          "b = glmfit([1;2;3;4], [0;1;1;0], 'binomial', 'bogus');")
      and "gamma" in _err111(
          "b = glmfit([1;2;3;4], [1;-1;2;3], 'gamma');"))



# --- phase 112: kmeans / pdist / linkage / cluster
_env112 = run_source("""
rng(1);
X112 = [0 0; 0.1 0; 0 0.1; 5 5; 5.1 5; 5 5.1];
[idx112, C112, sumd112, D112] = kmeans(X112, 2, 'Replicates', 5);
[idx112b, C112b] = kmeans(X112, 2, 'Start', [0 0; 5 5]);
[idx112c, C112c] = kmeans([0 0; 0 2; 10 10; 10 12], 2, ...
    'Distance', 'cityblock', 'Start', [0 0; 10 10]);
d112 = pdist([0 0; 3 4; 6 8]);
dc112 = pdist([0 0; 3 4], 'cityblock');
D2112 = pdist2([0 0; 1 1], [0 0; 3 4]);
Zf112 = squareform(d112);
db112 = squareform(Zf112);
Z112 = linkage([0; 1; 4; 9], 'average');
Zs112 = linkage([0; 1; 4; 9], 'single');
T112 = cluster(Z112, 'maxclust', 2);
T112c = cluster(Z112, 'cutoff', 2);
c112 = cophenet(Z112, pdist([0; 1; 4; 9]));
[H112, Td112, perm112] = dendrogram(Z112);
Zw112 = linkage(X112, 'ward');
Tw112 = cluster(Zw112, 'maxclust', 2);
""").env
check("kmeans recovers two blobs, sumd and D consistent",
      set(_env112["idx112"][:3].ravel()) != set()
      and len(set(_env112["idx112"][:3].ravel())) == 1
      and len(set(_env112["idx112"][3:].ravel())) == 1
      and _env112["idx112"][0, 0] != _env112["idx112"][3, 0]
      and np.allclose(sorted(_env112["sumd112"].ravel()),
                      [0.0133333, 0.0133333], atol=1e-6)
      and abs(_env112["D112"][0, int(_env112["idx112"][0, 0]) - 1]
              - 0.0022222) < 1e-6
      and np.allclose(_env112["C112b"],
                      [[1/30, 1/30], [5 + 1/30, 5 + 1/30]],
                      atol=1e-9))
check("kmeans cityblock centroid is the median",
      np.allclose(_env112["C112c"], [[0, 1], [10, 11]]))
check("pdist/pdist2/squareform exact values and round trip",
      np.allclose(_env112["d112"], [[5, 10, 5]])
      and _env112["dc112"][0, 0] == 7
      and np.allclose(_env112["D2112"],
                      [[0, 5], [np.sqrt(2), np.sqrt(13)]])
      and np.allclose(_env112["Zf112"],
                      [[0, 5, 10], [5, 0, 5], [10, 5, 0]])
      and np.allclose(_env112["db112"], _env112["d112"]))
check("linkage average/single heights and 1-based ids",
      np.allclose(_env112["Z112"],
                  [[1, 2, 1], [3, 5, 3.5], [4, 6, 22/3]])
      and np.allclose(_env112["Zs112"][:, 2], [1, 3, 5]))
check("cluster maxclust/cutoff and cophenet",
      np.allclose(_env112["T112"].ravel(), [1, 1, 1, 2])
      and len(set(_env112["T112c"].ravel())) == 3
      and abs(_env112["c112"][0, 0] - 0.89483218) < 1e-6
      and len(set(_env112["Tw112"][:3].ravel())) == 1
      and _env112["Tw112"][0, 0] != _env112["Tw112"][3, 0])
check("dendrogram text tree and leaf order",
      "7.333" in _env112["H112"]
      and sorted(_env112["perm112"].ravel()) == [1, 2, 3, 4])
def _err112(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("clustering misuse is a Persian error",
      "k" in _err112("idx = kmeans([1;2], 5);")
      and "Distance" in _err112(
          "idx = kmeans([1;2;3], 2, 'Distance', 'bogus');")
      and "فاصله" in _err112("d = pdist([1;2], 'bogus');")
      and "روش" in _err112("Z = linkage([1;2;3], 'bogus');")
      and "maxclust" in _err112(
          "T = cluster(linkage([1;2;3]), 'maxclust', 9);"))



# --- phase 113: pca / pcacov / pcares
_env113 = run_source("""
X113 = [1 2; 2 4; 3 6; 4 8];
[coeff113, score113, latent113, tsq113, expl113, mu113] = pca(X113);
[coeff113e, score113e, latent113e] = pca(X113, 'Algorithm', 'eig');
[coeff113n, score113n, latent113n] = pca(X113, 'NumComponents', 1);
rng(3);
Y113 = randn(50, 3) * [2 0.5 0; 0 1 0.3; 0 0 0.2];
[cy113, sy113, ly113, ty113, ey113, my113] = pca(Y113);
[c113, l113, e113] = pcacov([2 1; 1 2]);
[res113, rec113] = pcares(X113, 1);
[res113f, rec113f] = pcares(Y113, 3);
""").env
check("pca rank-1 data: coeff direction, latent, explained, mu",
      np.allclose(_env113["coeff113"][:, 0],
                  [1/np.sqrt(5), 2/np.sqrt(5)], atol=1e-12)
      and abs(_env113["latent113"][0, 0] - 25/3) < 1e-10
      and abs(_env113["latent113"][1, 0]) < 1e-12
      and np.allclose(_env113["expl113"].ravel(), [100, 0],
                      atol=1e-9)
      and np.allclose(_env113["mu113"], [[2.5, 5]])
      and np.allclose(_env113["score113"][:, 1], 0, atol=1e-12))
check("pca eig algorithm and NumComponents agree with svd",
      np.allclose(np.abs(_env113["coeff113e"]),
                  np.abs(_env113["coeff113"]), atol=1e-10)
      and np.allclose(_env113["latent113e"],
                      _env113["latent113"], atol=1e-10)
      and _env113["coeff113n"].shape == (2, 1)
      and _env113["score113n"].shape == (4, 1))
check("pca score covariance is diag(latent), tsquared sums",
      np.allclose(np.cov(_env113["sy113"].T),
                  np.diag(_env113["ly113"].ravel()), atol=1e-10)
      and abs(_env113["ey113"].sum() - 100) < 1e-9
      and abs(_env113["ty113"].sum() - 3 * 49) < 1e-6
      and np.allclose(_env113["cy113"].T @ _env113["cy113"],
                      np.eye(3), atol=1e-12))
check("pcacov exact eigenpairs, pcares reconstruction",
      np.allclose(_env113["l113"].ravel(), [3, 1])
      and np.allclose(_env113["e113"].ravel(), [75, 25])
      and np.allclose(np.abs(_env113["c113"]),
                      np.full((2, 2), 1/np.sqrt(2)))
      and np.abs(_env113["res113"]).max() < 1e-12
      and np.allclose(_env113["rec113"], _env113["X113"],
                      atol=1e-12)
      and np.abs(_env113["res113f"]).max() < 1e-10)
def _err113(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("pca misuse is a Persian error",
      "NumComponents" in _err113(
          "c = pca([1 2; 3 4], 'NumComponents', 5);")
      and "Algorithm" in _err113(
          "c = pca([1 2; 3 4], 'Algorithm', 'bogus');")
      and "متقارن" in _err113("c = pcacov([1 2; 0 1]);")
      and "ndim" in _err113("r = pcares([1 2; 3 4], 3);"))



# --- phase 114: classify / knnsearch / fitcknn / fitctree
_env114 = run_source("""
tr114 = [0 0; 0 2; 2 0; 2 2; 10 10; 10 12; 12 10; 12 12];
g114 = [1; 1; 1; 1; 2; 2; 2; 2];
[c114, e114, p114, lp114, cf114] = classify([1 1; 11 11; 6 6], tr114, g114);
[c114q, e114q] = classify([1 1; 11 11], tr114, g114, 'quadratic');
[c114d, e114d] = classify([1 1; 11 11], tr114, g114, 'diaglinear', 'uniform');
[c114m] = classify([1 1; 11 11], tr114, g114, 'mahalanobis');
[cs114, es114] = classify([1; 11], [0; 1; 2; 8; 9; 10], {'a'; 'a'; 'a'; 'b'; 'b'; 'b'});
[idx114, D114] = knnsearch([0 0; 3 4; 6 8], [0 1; 6 7], 'K', 2);
[idx114c, D114c] = knnsearch([0 0; 3 4], [1 1], 'Distance', 'cityblock');
mdl114 = fitcknn([0; 1; 8; 9; 10], [1; 1; 2; 2; 2], 'NumNeighbors', 3);
[lab114, sc114] = predict(mdl114, [2; 9]);
mdlw114 = fitcknn([0; 2; 3], [1; 2; 2], 'NumNeighbors', 3, 'DistanceWeight', 'inverse');
[labw114, scw114] = predict(mdlw114, 0);
tr114t = fitctree([0; 1; 8; 9], [1; 1; 2; 2], 'MinParentSize', 2);
[labt114, sct114] = predict(tr114t, [2; 7]);
X114 = [0 0; 0 1; 1 0; 1 1; 5 5; 5 6; 6 5; 6 6];
y114 = [1; 1; 1; 2; 2; 2; 2; 2];
tr114b = fitctree(X114, y114, 'MinParentSize', 2, 'MaxNumSplits', 1);
[labb114, scb114] = predict(tr114b, X114);
""").env
check("classify linear/quadratic/diag/mahalanobis and posterior",
      np.allclose(_env114["c114"].ravel()[:2], [1, 2])
      and _env114["e114"][0, 0] == 0
      and np.allclose(_env114["p114"].sum(axis=1), 1)
      and abs(_env114["p114"][2, 0] - 0.5) < 1e-12
      and np.allclose(np.exp(_env114["lp114"]), _env114["p114"],
                      atol=1e-12)
      and np.allclose(_env114["c114q"].ravel(), [1, 2])
      and np.allclose(_env114["c114d"].ravel(), [1, 2])
      and np.allclose(_env114["c114m"].ravel(), [1, 2])
      and _env114["e114q"][0, 0] == 0)
check("classify coeff pairwise discriminant sign and cell labels",
      _env114["cf114"].data[0][1]["const"][0, 0]
      + float(_env114["cf114"].data[0][1]["linear"].ravel()
              @ np.array([1.0, 1.0])) > 0
      and _env114["cf114"].data[0][1]["const"][0, 0]
      + float(_env114["cf114"].data[0][1]["linear"].ravel()
              @ np.array([11.0, 11.0])) < 0
      and _env114["cs114"].data == [["a"], ["b"]]
      and _env114["es114"][0, 0] == 0)
check("knnsearch idx and distances exact",
      np.allclose(_env114["idx114"], [[1, 2], [3, 2]])
      and np.allclose(_env114["D114"],
                      [[1, np.sqrt(18)], [1, np.sqrt(18)]])
      and np.allclose(_env114["D114c"], [[2]]))
check("fitcknn predict labels and vote scores",
      np.allclose(_env114["lab114"].ravel(), [1, 2])
      and np.allclose(_env114["sc114"][0], [2/3, 1/3])
      and np.allclose(_env114["sc114"][1], [0, 1])
      and _env114["labw114"][0, 0] == 1
      and np.allclose(_env114["scw114"], [[1, 0]]))
check("fitctree split point, leaf scores, one-split tree",
      abs(_env114["tr114t"].data[0][0]["CutPoint"][0, 0] - 4.5)
      < 1e-12
      and np.allclose(_env114["labt114"].ravel(), [1, 2])
      and np.allclose(_env114["sct114"], [[1, 0], [0, 1]])
      and np.mean(_env114["labb114"].ravel()
                  == _env114["y114"].ravel()) >= 7/8)
def _err114(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("classification misuse is a Persian error",
      "type" in _err114(
          "c = classify([1], [0; 2], [1; 2], 'bogus');")
      and "prior" in _err114(
          "c = classify([1], [0; 2; 3; 4], [1; 1; 2; 2], "
          "'linear', [0.5 0.6]);")
      and "K" in _err114("i = knnsearch([0; 1], [0], 'K', 5);")
      and "NumNeighbors" in _err114(
          "m = fitcknn([0; 1], [1; 2], 'NumNeighbors', 0);")
      and "SplitCriterion" in _err114(
          "m = fitctree([0; 1], [1; 2], 'SplitCriterion', 'x');"))



# --- phase 115: mvnrnd/mvnpdf/mvncdf and copula family
_env115 = run_source("""
rng(1);
R115 = mvnrnd([1 2], [1 0.5; 0.5 2], 20000);
rng(1);
R115b = mvnrnd([1 2], [1 0.5; 0.5 2], 20000);
Rs115 = mvnrnd([0 0], [1 1; 1 1], 50);
y115 = mvnpdf([0 0; 1 0], [0 0], eye(2));
p115 = mvncdf([0 0], [0 0], eye(2));
pr115 = mvncdf([-1 -1], [1 1], [0 0], eye(2));
pc115 = mvncdf([0 0], [0 0], [1 0.5; 0.5 1]);
rng(2);
U115 = copularnd('Gaussian', [1 0.8; 0.8 1], 4000);
rho115 = copulafit('Gaussian', U115);
rng(3);
Uc115 = copularnd('Clayton', 2, 4000);
th115 = copulafit('Clayton', Uc115);
rng(4);
Ut115 = copularnd('t', [1 0.7; 0.7 1], 5, 3000);
[rhot115, nu115] = copulafit('t', Ut115);
pdf115 = copulapdf('Gaussian', [0.5 0.5], [1 0.5; 0.5 1]);
cdf115 = copulacdf('Clayton', [0.5 0.5], 2);
cdfg115 = copulacdf('Gaussian', [0.5 0.5], eye(2));
tau115 = copulastat('Clayton', 2);
taug115 = copulastat('Gumbel', 2);
tauf115 = copulastat('Frank', 5);
sp115 = copulastat('Gaussian', [1 0.5; 0.5 1], 'type', 'spearman');
""").env
check("mvnrnd sample moments, reproducibility, singular Sigma",
      np.allclose(_env115["R115"].mean(axis=0), [1, 2], atol=0.05)
      and np.allclose(np.cov(_env115["R115"].T),
                      [[1, 0.5], [0.5, 2]], atol=0.08)
      and np.array_equal(_env115["R115"], _env115["R115b"])
      and np.allclose(_env115["Rs115"][:, 0],
                      _env115["Rs115"][:, 1], atol=1e-12))
check("mvnpdf/mvncdf exact independent and correlated values",
      np.allclose(_env115["y115"].ravel(),
                  [1/(2*np.pi), np.exp(-0.5)/(2*np.pi)], atol=1e-12)
      and abs(_env115["p115"][0, 0] - 0.25) < 1e-9
      and abs(_env115["pr115"][0, 0] - 0.4660649427) < 1e-7
      and abs(_env115["pc115"][0, 0]
              - (0.25 + np.arcsin(0.5)/(2*np.pi))) < 1e-7)
check("copularnd/copulafit recover Gaussian, Clayton, t params",
      abs(_env115["rho115"][0, 1] - 0.8) < 0.05
      and abs(_env115["th115"][0, 0] - 2) < 0.35
      and abs(_env115["rhot115"][0, 1] - 0.7) < 0.07
      and 2 <= _env115["nu115"][0, 0] <= 15
      and np.all((_env115["U115"] > 0) & (_env115["U115"] < 1)))
check("copulapdf/copulacdf/copulastat exact values",
      abs(_env115["pdf115"][0, 0] - 1/np.sqrt(0.75)) < 1e-12
      and abs(_env115["cdf115"][0, 0] - 1/np.sqrt(7)) < 1e-12
      and abs(_env115["cdfg115"][0, 0] - 0.25) < 1e-9
      and _env115["tau115"][0, 0] == 0.5
      and _env115["taug115"][0, 0] == 0.5
      and abs(_env115["tauf115"][0, 0] - 0.4567) < 2e-3
      and abs(_env115["sp115"][0, 1]
              - 6/np.pi*np.arcsin(0.25)) < 1e-12)
def _err115(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("multivariate/copula misuse is a Persian error",
      "نیمه‌معین" in _err115(
          "R = mvnrnd([0 0], [1 2; 2 1], 5);")
      and "تکین" in _err115(
          "y = mvnpdf([0 0], [0 0], [1 1; 1 1]);")
      and "theta" in _err115(
          "U = copularnd('Clayton', -1, 5);")
      and "خانواده" in _err115(
          "U = copularnd('bogus', 1, 5);")
      and "nu" in _err115(
          "U = copularnd('t', [1 0; 0 1], 5);"))



# --- phase 116: Hotelling T2 test and charts
_env116 = run_source("""
[h116, p116, T2116, st116] = hotellingt2([1; 2; 3; 4; 5], 0);
[h116b, p116b, T2116b] = hotellingt2([1; 2; 3; 4; 5], 3);
X116 = [0 0; 1 0; 0 1; 1 1; 0.5 0.5];
Y116 = X116 + 10;
[h116c, p116c, T2116c, st116c] = hotellingt2(X116, Y116);
rng(1);
Xc116 = mvnrnd([0 0], eye(2), 100);
Xc116(50, :) = [8 8];
[t2116, ucl116, idx116, stc116] = t2chart(Xc116);
[t2116p2, ucl116p2, idx116p2] = t2chart(Xc116, 'Phase', 2);
[t2116k, ucl116k, idx116k] = t2chart(Xc116, 'Mu', [0 0], 'Cov', eye(2));
[tm116, um116, im116, z116] = mewma(Xc116, 0.2);
[tm1161, um1161, im1161, z1161] = mewma(Xc116, 1, 'Mu', [0 0], 'Cov', eye(2));
""").env
check("hotellingt2 one-sample reduces to t-test, null not rejected",
      _env116["h116"][0, 0] == 1
      and abs(_env116["T2116"][0, 0] - 18) < 1e-12
      and abs(_env116["p116"][0, 0] - 0.0132356) < 1e-6
      and abs(_env116["st116"].data[0][0]["F"][0, 0] - 18) < 1e-12
      and _env116["h116b"][0, 0] == 0
      and _env116["T2116b"][0, 0] == 0
      and _env116["p116b"][0, 0] == 1)
check("hotellingt2 two-sample exact pooled value",
      _env116["h116c"][0, 0] == 1
      and abs(_env116["T2116c"][0, 0] - 2000) < 1e-9
      and _env116["p116c"][0, 0] < 1e-6
      and np.allclose(_env116["st116c"].data[0][0]["df"],
                      [[2, 7]]))
check("t2chart flags the planted outlier in both phases",
      list(_env116["idx116"].ravel()) == [50]
      and list(_env116["idx116p2"].ravel()) == [50]
      and list(_env116["idx116k"].ravel()) == [50]
      and abs(_env116["ucl116k"][0, 0]
              - (-2 * np.log(0.0027))) < 1e-9
      and _env116["ucl116p2"][0, 0] > _env116["ucl116"][0, 0] > 0
      and abs(_env116["t2116"].sum() - 2 * 99) < 1e-8)
check("mewma flags shift, lambda=1 is the plain T2",
      50 in list(_env116["im116"].ravel())
      and abs(_env116["um116"][0, 0]
              - (-2 * np.log(0.0027))) < 1e-9
      and np.allclose(_env116["z1161"], _env116["Xc116"])
      and abs(_env116["tm1161"][49, 0] - 128) < 1e-9
      and list(_env116["im1161"].ravel()) == [50])
def _err116(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("Hotelling misuse is a Persian error",
      "Alpha" in _err116(
          "[h, p] = hotellingt2([1; 2; 3], 0, 'Alpha', 2);")
      and "تکین" in _err116(
          "[h, p] = hotellingt2([1 2; 2 4; 3 6; 4 8], [0 0]);")
      and "Phase" in _err116(
          "[t, u] = t2chart([1 2; 3 4; 5 6; 7 9], 'Phase', 3);")
      and "lambda" in _err116(
          "[t, u] = mewma([1 2; 3 4; 5 6], 0);"))


# --- phase 117: scenario-robust optimisation
_env117 = run_source("""
C117 = [1 4; 3 1];
[x117, o117, t117, i117] = robustopt(C117, [-1 -1], -1);
[x117e, o117e, t117e, i117e] = robustopt(C117, [-1 -1], -1, ...
    'Criterion', 'expected', 'Prob', [0.75 0.25]);
[x117c, o117c] = robustopt(C117, [-1 -1], -1, ...
    'Criterion', 'cvar', 'Alpha', 0.5);
[x117r, o117r] = robustopt(C117, [-1 -1], -1, ...
    'Criterion', 'regret');
[x117i, o117i, t117i, i117i] = robustopt(C117, [1 0; -1 0], ...
    [0; -1]);
""").env
check("robustopt minmax balances the two scenarios",
      np.allclose(_env117["x117"].ravel(), [0.6, 0.4])
      and abs(_env117["o117"][0, 0] - 2.2) < 1e-9
      and np.allclose(_env117["t117"][:, 2], [2.2, 2.2])
      and np.allclose(_env117["t117"][:, 3], [1.2, 1.2])
      and abs(_env117["i117"].data[0][0]["worst"][0, 0]
              - 2.2) < 1e-9)
check("robustopt expected follows the probabilities",
      np.allclose(_env117["x117e"].ravel(), [1, 0])
      and abs(_env117["o117e"][0, 0] - 1.5) < 1e-9
      and np.allclose(_env117["t117e"][:, 2], [1, 3])
      and abs(_env117["i117e"].data[0][0]["cvar"][0, 0]
              - 3) < 1e-9
      and abs(_env117["i117e"].data[0][0]["maxRegret"][0, 0]
              - 2) < 1e-9)
check("robustopt cvar at alpha 0.5 is the worst scenario",
      np.allclose(_env117["x117c"].ravel(), [0.6, 0.4])
      and abs(_env117["o117c"][0, 0] - 2.2) < 1e-9)
check("robustopt minmax regret against per-scenario optima",
      np.allclose(_env117["x117r"].ravel(), [0.6, 0.4])
      and abs(_env117["o117r"][0, 0] - 1.2) < 1e-9)
check("robustopt infeasible is exitflag -2 with empty outputs",
      _env117["x117i"].size == 0 and _env117["o117i"].size == 0
      and _env117["i117i"].data[0][0]["exitflag"][0, 0] == -2)
def _err117(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("robustopt misuse is a Persian error",
      "criterion" in _err117(
          "[x, o] = robustopt([1 2], [], [], [], [], "
          "'Criterion', 'bogus');")
      and "Prob" in _err117(
          "[x, o] = robustopt([1 2; 3 4], [], [], [], [], "
          "'Prob', [1 1 1]);")
      and "Alpha" in _err117(
          "[x, o] = robustopt([1 2], [], [], [], [], "
          "'Criterion', 'cvar', 'Alpha', 1);"))



# --- phase 118: aggregate production planning
_env118 = run_source("""
[plan118, tot118, tbl118, info118] = prodplan([50 150], 80, 50, ...
    1, 3, 0.5);
[plan118b, tot118b, tbl118b, info118b] = prodplan(100, 60, 0, 1, ...
    3, 0.5, 'BacklogCost', 10);
[plan118i, tot118i, tbl118i, info118i] = prodplan(100, 60, 0, 1, ...
    3, 0.5);
[plan118s, tot118s] = prodplan(100, 60, 0, 1, 3, 0.5, ...
    'SubCap', 100, 'SubCost', 2);
[plan118v, tot118v] = prodplan([50 150], [80 80], [0 50], 1, 3, ...
    0.4, 'InitialInventory', 30);
""").env
check("prodplan prebuilds regular instead of overtime",
      np.allclose(_env118["plan118"],
                  [[80, 0, 0, 30, 0], [80, 40, 0, 0, 0]])
      and abs(_env118["tot118"][0, 0] - 295) < 1e-9
      and abs(_env118["info118"].data[0][0]["holdingCost"][0, 0]
              - 15) < 1e-9
      and abs(_env118["info118"].data[0][0]["overtimeCost"][0, 0]
              - 120) < 1e-9
      and np.allclose(_env118["tbl118"][:, 1], [50, 150]))
check("prodplan backlog is priced when allowed",
      np.allclose(_env118["plan118b"], [[60, 0, 0, 0, 40]])
      and abs(_env118["tot118b"][0, 0] - 460) < 1e-9
      and _env118["info118b"].data[0][0]["maxBacklog"][0, 0]
      == 40)
check("prodplan infeasible without backlog is exitflag -2",
      _env118["plan118i"].size == 0
      and _env118["info118i"].data[0][0]["exitflag"][0, 0] == -2)
check("prodplan subcontracting beats backlog",
      np.allclose(_env118["plan118s"], [[60, 0, 40, 0, 0]])
      and abs(_env118["tot118s"][0, 0] - 140) < 1e-9)
check("prodplan per-period caps and initial inventory",
      np.allclose(_env118["plan118v"],
                  [[80, 0, 0, 60, 0], [80, 10, 0, 0, 0]])
      and abs(_env118["tot118v"][0, 0] - 214) < 1e-9)
def _err118(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("prodplan misuse is a Persian error",
      "SubCost" in _err118(
          "[p, t] = prodplan(100, 60, 0, 1, 3, 0.5, "
          "'SubCap', 10);")
      and "منفی" in _err118(
          "[p, t] = prodplan([-5 10], 60, 0, 1, 3, 0.5);"))



# --- phase 119: Clarke-Wright vehicle routing
_env119 = run_source("""
P119 = [0 0; 1 0; 2 0; -1 0; -2 0];
[routes119, tot119, tbl119, info119] = vrp(P119, [1 1 1 1], 2, ...
    'Coords', true);
r119a = routes119{1};
r119b = routes119{2};
[routes119w, tot119w] = vrp(P119, [1 1 1 1], 4, 'Coords', true);
Q119 = [0 0; 1 1; 1 -1; -1 -1; -1 1];
[routes119q, tot119q, tbl119q] = vrp(Q119, [1 1 1 1], 2, ...
    'Coords', true);
[routes119v, tot119v, tbl119v, info119v] = vrp(Q119, [0 1 1 1 1], ...
    2, 'Vehicles', 2, 'Coords', true);
""").env
check("vrp Clarke-Wright splits the line at capacity",
      list(_env119["r119a"].ravel()) == [1, 2, 3, 1]
      and list(_env119["r119b"].ravel()) == [1, 4, 5, 1]
      and abs(_env119["tot119"][0, 0] - 8) < 1e-9
      and np.allclose(_env119["tbl119"][:, 2], [2, 2])
      and _env119["info119"].data[0][0]["nRoutes"][0, 0] == 2)
check("vrp one vehicle covers the whole line",
      abs(_env119["tot119w"][0, 0] - 8) < 1e-9
      and _env119["routes119w"].shape == (1, 1))
check("vrp square pairs neighbours at capacity 2",
      abs(_env119["tot119q"][0, 0]
          - 2 * (2 + 2 * np.sqrt(2))) < 1e-9
      and np.allclose(_env119["tbl119q"][:, 1], [2, 2]))
check("vrp per-node demand and vehicle cap honoured",
      abs(_env119["tot119v"][0, 0] - _env119["tot119q"][0, 0])
      < 1e-9
      and _env119["info119v"].data[0][0]["vehicles"][0, 0] == 2)
def _err119(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("vrp misuse is a Persian error",
      "ظرفیت" in _err119(
          "[r, t] = vrp([0 1; 1 0], [5], 2);")
      and "متقارن" in _err119(
          "[r, t] = vrp([0 1 2; 1 0 1; 9 1 0], [1 1], 2);")
      and "خودرو لازم" in _err119(
          "[r, t] = vrp([0 0; 1 1; 1 -1; -1 -1; -1 1], "
          "[1 1 1 1], 2, 'Coords', true, 'Vehicles', 1);"))


# --- phase 120: quadratic assignment facility layout
_env120 = run_source("""
[asg120, cost120, tbl120, info120] = qap( ...
    [0 10 1; 10 0 10; 1 10 0], [0 1 10; 1 0 9; 10 9 0]);
[asg120b, cost120b] = qap([0 5 0; 0 0 0; 0 0 0], ...
    [0 1 100; 100 0 1; 1 100 0]);
""").env
check("qap exact optimum on the hand-computed layout",
      list(_env120["asg120"].ravel()) == [1, 2, 3]
      and abs(_env120["cost120"][0, 0] - 220) < 1e-9
      and np.allclose(_env120["tbl120"],
                      [[1, 1], [2, 2], [3, 3]])
      and _env120["info120"].data[0][0]["exact"][0, 0] == 1)
check("qap directed flow picks the cheap direction",
      abs(_env120["cost120b"][0, 0] - 5) < 1e-9
      and list(_env120["asg120b"].ravel()) == [1, 2, 3])
_F120 = np.ones((10, 10)) - np.eye(10)
for _i in range(9):
    _F120[_i, _i + 1] = _F120[_i + 1, _i] = 10
_pos120 = np.array([0, 9, 1, 8, 2, 7, 3, 6, 4, 5], dtype=float)
_D120 = np.abs(_pos120[:, None] - _pos120[None, :])
def _lit120(M):
    return "[" + "; ".join(
        " ".join(f"{v:g}" for v in row) for row in M) + "]"
_env120c = run_source(
    f"[asg120c, cost120c, tbl120c, info120c] = "
    f"qap({_lit120(_F120)}, {_lit120(_D120)});").env
_id120 = float(np.sum(_F120 * _D120))
check("qap heuristic above 8 facilities beats identity",
      sorted(_env120c["asg120c"].ravel().tolist())
      == list(range(1, 11))
      and _env120c["cost120c"][0, 0] < _id120
      and _env120c["info120c"].data[0][0]["exact"][0, 0] == 0)
def _err120(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("qap misuse is a Persian error",
      "منفی" in _err120("[a, c] = qap([0 -1; 0 0], [0 1; 1 0]);")
      and "هم‌اندازه" in _err120(
          "[a, c] = qap([0 1; 1 0], [0 1 2; 1 0 1; 2 1 0]);"))


# --- phase 121: permutation flow shop NEH/CDS
_env121 = run_source("""
[seq121, ms121, tbl121, info121] = flowshop([3 2; 2 4; 4 1]);
[seq121b, ms121b] = flowshop([2 3 2; 4 1 3; 3 2 4]);
[seq121c, ms121c] = flowshop([5 2 4 3; 3 6 2 5; 4 3 5 2; ...
    2 5 3 6; 6 4 2 3; 3 2 6 4]);
[seq121d, ms121d] = flowshop([5 2 4 3; 3 6 2 5; 4 3 5 2; ...
    2 5 3 6; 6 4 2 3; 3 2 6 4], 'Method', 'cds');
""").env
check("flowshop NEH two-machine Johnson optimum",
      list(_env121["seq121"].ravel()) == [2, 1, 3]
      and _env121["ms121"][0, 0] == 10
      and np.allclose(_env121["tbl121"],
                      [[2, 2, 6], [1, 5, 8], [3, 9, 10]])
      and _env121["info121"].data[0][0]["totalIdle"][0, 0] == 4)
import itertools as _it121
def _ms121(P, seq):
    C = [0.0] * P.shape[1]
    for job in seq:
        run = 0.0
        for k in range(P.shape[1]):
            run = max(run, C[k]) + P[job, k]
            C[k] = run
    return C[-1]
_P121 = np.array([[2, 3, 2], [4, 1, 3], [3, 2, 4]], dtype=float)
_opt121 = min(_ms121(_P121, p)
              for p in _it121.permutations(range(3)))
check("flowshop NEH three-machine reaches enumerated optimum",
      _env121["ms121b"][0, 0] == _opt121 == 14
      and sorted(_env121["seq121b"].ravel().tolist()) == [1, 2, 3])
_P121c = np.array([[5, 2, 4, 3], [3, 6, 2, 5], [4, 3, 5, 2],
                   [2, 5, 3, 6], [6, 4, 2, 3], [3, 2, 6, 4]],
                  dtype=float)
_opt121c = min(_ms121(_P121c, p)
               for p in _it121.permutations(range(6)))
check("flowshop NEH beats CDS on the 6x4 case, both feasible",
      _env121["ms121c"][0, 0] == _opt121c == 33
      and _env121["ms121d"][0, 0] == 34
      and sorted(_env121["seq121d"].ravel().tolist())
      == list(range(1, 7)))
def _err121(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("flowshop misuse is a Persian error",
      "منفی" in _err121("[s, m] = flowshop([3 -1; 2 4]);")
      and "Method" in _err121(
          "[s, m] = flowshop([3 1; 2 4], 'Method', 'xyz');"))


# --- phase 122: U-shaped line balancing, parallel stations
_env122 = run_source("""
[asg122, loads122, eff122, idle122, info122] = ...
    ulinebal([6 6 6], [0; 1; 2], 12);
[asg122s, loads122s] = ulinebal([6 6 6], [0; 1; 2], 12, ...
    'Shape', 'straight');
[asg122p, loads122p, eff122p, idle122p, info122p] = ...
    ulinebal([15 5], [], 10, 'Parallel', 2);
[asg122q, loads122q, eff122q, idle122q, info122q] = ...
    ulinebal([9 9 9], [], 10, 'Parallel', 2);
""").env
check("ulinebal crossover station takes chain ends",
      list(_env122["asg122"].ravel()) == [1, 2, 1]
      and list(_env122["loads122"].ravel()) == [12, 6]
      and abs(_env122["eff122"][0, 0] - 0.75) < 1e-12
      and _env122["info122"].data[0][0]["stations"][0, 0] == 2)
check("ulinebal straight shape matches front-only filling",
      list(_env122["asg122s"].ravel()) == [1, 1, 2]
      and list(_env122["loads122s"].ravel()) == [12, 6])
check("ulinebal parallel copies carry a task longer than cycle",
      list(_env122["asg122p"].ravel()) == [1, 1]
      and list(_env122["loads122p"].ravel()) == [20]
      and abs(_env122["eff122p"][0, 0] - 1) < 1e-12
      and _env122["info122p"].data[0][0]["workers"][0, 0] == 2
      and list(_env122["info122p"].data[0][0]["parallel"]
               .ravel()) == [2])
check("ulinebal parallel packing counts workers in efficiency",
      list(_env122["loads122q"].ravel()) == [18, 9]
      and abs(_env122["eff122q"][0, 0] - 0.9) < 1e-12
      and _env122["info122q"].data[0][0]["workers"][0, 0] == 3)
def _err122(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("ulinebal misuse is a Persian error",
      "Parallel" in _err122(
          "[a, l] = ulinebal([15 5], [], 10);")
      and "Shape" in _err122(
          "[a, l] = ulinebal([5 5], [], 10, 'Shape', 'x');")
      and "دور" in _err122(
          "[a, l] = ulinebal([5 5], [2; 1], 10);"))



# --- phase 123: closed Gordon-Newell network, Buzen convolution
_env123 = run_source("""
[tbl123, X123, info123] = gordonnewell([0 1; 1 0], [1 1], 2);
[tbl123b, X123b, info123b] = gordonnewell([0 1; 1 0], [2 1], 1);
[tbl123c, X123c] = gordonnewell([0 1; 1 0], [1 1], 2, [2 1]);
[tbl123d, X123d, info123d] = gordonnewell(...
    [0 0.5 0.5; 1 0 0; 1 0 0], [1 1 1], 1);
[tbl123e, X123e] = gordonnewell([0 1; 1 0], [1 1], 2, [inf 1]);
""").env
check("gordonnewell symmetric two-node exact convolution",
      abs(_env123["X123"][0, 0] - 2 / 3) < 1e-12
      and np.allclose(_env123["tbl123"][:, 3], [1, 1])
      and np.allclose(_env123["tbl123"][:, 5], [1.5, 1.5])
      and abs(_env123["info123"].data[0][0]["cycleTime"][0, 0]
              - 3) < 1e-12)
check("gordonnewell single customer splits by demand",
      abs(_env123["X123b"][0, 0] - 2 / 3) < 1e-12
      and np.allclose(_env123["tbl123b"][:, 3], [1 / 3, 2 / 3])
      and np.allclose(_env123["tbl123b"][:, 2], [1 / 3, 2 / 3])
      and _env123["info123b"].data[0][0]["bottleneck"][0, 0] == 2)
check("gordonnewell multi-server node relieves the queue",
      abs(_env123["X123c"][0, 0] - 0.8) < 1e-12
      and np.allclose(_env123["tbl123c"][:, 3], [0.8, 1.2])
      and np.allclose(_env123["tbl123c"][:, 4], [0, 0.4])
      and np.allclose(_env123["tbl123c"][:, 2], [0.4, 0.8]))
check("gordonnewell branching visit ratios",
      np.allclose(_env123["tbl123d"][:, 0], [1, 0.5, 0.5])
      and abs(_env123["X123d"][0, 0] - 0.5) < 1e-12
      and np.allclose(_env123["tbl123d"][:, 3], [0.5, 0.25, 0.25])
      and np.allclose(_env123["info123d"].data[0][0]["demand"]
                      .ravel(), [1, 0.5, 0.5]))
check("gordonnewell delay node has no queue or utilisation",
      abs(_env123["X123e"][0, 0] - 0.8) < 1e-12
      and np.allclose(_env123["tbl123e"][:, 2], [0, 0.8])
      and np.allclose(_env123["tbl123e"][:, 4], [0, 0.4]))
def _err123(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("gordonnewell misuse is a Persian error",
      "مجموعش" in _err123(
          "[t, X] = gordonnewell([0 0.5; 1 0], [1 1], 2);")
      and "همبند" in _err123(
          "[t, X] = gordonnewell([1 0; 0 1], [1 1], 2);")
      and "جمعیت" in _err123(
          "[t, X] = gordonnewell([0 1; 1 0], [1 1], 0);"))



# --- phase 124: network reliability, minimal paths and cuts
_env124 = run_source("""
[R124, paths124, cuts124, info124] = relnet([1 2; 2 3], ...
    [0.9 0.8], 1, 3);
[R124b, paths124b, cuts124b, info124b] = relnet([1 2; 1 2], ...
    [0.9 0.8], 1, 2);
[R124c, paths124c, cuts124c, info124c] = relnet(...
    [1 2; 1 3; 2 4; 3 4; 2 3], 0.9*ones(1, 5), 1, 4);
[R124d, paths124d] = relnet([1 2 1; 2 3 1], 0.9, 1, 3);
[R124e, paths124e, cuts124e] = relnet([2 1], 0.9, 1, 2, ...
    'Directed', true);
""").env
def _cells124(cell):
    return [sorted(row[0].ravel().tolist()) for row in cell.data]
check("relnet series path and singleton cuts",
      abs(_env124["R124"][0, 0] - 0.72) < 1e-12
      and _cells124(_env124["paths124"]) == [[1, 2]]
      and _cells124(_env124["cuts124"]) == [[1], [2]]
      and np.allclose(_env124["info124"].data[0][0]["importance"]
                      .ravel(), [0.8, 0.9]))
check("relnet parallel paths and joint cut",
      abs(_env124["R124b"][0, 0] - 0.98) < 1e-12
      and _cells124(_env124["paths124b"]) == [[1], [2]]
      and _cells124(_env124["cuts124b"]) == [[1, 2]]
      and np.allclose(_env124["info124b"].data[0][0]["importance"]
                      .ravel(), [0.2, 0.1]))
# independent brute force over all 32 bridge states
_edges124 = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)]
def _conn124(work):
    seen, stack = {0}, [0]
    while stack:
        u = stack.pop()
        for i, (a, b) in enumerate(_edges124):
            if i in work:
                v = b if a == u else a if b == u else None
                if v is not None and v not in seen:
                    seen.add(v)
                    stack.append(v)
    return 3 in seen
_brute124 = sum(
    np.prod([0.9 if mask >> i & 1 else 0.1 for i in range(5)])
    for mask in range(32)
    if _conn124({i for i in range(5) if mask >> i & 1}))
check("relnet bridge network matches state enumeration",
      abs(_env124["R124c"][0, 0] - _brute124) < 1e-12
      and abs(_brute124 - 0.97848) < 1e-12
      and _cells124(_env124["paths124c"]) == [[1, 3], [2, 4],
                                              [1, 4, 5], [2, 3, 5]]
      and _cells124(_env124["cuts124c"]) == [[1, 2], [3, 4],
                                             [1, 4, 5], [2, 3, 5]]
      and np.allclose(_env124["info124c"].data[0][0]["importance"]
                      .ravel(), [0.1062] * 4 + [0.0162])
      and _env124["info124c"].data[0][0]["lower"][0, 0] < _brute124
      < _env124["info124c"].data[0][0]["upper"][0, 0])
check("relnet shared component fails together",
      abs(_env124["R124d"][0, 0] - 0.9) < 1e-12
      and _cells124(_env124["paths124d"]) == [[1]])
check("relnet directed link against the flow disconnects",
      _env124["R124e"][0, 0] == 0
      and _cells124(_env124["paths124e"]) == []
      and _cells124(_env124["cuts124e"]) == [[]])
def _err124(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("relnet misuse is a Persian error",
      "[0,1]" in _err124("[R, p, c] = relnet([1 2], 1.5, 1, 2);")
      and "متفاوت" in _err124(
          "[R, p, c] = relnet([1 2], 0.9, 1, 1);")
      and "rel" in _err124(
          "[R, p, c] = relnet([1 2; 2 3], 0.9, 1, 3);"))



# --- phase 125: FMEA risk priority and fault tree analysis
_env125 = run_source("""
[rpn125, rank125, tbl125, info125] = fmea([9 5 3], [2 4 4], ...
    [3 5 2]);
[rpn125b, rank125b] = fmea([9 2 3; 5 4 5]);
[rpn125c, rank125c, tbl125c, info125c] = fmea([2 2], [5 5], ...
    [4 4], 'Threshold', 50);
[p125, cuts125, info125d] = fta([2 0 0; 0 1 0.1; 0 1 0.2]);
[p125b, cuts125b, info125e] = fta([2 0 0 0 0; 1 1 0 0 0; ...
    1 1 0 0 0; 0 2 0.1 0 1; 0 2 0.2 0 2; 0 3 0.1 0 1; ...
    0 3 0.3 0 3]);
[p125c, cuts125c, info125f] = fta([3 0 0 2; 0 1 0.1 0; ...
    0 1 0.1 0; 0 1 0.1 0]);
[p125d, cuts125d] = fta([1 0 0; 0 1 0.1; 0 1 0.2]);
""").env
def _cells125(cell):
    return [sorted(row[0].ravel().tolist()) for row in cell.data]
check("fmea RPN ranking and severity action rule",
      list(_env125["rpn125"].ravel()) == [54, 100, 24]
      and list(_env125["rank125"].ravel()) == [2, 1, 3]
      and list(_env125["tbl125"][:, 6]) == [1, 1, 0]
      and _env125["info125"].data[0][0]["nAction"][0, 0] == 2
      and list(_env125["info125"].data[0][0]["order"]
               .ravel()) == [2, 1, 3])
check("fmea matrix form matches score vectors",
      list(_env125["rpn125b"].ravel()) == [54, 100]
      and list(_env125["rank125b"].ravel()) == [2, 1])
check("fmea ties share a rank and threshold flags action",
      list(_env125["rank125c"].ravel()) == [1, 1]
      and _env125["info125c"].data[0][0]["nAction"][0, 0] == 0)
check("fta OR gate probability cuts and importance",
      abs(_env125["p125"][0, 0] - 0.28) < 1e-12
      and _cells125(_env125["cuts125"]) == [[2], [3]]
      and np.allclose(_env125["info125d"].data[0][0]["importance"]
                      .ravel(), [0.8, 0.9]))
check("fta repeated basic event is not double-counted",
      abs(_env125["p125b"][0, 0] - 0.044) < 1e-12
      and _cells125(_env125["cuts125b"]) == [[1, 2], [1, 3]]
      and np.allclose(_env125["info125e"].data[0][0]["importance"]
                      .ravel(), [0.44, 0.07, 0.08]))
check("fta vote gate two of three",
      abs(_env125["p125c"][0, 0] - 0.028) < 1e-12
      and _cells125(_env125["cuts125c"]) == [[2, 3], [2, 4], [3, 4]]
      and np.allclose(_env125["info125f"].data[0][0]["importance"]
                      .ravel(), [0.18, 0.18, 0.18]))
check("fta AND gate probability and joint cut",
      abs(_env125["p125d"][0, 0] - 0.02) < 1e-12
      and _cells125(_env125["cuts125d"]) == [[2, 3]])
def _err125(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("fmea and fta misuse is a Persian error",
      "1 و 10" in _err125("[r, k] = fmea([11], [2], [3]);")
      and "ریشه" in _err125(
          "[p, c] = fta([2 0 0; 0 0 0.1]);")
      and "prob یکسان" in _err125(
          "[p, c] = fta([2 0 0 0 0; 0 1 0.1 0 1; "
          "0 1 0.2 0 1]);"))


# --- phase 126: data envelopment analysis (CCR/BCC, slacks)
# 1 input 1 output: best y/x is 1, so CCR eff = (y/x)/1.
_env126 = run_source("""
[eff126, lam126, si126, so126, info126] = dea([1; 2; 2], [1; 2; 1]);
[eff126b, lam126b] = dea([1; 2; 4; 3], [1; 3; 4; 2.5], ...
    'Model', 'bcc');
[eff126c] = dea([1; 2; 4; 3], [1; 3; 4; 2.5]);
[eff126d] = dea([1; 2; 2], [1; 2; 1], 'Orientation', 'output');
[eff126e, lam126e, si126e, so126e, info126e] = ...
    dea([1 1; 1 2], [1; 1]);
""").env
check("dea CCR efficiency peers and targets",
      np.allclose(_env126["eff126"].ravel(), [1, 1, 0.5])
      and np.allclose(_env126["lam126"][2], [1, 0, 0])
      and _env126["info126"].data[0][0]["nEfficient"][0, 0] == 2
      and np.allclose(
          _env126["info126"].data[0][0]["targetIn"].ravel(),
          [1, 2, 1]))
# BCC: (3,2.5) projects onto 0.25*(1,1)+0.75*(2,3) = (1.75,2.5),
# theta = 1.75/3 = 7/12; the extreme units stay efficient where
# CCR penalises scale.
check("dea BCC variable returns differs from CCR",
      np.allclose(_env126["eff126b"].ravel(), [1, 1, 1, 7 / 12])
      and np.allclose(_env126["eff126c"].ravel(),
                      [2 / 3, 1, 2 / 3, 5 / 9]))
check("dea output orientation matches CCR score",
      np.allclose(_env126["eff126d"].ravel(), [1, 1, 0.5]))
# (1,2)->1 cannot contract radially but wastes 1 unit of input 2:
# weakly efficient, flagged, with unit slack.
check("dea slack stage flags weak efficiency",
      np.allclose(_env126["eff126e"].ravel(), [1, 1])
      and np.allclose(_env126["si126e"][1], [0, 1])
      and list(_env126["info126e"].data[0][0]["weak"].ravel())
      == [0, 1]
      and _env126["info126e"].data[0][0]["nEfficient"][0, 0] == 1)
def _err126(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("dea misuse is a Persian error",
      "DMU" in _err126("[e] = dea([1; 2], [1]);")
      and "منفی" in _err126("[e] = dea([-1], [1]);")
      and "ccr" in _err126("[e] = dea([1], [1], 'Model', 'x');"))


# --- phase 127: revenue management (Littlewood/EMSR, overbooking)
# Littlewood: P(D1>y) = 400/1000, y = 50 + 10*z(0.6) = 52.53 -> 53.
_env127 = run_source("""
[prot127, lim127, info127] = revmgmt(100, [1000 400], [50 80], ...
    [10 20]);
[prot127b, lim127b, info127b] = revmgmt(100, [1000 600 300], ...
    [20 30 50], [5 10 15]);
[prot127c, lim127c, info127c] = revmgmt(100, [1000 600 300], ...
    [20 30 50], [5 10 15], 'Method', 'emsra');
[prot127d, lim127d] = revmgmt(10, [1000 400], [50 80], [10 20]);
[lim127e, prof127e, info127e] = overbook(1, 0.5, 100, 10);
[lim127f, prof127f] = overbook(50, 1, 100, 10);
""").env
check("revmgmt Littlewood protection and booking limit",
      list(_env127["prot127"].ravel()) == [53]
      and list(_env127["lim127"].ravel()) == [100, 47]
      and abs(_env127["info127"].data[0][0]["continuous"][0, 0]
              - 52.5335) < 1e-3)
# EMSR-b j=2: mean 50, sd sqrt(125), weighted fare 760,
# y = 50 + 11.18*z(1-300/760) = 52.99 -> 53. EMSR-a sums
# 20+5*z(0.7) and 30+10*z(0.5) = 52.62 -> 53.
check("revmgmt EMSR-b and EMSR-a three classes",
      list(_env127["prot127b"].ravel()) == [19, 53]
      and list(_env127["lim127b"].ravel()) == [100, 81, 47]
      and abs(_env127["info127b"].data[0][0]["continuous"][0, 1]
              - 52.99) < 0.05
      and abs(_env127["info127c"].data[0][0]["continuous"][0, 1]
              - 52.62) < 0.05)
check("revmgmt protection clips at capacity",
      list(_env127["prot127d"].ravel()) == [10]
      and list(_env127["lim127d"].ravel()) == [10, 0])
# C=1, p=0.5, fare 100, denied 10: profits at B=1..5 are
# 50, 72.5, 81.25, 83.125, 81.5625 by hand, so limit 4.
check("overbook optimal limit by marginal profit",
      _env127["lim127e"][0, 0] == 4
      and abs(_env127["prof127e"][0, 0] - 83.125) < 1e-9
      and abs(_env127["info127e"].data[0][0]
              ["expectedSeated"][0, 0] - 0.9375) < 1e-12
      and abs(_env127["info127e"].data[0][0]
              ["expectedDenied"][0, 0] - 1.0625) < 1e-12)
check("overbook with certain show-up books exactly capacity",
      _env127["lim127f"][0, 0] == 50
      and _env127["prof127f"][0, 0] == 5000)
def _err127(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("revmgmt and overbook misuse is a Persian error",
      "نزولی" in _err127("[p] = revmgmt(10, [400 1000], [5 5], [1 1]);")
      and "دو کلاس" in _err127(
          "[p] = revmgmt(10, [900 600 300], [5 5 5], [1 1 1], "
          "'Method', 'littlewood');")
      and "showProb" in _err127("[l] = overbook(10, 0, 100, 10);")
      and "بی‌نهایت" in _err127("[l] = overbook(10, 0.9, 100, 0);"))


# --- phase 128: textual uifigure and controls in the REPL
_r128 = run_source("""
fig128 = uifigure('Name', 'App');
btn128 = uibutton(fig128, 'Text', 'Run', ...
    'ButtonPushedFcn', @(s, e) disp('clicked'));
lbl128 = uilabel(fig128, 'Text', 'Result');
chk128 = uicheckbox(fig128, 'Text', 'On');
sld128 = uislider(fig128, 'Value', 40, ...
    'ValueChangedFcn', @(s, e) disp(e.PreviousValue));
dd128 = uidropdown(fig128, 'Items', {'a', 'b'}, 'Value', 'b');
edt128 = uieditfield(fig128, 'numeric', 'Value', 3, ...
    'Limits', [0 10]);
ta128 = uitextarea(fig128, 'Value', {'one', 'two'});
txt128 = uishow(fig128);
uiclick(btn128);
uiclick(chk128);
uichange(sld128, 55);
alias128 = fig128;
lbl128b = uilabel(alias128, 'Text', 'Via alias');
n128 = length(fig128.Children);
""")
_env128 = _r128.env
check("uifigure renders controls as text",
      "uifigure 'App' (640x480)" in _env128["txt128"]
      and "[ Run ]" in _env128["txt128"]
      and "[ ] On" in _env128["txt128"]
      and "40 [0..100]" in _env128["txt128"]
      and "[ b v ]" in _env128["txt128"]
      and "| one" in _env128["txt128"])
check("uiclick fires callback and toggles checkbox",
      "clicked" in _r128.output
      and bool(_env128["chk128"].props["Value"]) is True)
check("uichange sets value and reports previous in event",
      _env128["sld128"].props["Value"] == 55
      and "40" in _r128.output)
check("ui objects are handles shared through aliases",
      _env128["n128"][0, 0] == 8
      and _env128["alias128"] is _env128["fig128"])
_r128b = run_source("""
fig = uifigure();
btn = uibutton(fig, 'state', 'Text', 'Mode');
uiclick(btn);
v1 = btn.Value;
dd = uidropdown(fig, 'Items', {'x', 'y'});
dd.Items = {'p', 'q'};
v2 = dd.Value;
delete(fig);
ok1 = isvalid(fig);
ok2 = isvalid(btn);
""")
check("state button toggles and Items reset keeps Value valid",
      bool(_r128b.env["v1"].ravel()[0]) is True
      and _r128b.env["v2"] == "p"
      and not bool(_r128b.env["ok1"].ravel()[0])
      and not bool(_r128b.env["ok2"].ravel()[0]))
def _err128(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("ui misuse is a Persian error",
      "Limits" in _err128(
          "fig = uifigure(); s = uislider(fig, 'Value', 200);")
      and "Items" in _err128(
          "fig = uifigure(); d = uidropdown(fig, 'Value', 'z');")
      and "خاموش" in _err128(
          "fig = uifigure(); b = uibutton(fig, 'Enable', 'off'); "
          "uiclick(b);")
      and "حذف‌شده" in _err128(
          "fig = uifigure(); b = uibutton(fig); delete(fig); "
          "x = b.Text;")
      and "فقط‌خواندنی" in _err128(
          "fig = uifigure(); fig.Children = {};"))


# --- phase 129: publish a script as an HTML report
_dir129 = tempfile.mkdtemp()
_src129 = os.path.join(_dir129, "rep129.m")
with open(_src129, "w", encoding="utf-8") as _f129:
    _f129.write("%% First\n% prose <b>here</b>\nx = 2 + 3;\n"
                "disp(x)\n%% Plot\nplot([1 2], [3 5])\n"
                "title('line')\n%% Boom\ny = nosuchvar129 + 1;\n"
                "disp('after')\n")
_r129 = run_source(f"p = publish('{_src129}');")
_html129 = open(_r129.env["p"], encoding="utf-8").read()
check("publish writes html beside script with sections and output",
      _r129.env["p"] == os.path.join(_dir129, "html", "rep129.html")
      and "<h1>First</h1>" in _html129
      and "prose &lt;b&gt;here&lt;/b&gt;" in _html129
      and "x = 2 + 3;" in _html129
      and '<pre class="output">5</pre>' in _html129)
check("publish embeds figure as inline SVG with its title",
      "<svg" in _html129 and ">line</text>" in _html129
      and "<polyline" in _html129)
check("publish embeds run error in its section and stops there",
      '<pre class="error">' in _html129
      and "nosuchvar129" in _html129 and "after" not in _html129
      .split('class="error"')[1])
_r129b = run_source(
    f"p = publish('{_src129}', 'showCode', false, "
    f"'evalCode', false, 'outputDir', '{_dir129}/out', "
    "'title', 'My Report');")
_html129b = open(_r129b.env["p"], encoding="utf-8").read()
check("publish options hide code, skip eval, move output, retitle",
      _r129b.env["p"] == os.path.join(_dir129, "out", "rep129.html")
      and "<h1>My Report</h1>" in _html129b
      and "x = 2 + 3;" not in _html129b
      and 'class="output"' not in _html129b
      and "<svg" not in _html129b)
_r129c = run_source(
    f"opts = struct('outputDir', '{_dir129}/o2', "
    "'codeToEvaluate', 'seedv = 41;');"
    f"p = publish('{_src129}', opts);")
check("publish accepts an options struct",
      os.path.isfile(_r129c.env["p"]))
def _err129(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("publish misuse is a Persian error",
      "پیدا نشد" in _err129("p = publish('nosuch129.m');")
      and "pdf" in _err129(
          f"p = publish('{_src129}', 'format', 'docx');")
      and "ناشناخته" in _err129(
          f"p = publish('{_src129}', 'bogus', 1);"))


# --- phase 130: graphical profiler SVG flame graph
_dir130 = tempfile.mkdtemp()
_svg130 = os.path.join(_dir130, "flame.svg")
_r130 = run_source(f"""
function y = inner130(x)
  y = sqrt(x) + sqrt(x + 1);
end
function y = outer130(x)
  y = inner130(x) + inner130(x + 2);
end
function y = rec130(n)
  if n <= 0
    y = 0;
  else
    y = rec130(n - 1) + 1;
  end
end
profile on
a130 = outer130(4);
b130 = rec130(3);
profile off
[p130, info130] = profileflame('{_svg130}');
q130 = profile('info');
""")
_svg130t = open(_svg130, encoding="utf-8").read()
check("profileflame writes an SVG flame graph of the call tree",
      _r130.env["p130"] == _svg130
      and _svg130t.startswith("<svg")
      and "flame graph" in _svg130t
      and ">all</text>" in _svg130t
      and "outer130: 1 calls" in _svg130t
      and "inner130: 2 calls" in _svg130t
      and "sqrt: 4 calls" in _svg130t)
check("flame graph marks recursion instead of unfolding it",
      "rec130 (recursive): 3 calls" in _svg130t
      and _svg130t.count("rec130") == 4)
check("profileflame info and profile CallTree edges are exact",
      _r130.env["info130"].data[0][0]["functionCount"][0, 0] == 4
      and _r130.env["info130"].data[0][0]["maxDepth"][0, 0] == 3
      and _r130.env["info130"].data[0][0]["totalTime"][0, 0] > 0
      and {(d["Parent"], d["FunctionName"],
            d["NumCalls"][0, 0])
           for d in _r130.env["q130"].data[0][0]["CallTree"].data[0]}
      == {("", "outer130", 1), ("outer130", "inner130", 2),
          ("inner130", "sqrt", 4), ("", "rec130", 1),
          ("rec130", "rec130", 3)})
_r130b = run_source(f"""
profile on
x130 = sqrt(9);
profile off
p130b = profile('flame', '{_dir130}/f2.svg');
profile clear
q130b = profile('info');
""")
check("profile flame action works and clear drops the call tree",
      os.path.isfile(_r130b.env["p130b"])
      and len(_r130b.env["q130b"].data[0][0]["CallTree"].data[0])
      == 0)
def _err130(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("profileflame misuse is a Persian error",
      "دادهٔ پروفایل نیست" in _err130(
          "p = profileflame('x130.svg');")
      and ".svg" in _err130(
          "profile on; x = sqrt(4); p = profileflame('x.png');"))


# --- phase 131: parfor with serial semantics and classification
_env131 = run_source("""
A131 = zeros(1, 4);
parfor i = 1:4
  A131(i) = i * i;
end
s131 = 0; p131 = 1; m131 = -inf;
parfor (i = 1:5, 4)
  s131 = s131 + i;
  p131 = p131 * i;
  m131 = max(m131, i);
end
x131 = [10 20 30];
B131 = zeros(1, 3);
parfor i = 1:3
  t131 = x131(i) * 2;
  B131(i) = t131 + 1;
end
i = 99;
C131 = cell(1, 3);
parfor i = 1:3
  C131{i} = i * 10;
end
D131 = zeros(2, 3);
parfor i = 1:3
  D131(:, i) = [i; -i];
end
""").env
check("parfor sliced writes, cell and column slices",
      list(_env131["A131"].ravel()) == [1, 4, 9, 16]
      and [c[0, 0] for c in _env131["C131"].data[0]] == [10, 20, 30]
      and np.allclose(_env131["D131"], [[1, 2, 3], [-1, -2, -3]]))
check("parfor reduction variables sum product and max",
      _env131["s131"][0, 0] == 15 and _env131["p131"][0, 0] == 120
      and _env131["m131"][0, 0] == 5)
check("parfor broadcast read and temporary, loop var restored",
      list(_env131["B131"].ravel()) == [21, 41, 61]
      and _env131["i"][0, 0] == 99
      and repl_incomplete("parfor i = 1:3"))
_env131b = run_source("""
function y = f131(n)
  y = zeros(1, n);
  parfor i = 1:n
    y(i) = i + 100;
  end
end
z131 = f131(3);
""").env
check("parfor inside a function", list(_env131b["z131"].ravel())
      == [101, 102, 103])
check("min and max two-input element-wise form",
      list(val("y = max([1 5 2], 3);", "y").ravel()) == [3, 5, 3]
      and list(val("y = min([1 5 2], [2 4 2]);", "y").ravel())
      == [1, 4, 2])
def _err131(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("parfor dependence between iterations is an error",
      "اندیس خود i" in _err131(
          "A = zeros(1,4); parfor i = 2:4\n A(i) = A(i-1) + 1;\nend")
      and "اندیس ثابت" in _err131(
          "A = zeros(1,4); parfor i = 1:4\n A(1) = i;\nend")
      and "پیش از مقداردهی" in _err131(
          "A = zeros(1,4); parfor i = 1:4\n"
          " if i > 2\n  t = i;\n end\n A(i) = t;\nend"))
check("parfor range, nesting and loop-variable rules",
      "پیاپی صعودی" in _err131(
          "A = zeros(1,7); parfor i = 1:2:7\n A(i) = i;\nend")
      and "تو‌در‌تو" in _err131(
          "parfor i = 1:3\n parfor j = 1:3\n end\nend")
      and "متغیر حلقه" in _err131(
          "parfor i = 1:3\n i = i + 1;\nend")
      and "return" in _err131(
          "function y = g131()\n parfor i = 1:3\n  return\n"
          " end\n y = 1;\nend\nz = g131();"))


# --- phase 132: gpuArray with CPU fallback
_env132 = run_source("""
G = gpuArray([1 2; 3 4]);
s132 = gather(sum(G, 'all'));
e132 = existsOnGPU(G + 10) && existsOnGPU(G .* G) && existsOnGPU(-G);
c132 = class(G); u132 = classUnderlying(G);
x132 = gather(G(2, 1)); xe132 = existsOnGPU(G(2, 1));
G(1, 1) = 9;
g132 = gather(G); ge132 = existsOnGPU(G);
t132 = gather(G');
m132 = existsOnGPU([G G]);
r132 = gather(sqrt(gpuArray([4 9])));
z132 = existsOnGPU(zeros(2, 3, 'gpuArray'));
n132 = gpuDeviceCount;
d132 = gpuDevice;
wait(gpuDevice);
i132 = isa(G, 'gpuArray') && isa(G, 'double') && isa(G, 'numeric');
B132 = G; B132(1, 1) = 99; o132 = gather(G);
L132 = gpuArray([true false]); lu132 = classUnderlying(L132);
""").env
check("gpuArray arithmetic and reductions keep the type, gather returns CPU",
      _env132["s132"][0, 0] == 10 and _env132["e132"][0, 0]
      and _env132["r132"].tolist() == [[2.0, 3.0]]
      and type(_env132["s132"]) is np.ndarray)
check("gpuArray class, underlying class, isa and device honesty",
      _env132["c132"] == "gpuArray" and _env132["u132"] == "double"
      and _env132["lu132"] == "logical" and _env132["i132"][0, 0]
      and _env132["n132"][0, 0] == 0
      and "CPU fallback" in _env132["d132"].data[0][0]["Name"])
check("gpuArray indexing, assignment, concat, transpose, value semantics",
      _env132["x132"][0, 0] == 3 and _env132["xe132"][0, 0]
      and _env132["g132"].tolist() == [[9.0, 2.0], [3.0, 4.0]]
      and _env132["ge132"][0, 0] and _env132["m132"][0, 0]
      and _env132["t132"].tolist() == [[9.0, 3.0], [2.0, 4.0]]
      and _env132["o132"][0, 0] == 9 and _env132["z132"][0, 0])
_env132b = run_source(
    "G = gpuArray([5 6]); save('tmp_gpu132.mat', 'G'); G = 0;"
    " load('tmp_gpu132.mat'); e = existsOnGPU(G); g = gather(G);"
    " disp(gpuArray([1 2]));").env
check("gpuArray survives save/load as gpuArray",
      _env132b["e"][0, 0] and _env132b["g"].tolist() == [[5.0, 6.0]])


# --- phases 133-134: migration guide and OR examples, blocks executed
for _doc133, _min133 in (("MIGRATION-fa.md", 6),
                         ("OR-EXAMPLES-fa.md", 14)):
    _text133 = open(os.path.join(_here49, _doc133),
                    encoding="utf-8").read()
    _blocks133 = _re50.findall(r"```taraz\n(.*?)```", _text133,
                               _re50.S)
    check(f"{_doc133}: every taraz example block runs with asserts",
          len(_blocks133) >= _min133
          and _text133.count("assert") >= len(_blocks133)
          and all(run_source(_b133) is not None
                  for _b133 in _blocks133)
          and _doc133 in open(os.path.join(_here49, "README.md"),
                              encoding="utf-8").read())


# --- phase 135: seeded parser fuzz, language errors only
import fuzz_parser as _fz135
_rep135 = _fz135.run_fuzz(3000, 135)
check("parser fuzz 3000 seeded cases, no unexpected exception",
      _rep135["unexpected"] == []
      and sum(_rep135["counts"].values()) == 3000
      and _rep135["counts"]["ok"] > 0
      and _rep135["counts"]["ParseError"] > 0)
check("parser fuzz is reproducible from its seed",
      list(_fz135.generate_cases(20, 42))
      == list(_fz135.generate_cases(20, 42))
      and list(_fz135.generate_cases(20, 42))
      != list(_fz135.generate_cases(20, 43)))
def _err135(src):
    try:
        run_source(src)
    except (EvalError, ParseError) as e:
        return str(e)
    return ""
check("fuzz-found parser holes are clean Persian errors",
      "پس از @" in _err135("@")
      and "انتظار '='" in _err135("parfor")
      and "پارامتر تابع بی‌نام" in _err135("@(1) 2")
      and "تو‌در‌تو" in _err135("x=" + "(" * 200 + "1" + ")" * 200)
      # Step 26: a 2000-term chain now evaluates (it only ever
      # failed on Python's frame limit, not a language limit);
      # a chain past the raised headroom still errors cleanly.
      and run_source("x=1" + "+1" * 2000).env["x"].ravel()[0] == 2001
      and "ژرفای بازگشت" in _err135("x=1" + "+1" * 50000)
      and "تو‌در‌تو" in _err135("if 1\n" * 200 + "x=1;\n"
                                 + "end\n" * 200))


# --- phase 136: differential tests vs recorded reference values
import differential as _df136
_pass136, _fail136 = _df136.run_differential()
check("differential: all recorded reference cases match",
      _fail136 == [] and len(_pass136) >= 60)
_tamper136 = [dict(c) for c in _df136.load_cases()[:3]]
_tamper136[0]["expected"] = [[999]]
_tp136, _tf136 = _df136.run_differential(cases=_tamper136)
check("differential: a tampered reference value is caught by id",
      len(_tp136) == 2 and len(_tf136) == 1
      and _tf136[0]["id"] == _tamper136[0]["id"]
      and _tf136[0]["max_diff"] > 900)
check("differential cases carry hand-computed notes, unique ids",
      all(c.get("note") for c in _df136.load_cases()))
check("power binds tighter than unary minus, exponent may be signed",
      val("y=-2^2;", "y")[0, 0] == -4
      and val("y=2^-2;", "y")[0, 0] == 0.25
      and val("y=2^2^3;", "y")[0, 0] == 64
      and val("x=3; y=-x^2;", "y")[0, 0] == -9)
check("a variable shadows a same-named builtin when indexed",
      val("sum=[10 20]; y=sum(2);", "y")[0, 0] == 20
      and list(val("path=[1 2 3]; y=path(:)';", "y").ravel())
      == [1, 2, 3]
      and val("y=sum([1 2 3]);", "y")[0, 0] == 6)


# --- phase 137: AST cache and fresh loop/call benchmark
from mr import parse_source as _parse137, ast_cache_info as _aci137, \
    ast_cache_clear as _acc137
_acc137()
_src137 = "function y=f137(x)\n y=x*x+1;\nend\ns=f137(3)+f137(4);"
check("AST cache: repeated run_source reuses the parsed program",
      run_source(_src137).env["s"][0, 0] == 27
      and run_source(_src137).env["s"][0, 0] == 27
      and _aci137()["misses"] == 1 and _aci137()["hits"] >= 1
      and _parse137(_src137) is _parse137(_src137))
_env137 = run_source(
    "info=astcache(); h=info.hits; c=info.capacity;"
    " astcache('clear'); z=astcache().size;").env
check("astcache builtin reports and clears the cache",
      _env137["h"][0, 0] >= 1 and _env137["c"][0, 0] == 256
      and _env137["z"][0, 0] == 0 and _aci137()["size"] == 0)
_acc137()
for _i137 in range(300):
    _parse137(f"x137_{_i137} = {_i137};")
check("AST cache is bounded LRU with evictions counted",
      _aci137()["size"] == 256 and _aci137()["evictions"] == 44)
_acc137()
for _ in range(2):
    try:
        run_source("x137 = ;")
    except ParseError:
        pass
check("parse errors are never cached",
      _aci137()["size"] == 0 and _aci137()["misses"] == 2)
import bench as _bench137
_names137 = [c[0] for c in _bench137.benchmark_cases(0.01)]
_rows137 = _bench137.run_benchmarks(repeats=1, scale=0.01)
check("bench covers builtin-call loop and AST-cache repeat",
      "builtin call in loop" in _names137
      and "repeated small program (AST cache)" in _names137
      and len(_rows137) == len(_names137)
      and all(r["median_ms"] >= 0 for r in _rows137))
_acc137()



# --- phase 138: .mlx Live Script and .fig figure files
import zipfile as _zf138
_dir138 = tempfile.mkdtemp()
_doc138 = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/'
    'wordprocessingml/2006/main"><w:body>'
    '<w:p><w:pPr><w:pStyle w:val="heading"/></w:pPr>'
    '<w:r><w:t>عنوان</w:t></w:r></w:p>'
    '<w:p><w:pPr><w:pStyle w:val="text"/></w:pPr>'
    '<w:r><w:t>x = 999; متن روایی اجرا نمی‌شود</w:t></w:r></w:p>'
    '<w:p><w:pPr><w:pStyle w:val="code"/></w:pPr>'
    '<w:r><w:t>x = 6;</w:t></w:r></w:p>'
    '<w:p><w:pPr><w:pStyle w:val="code"/></w:pPr>'
    '<w:r><w:t>y = x * 7;</w:t></w:r></w:p>'
    '</w:body></w:document>')
_mlx138 = os.path.join(_dir138, "s138.mlx")
with _zf138.ZipFile(_mlx138, "w") as _z138:
    _z138.writestr("matlab/document.xml", _doc138)
    _z138.writestr("[Content_Types].xml", "<Types/>")
_env138 = run_source(
    f"run('{_mlx138}'); code = mlxcode('{_mlx138}');").env
check("mlx: run executes code paragraphs, prose dropped",
      _env138["y"][0, 0] == 42
      and _env138["code"] == "x = 6;\ny = x * 7;\n")
_bad138 = os.path.join(_dir138, "bad.mlx")
with open(_bad138, "w", encoding="utf-8") as _f138:
    _f138.write("not a zip")
_nocode138 = os.path.join(_dir138, "nocode.mlx")
with _zf138.ZipFile(_nocode138, "w") as _z138:
    _z138.writestr("matlab/document.xml", _doc138.replace(
        'w:val="code"', 'w:val="text"'))
_errs138 = 0
for _src138 in (f"run('{_bad138}')", f"code = mlxcode('{_nocode138}')",
                f"run('{_dir138}/nope.mlx')"):
    try:
        run_source(_src138)
    except EvalError:
        _errs138 += 1
check("mlx: non-zip, code-less and missing files are errors",
      _errs138 == 3)
_fig138 = os.path.join(_dir138, "f138.fig")
_out138 = run_source(
    "subplot(1, 2, 1); plot([1 2 3], [4 5 6]); title('Left138');"
    " legend('L138'); subplot(1, 2, 2); plot([1 2], [7 8]);"
    f" title('Right138'); savefig('{_fig138}'); close('all');"
    f" h = openfig('{_fig138}'); drawnow;")
check("savefig/openfig round-trip keeps panels, titles, legend",
      _out138.env["h"][0, 0] >= 1
      and any("Left138" in _l138 and "Right138" in _l138
              for _l138 in _out138.output)
      and any("L138" in _l138 for _l138 in _out138.output))
from scipy.io import savemat as _savemat138
_line138 = {"type": "line", "handle": 1.0,
            "properties": {"XData": np.array([1., 2., 3.]),
                           "YData": np.array([9., 8., 7.])},
            "children": np.array([])}
_axes138 = {"type": "axes", "handle": 2.0,
            "properties": {
                "Title": {"type": "text",
                          "properties": {"String": "MatTitle138"},
                          "children": np.array([])},
                "XLabel": {"type": "text",
                           "properties": {"String": "mx138"},
                           "children": np.array([])}},
            "children": np.array([_line138], dtype=object)}
_root138 = {"type": "figure", "handle": 3.0, "properties": {},
            "children": np.array([_axes138], dtype=object)}
_mfig138 = os.path.join(_dir138, "m138.fig")
_savemat138(_mfig138, {"hgS_070000": _root138})
_out138b = run_source(f"h = openfig('{_mfig138}'); drawnow;")
check("openfig reads MATLAB .fig axes/line/title/label",
      any("MatTitle138" in _l138 for _l138 in _out138b.output)
      and any("mx138" in _l138 for _l138 in _out138b.output))
_hdf138 = os.path.join(_dir138, "h138.fig")
with open(_hdf138, "wb") as _f138:
    _f138.write(b"\x89HDF\r\n\x1a\n" + b"\x00" * 64)
_errs138 = 0
for _src138 in (f"h = openfig('{_hdf138}')",
                f"h = openfig('{_dir138}/nope.fig')",
                "savefig('x.fig')"):
    try:
        run_source(_src138)
    except EvalError:
        _errs138 += 1
check("openfig: HDF5 v7.3 and missing file reported, savefig "
      "without figure errors", _errs138 == 3)



# --- phase 139: bitwise operators and base conversion
# 12 = 1100, 10 = 1010 -> and 1000=8, or 1110=14, xor 0110=6
check("bitand/bitor/bitxor scalar and broadcast",
      val("c = bitand(12, 10);", "c")[0, 0] == 8
      and val("c = bitor(12, 10);", "c")[0, 0] == 14
      and val("c = bitxor(12, 10);", "c")[0, 0] == 6
      and np.allclose(val("C = bitand([12 10; 7 5], 10);", "C"),
                      [[8, 10], [2, 0]]))
check("bit ops assumedtype width and sign",
      val("c = bitcmp(5, 'uint8');", "c")[0, 0] == 250
      and val("c = bitcmp(5, 4);", "c")[0, 0] == 10
      and val("c = bitand(-1, 1, 'int8');", "c")[0, 0] == 1
      and val("c = bitshift(200, 1, 'uint8');", "c")[0, 0] == 144
      and val("c = bitshift(-8, -2, 'int8');", "c")[0, 0] == -2)
check("bitshift/bitget/bitset with broadcast counts",
      val("c = bitshift(3, 2);", "c")[0, 0] == 12
      and val("c = bitshift(13, -2);", "c")[0, 0] == 3
      and np.allclose(val("C = bitshift(8, [1 -1]);", "C"),
                      [[16, 4]])
      and np.allclose(val("b = bitget(13, [1 2 3 4]);", "b"),
                      [[1, 0, 1, 1]])
      and val("c = bitset(8, 2);", "c")[0, 0] == 10
      and val("c = bitset(13, 3, 0);", "c")[0, 0] == 9)
_env139 = run_source(
    "s = dec2bin(13, 6); d = bin2dec('1101'); h = dec2hex(255);"
    " e = hex2dec('ff'); z = dec2base(35, 36);"
    " w = base2dec('Z', 36);").env
check("dec2bin/bin2dec/dec2hex/hex2dec/dec2base/base2dec",
      _env139["s"] == "001101" and _env139["d"][0, 0] == 13
      and _env139["h"] == "FF" and _env139["e"][0, 0] == 255
      and _env139["z"] == "Z" and _env139["w"][0, 0] == 35)
_env139b = run_source(
    "s = dec2bin([5; 6]); d = bin2dec({'101'; '110'});"
    " e = hex2dec([\"FF\" \"10\"]);").env
check("base conversion of several values: cellstr / column / "
      "string shape",
      _env139b["s"].data == [["101"], ["110"]]
      and np.allclose(_env139b["d"], [[5], [6]])
      and np.allclose(_env139b["e"], [[255, 16]]))
_errs139 = 0
for _src139 in ("c = bitand(-1, 1)", "c = bitand(1.5, 1)",
                "c = bitand(256, 1, 'uint8')",
                "c = bitand(1, 1, 'uint7')", "d = bin2dec('102')",
                "s = dec2bin(-3)", "b = bitget(5, 65)",
                "c = bitset(5, 2, 2)", "d = base2dec('8', 8)"):
    try:
        run_source(_src139)
    except EvalError:
        _errs139 += 1
check("bit/base invalid input is an error, never a guess",
      _errs139 == 9)



# --- phase 140: regexp / regexpi / regexprep / regexptranslate
check("regexp default starts, start/end pair, no match",
      np.allclose(val(r"idx = regexp('a1 b22', '\d+');", "idx"),
                  [[2, 5]])
      and np.allclose(val(
          r"[s, e] = regexp('a1 b22', '\d+', 'start', 'end'); e = e;",
          "e"), [[2, 6]])
      and val(r"idx = regexp('abc', 'z');", "idx").size == 0
      and np.allclose(val(r"idx = regexpi('Ab aB', 'ab');", "idx"),
                      [[1, 4]]))
_env140 = run_source(
    r"m = regexp('a1 b22', '\d+', 'match');"
    r" o = regexp('a1 b22', '\d+', 'match', 'once');"
    r" t = regexp('2026-12-22', '(\d+)-(\d+)-(\d+)', 'tokens');"
    r" p = regexp('a,bb;ccc', '[,;]', 'split');").env
check("regexp match/once/tokens/split shapes",
      _env140["m"].data == [["1", "22"]] and _env140["o"] == "1"
      and _env140["t"].data[0][0].data == [["2026", "12", "22"]]
      and _env140["p"].data == [["a", "bb", "ccc"]])
_env140b = run_source(
    r"n = regexp('x=42', '(?<k>\w+)=(?<v>\d+)', 'names');"
    r" te = regexp('a42', '([a-z])(\d+)', 'tokenExtents');"
    r" i1 = regexp('a1', '[[:alpha:]][[:digit:]]');").env
check("regexp named groups, tokenExtents, POSIX classes",
      _env140b["n"].data[0][0]["k"] == "x"
      and _env140b["n"].data[0][0]["v"] == "42"
      and np.allclose(_env140b["te"].data[0][0], [[1, 1], [2, 3]])
      and _env140b["i1"][0, 0] == 1)
_env140c = run_source(
    'm = regexp(["a1" "b22"], \'\\d+\', \'match\');'
    ' t = regexprep(["a1" "b2"], \'\\d\', \'#\');').env
check("regexp/regexprep on string arrays keep per-element shape",
      _env140c["m"].data[0][0].data == [["1"]]
      and _env140c["m"].data[0][1].data == [["22"]]
      and _env140c["t"].data == [["a#", "b#"]])
check("regexprep groups, once, preservecase",
      val(r"t = regexprep('2026-12-22', '(\d+)-(\d+)-(\d+)',"
          r" '$3/$2/$1');", "t") == "22/12/2026"
      and val(r"t = regexprep('a1 b2', '\d', '#', 'once');", "t")
      == "a# b2"
      and val("t = regexprep('HELLO hello Hello', 'hello', 'bye',"
              " 'ignorecase', 'preservecase');", "t")
      == "BYE bye Bye"
      and val(r"t = regexprep('x=42', '(?<k>\w+)=(?<v>\d+)',"
              r" '${v}:${k}');", "t") == "42:x")
check("regexptranslate escape/wildcard and regexp errors",
      val("e = regexptranslate('escape', 'a+b.c');", "e")
      == r"a\+b\.c"
      and val("e = regexptranslate('wildcard', '*.m');", "e")
      == r".*\.m")
_errs140 = 0
for _src140 in (r"x = regexp('a', '(')", "x = regexp('a', 'b', 'bogus')",
                r"t = regexprep('a1', '(\d)', '$2')",
                "x = regexp(3, 'a')",
                "e = regexptranslate('bogus', 'a')"):
    try:
        run_source(_src140)
    except EvalError:
        _errs140 += 1
check("regexp invalid pattern/option/group is an error",
      _errs140 == 5)



# --- phase 141: struct2cell / cell2struct, dynamic fields everywhere
_env141 = run_source(
    "S = struct('a', 1, 'b', 'x'); C = struct2cell(S);"
    " T = cell2struct(C, {'a', 'b'}, 1);"
    " A = struct('a', {1, 2}, 'b', {3, 4}); CA = struct2cell(A);"
    " B = cell2struct(CA, fieldnames(A), 1);"
    " D = cell2struct({1 2; 3 4}, {'a', 'b'}, 2);").env
check("struct2cell scalar Fx1 and cell2struct round trip",
      _env141["C"].shape == (2, 1)
      and _env141["C"].data[0][0][0, 0] == 1
      and _env141["C"].data[1][0] == "x"
      and _env141["T"].fields == ["a", "b"]
      and _env141["T"].data[0][0]["b"] == "x")
check("struct2cell 1xN struct array is FxN, round trip keeps shape",
      _env141["CA"].shape == (2, 2)
      and _env141["CA"].data[0][1][0, 0] == 2
      and _env141["CA"].data[1][0][0, 0] == 3
      and _env141["B"].shape == (1, 2)
      and _env141["B"].data[0][1]["b"][0, 0] == 4)
check("cell2struct dim=2 makes an Nx1 struct array",
      _env141["D"].shape == (2, 1)
      and _env141["D"].data[1][0]["a"][0, 0] == 3
      and _env141["D"].data[0][0]["b"][0, 0] == 2)
_env141b = run_source(
    "S = struct('a', {1, 2}); f = 'a'; [x, y] = S.(f);"
    " v = [S.(f)]; w = {S.(f)}; S(1).(f) = 9; g = 'b';"
    " S(2).(g).c = 7; u = S(2).b.c;").env
check("dynamic field: comma list, [..], {..}, indexed and nested write",
      _env141b["x"][0, 0] == 1 and _env141b["y"][0, 0] == 2
      and np.allclose(_env141b["v"], [[1, 2]])
      and _env141b["w"].shape == (1, 2)
      and _env141b["S"].data[0][0]["a"][0, 0] == 9
      and _env141b["u"][0, 0] == 7)
_env141c = run_source(
    "classdef P141\n properties\n  x = 1\n end\n methods\n"
    "  function y = twice(o)\n   y = o.x * 2;\n  end\n end\nend\n"
    "p = P141(); f = 'x'; p.(f) = 9; m = 'twice'; y = p.(m)();"
    " z = p.(f);").env
check("dynamic field on objects: property write/read, method call",
      _env141c["y"][0, 0] == 18 and _env141c["z"][0, 0] == 9)
_errs141 = 0
for _src141 in ("C = struct2cell(3)",
                "S = cell2struct({1; 2}, {'a'}, 1)",
                "S = cell2struct({1; 2}, {'a', 'a'}, 1)",
                "S = cell2struct({1; 2}, {'a', 'b'}, 3)",
                "S = cell2struct([1; 2], {'a', 'b'}, 1)",
                "A = struct('a', {1, 2; 3, 4}); C = struct2cell(A)",
                "s = struct('a', 1); f = '1x'; y = s.(f)"):
    try:
        run_source(_src141)
    except EvalError:
        _errs141 += 1
check("struct2cell/cell2struct/dynamic-field misuse is an error",
      _errs141 == 7)



# --- phase 142: onCleanup and handle delete / destruction
_r142 = run_source(
    "function work()\n c = onCleanup(@() disp('clean'));\n"
    " disp('body');\nend\nwork(); disp('after');")
check("onCleanup runs at function exit, after the body",
      _r142.output == ["body", "clean", "after"])
_r142b = run_source(
    "function boom()\n c = onCleanup(@() disp('clean'));\n"
    " error('bad');\nend\n"
    "try\n boom();\ncatch\n disp('caught');\nend")
check("onCleanup runs when the function errors out",
      _r142b.output == ["clean", "caught"])
_r142c = run_source(
    "c = onCleanup(@() disp('clean')); q = c; clear c;"
    " disp('mid'); clear q; disp('end');")
check("alias keeps onCleanup alive; last clear runs it once",
      _r142c.output == ["mid", "clean", "end"])
_r142d = run_source(
    "c = onCleanup(@() disp('clean')); delete(c); delete(c);"
    " v = isvalid(c); k = class(c);")
check("delete(c) runs the task once; isvalid false; class onCleanup",
      _r142d.output == ["clean"]
      and not _r142d.env["v"][0, 0] and _r142d.env["k"] == "onCleanup")
_r142e = run_source(
    "classdef R142 < handle\n properties\n  x = 1\n end\n"
    " methods\n  function delete(o)\n   disp('bye');\n  end\n"
    " end\nend\n"
    "r = R142(); q = r; delete(r); delete(q); v = isvalid(q);")
check("handle delete method fires once, alias sees invalid",
      _r142e.output == ["bye"] and not _r142e.env["v"][0, 0])
_errs142 = 0
for _src142 in (
        "classdef R142b < handle\n properties\n  x = 1\n end\n"
        "end\nr = R142b(); delete(r); y = r.x;",
        "classdef V142\nend\nv = V142(); delete(v);",
        "c = onCleanup(3);",
        "c = onCleanup();"):
    try:
        run_source(_src142)
    except EvalError:
        _errs142 += 1
check("deleted-handle access, value delete, bad onCleanup error",
      _errs142 == 4)
_r142f = run_source(
    "classdef R142c < handle\n methods\n"
    "  function delete(o)\n   disp('bye');\n  end\n end\nend\n"
    "function make()\n r = R142c();\n disp('in');\nend\n"
    "function keep(r)\n r = [];\nend\n"
    "make(); disp('out'); r = R142c(); keep(r); v = isvalid(r);")
check("local handle destroyed at exit; passed-in handle survives",
      _r142f.output == ["in", "bye", "out"]
      and _r142f.env["v"][0, 0])
_r142g = run_source(
    "c = onCleanup(@() disp('clean')); c = 3; disp('after');"
    " a = 1; b = 2; clearvars -except b;")
check("reassignment destroys; clearvars -except keeps named var",
      _r142g.output == ["clean", "after"]
      and "a" not in _r142g.env and _r142g.env["b"][0, 0] == 2)
_r142h = run_source(
    "function c = give()\n c = onCleanup(@() disp('clean'));\n"
    "end\nc = give(); disp('held'); clear c;")
check("returned onCleanup survives the call until cleared",
      _r142h.output == ["held", "clean"])



# --- phase 143: custom subsref / subsasgn
_W143 = (
    "classdef W143\n properties\n  data = [10 20 30]\n end\n"
    " methods\n"
    "  function y = subsref(o, s)\n"
    "   if strcmp(s(1).type, '()')\n"
    "    y = o.data(s(1).subs{1}) * 2;\n"
    "    if length(s) > 1\n"
    "     y = builtin('subsref', y, s(2:end));\n    end\n"
    "   else\n    y = builtin('subsref', o, s);\n   end\n  end\n"
    "  function o = subsasgn(o, s, v)\n"
    "   if strcmp(s(1).type, '()')\n"
    "    o.data(s(1).subs{1}) = v / 2;\n"
    "   else\n    o = builtin('subsasgn', o, s, v);\n   end\n"
    "  end\n end\nend\n")
_r143 = run_source(_W143 +
                   "w = W143(); a = w(2); b = w.data(3);"
                   " w(1) = 100; c = w.data(1); w.data = [1 2];"
                   " d = w(2);")
check("subsref/subsasgn () overload, builtin fallback for .",
      _r143.env["a"][0, 0] == 40 and _r143.env["b"][0, 0] == 30
      and _r143.env["c"][0, 0] == 50 and _r143.env["d"][0, 0] == 4)
_C143 = (
    "classdef C143\n properties\n  x = 5\n end\n methods\n"
    "  function y = subsref(o, s)\n"
    "   y = length(s);\n  end\n"
    "  function y = inside(o)\n   y = o.x;\n  end\n"
    " end\nend\n")
_r143b = run_source(_C143 +
                    "c = C143(); a = c.x; b = c.x.y; d = c.m(1, 2);"
                    " e = inside(c); f = c{1}; g = c.inside();")
check("whole chain in one subsref call; inside method bypasses",
      _r143b.env["a"][0, 0] == 1 and _r143b.env["b"][0, 0] == 2
      and _r143b.env["d"][0, 0] == 2 and _r143b.env["e"][0, 0] == 5
      and _r143b.env["f"][0, 0] == 1
      and _r143b.env["g"][0, 0] == 2)
_r143c = run_source(
    "classdef D143\n properties\n  x = 1\n end\n methods\n"
    "  function o = subsasgn(o, s, v)\n"
    "   o.x = v + length(s);\n  end\n end\nend\n"
    "d = D143(); d.x = 10; a = d.x; d.y.z = 20; b = d.x;")
check("subsasgn receives the whole assignment chain",
      _r143c.env["a"][0, 0] == 11 and _r143c.env["b"][0, 0] == 22)
_r143d = run_source(_W143 +
                    "w = W143(); s = struct('type', '()',"
                    " 'subs', {{1}}); a = subsref(w, s);"
                    " b = builtin('subsref', w, s);")
check("explicit subsref(obj, s) and builtin default differ",
      _r143d.env["a"][0, 0] == 20
      and isinstance(_r143d.env["b"], type(_r143d.env["w"])))
_errs143 = 0
for _src143 in ("y = builtin('nope', 1);",
                "y = builtin('subsref', 1, struct('a', 1));",
                "classdef E143\n methods\n"
                "  function subsasgn(o, s, v)\n  end\n"
                " end\nend\ne = E143(); e.x = 1;"):
    try:
        run_source(_src143)
    except EvalError:
        _errs143 += 1
check("builtin/subsasgn misuse is an error", _errs143 == 3)



# --- phase 144: property validation {mustBe*} in classdef
_P144 = (
    "classdef P144\n properties\n"
    "  x (1,1) double {mustBePositive, mustBeInteger} = 2\n"
    "  c {mustBeMember(c, [1 2 3])} = 2\n"
    "  s (1,1) string {mustBeTextScalar} = \"hi\"\n"
    "  v {mustBeVector, mustBeNonNan} = [1 2]\n"
    "  r {mustBeInRange(r, 0, 10)} = 5\n"
    " end\nend\n")
_r144 = run_source(_P144 + "p = P144(); p.x = 3; p.s = 'yo';"
                   " a = p.x; b = p.s;")
check("property {mustBe*}: valid assignment, char->string conversion",
      _r144.env["a"][0, 0] == 3
      and _r144.env["b"].data[0][0] == "yo")
_errs144 = 0
for _bad144 in ("p.x = -1;", "p.x = 2.5;", "p.c = 9;",
                "p.v = [1 NaN];", "p.v = [1 2; 3 4];", "p.r = 11;",
                "p.v(2) = NaN;"):
    try:
        run_source(_P144 + "p = P144();" + _bad144)
    except EvalError:
        _errs144 += 1
check("property {mustBe*}: every invalid assignment rejected",
      _errs144 == 7)
_errs144b = 0
for _src144 in (
        # invalid default, typed default violating the validator,
        # invalid Constant, unknown mustBe, undefined custom
        "classdef Q144\n properties\n"
        "  x {mustBePositive} = -1\n end\nend\nq = Q144();",
        "classdef Q144\n properties\n"
        "  x (1,1) double {mustBePositive}\n end\nend\n"
        "q = Q144();",
        "classdef Q144\n properties (Constant)\n"
        "  k {mustBePositive} = -1\n end\nend\nq = Q144();",
        "classdef Q144\n properties\n"
        "  x {mustBeMagic} = 1\n end\nend\nq = Q144();",
        "classdef Q144\n properties\n"
        "  x {nopeCheck} = 1\n end\nend\nq = Q144();"):
    try:
        run_source(_src144)
    except EvalError:
        _errs144b += 1
check("property validation: bad default/Constant/validator errors",
      _errs144b == 5)
_r144c = run_source(
    "function checkEven144(x)\n"
    " if mod(x, 2) ~= 0\n  error('odd');\n end\nend\n"
    "classdef R144\n properties\n"
    "  x {checkEven144} = 4\n end\nend\n"
    "classdef S144 < R144\n properties\n"
    "  x {mustBePositive, checkEven144} = 2\n end\nend\n"
    "s = S144(); s.x = 6; a = s.x;")
check("custom validator function; subclass override tightens",
      _r144c.env["a"][0, 0] == 6)
_errs144c = 0
for _bad144c in ("s.x = 3;", "s.x = -2;", "s.x = 0;"):
    try:
        run_source(
            "function checkEven144(x)\n"
            " if mod(x, 2) ~= 0\n  error('odd');\n end\nend\n"
            "classdef R144\n properties\n"
            "  x {checkEven144} = 4\n end\nend\n"
            "classdef S144 < R144\n properties\n"
            "  x {mustBePositive, checkEven144} = 2\n end\nend\n"
            "s = S144();" + _bad144c)
    except EvalError:
        _errs144c += 1
check("custom validator rejects; override replaces parent rule",
      _errs144c == 3)
_r144d = run_source(
    "function y = f144(x)\n arguments\n"
    "  x {mustBeA(x, {'double', 'char'}), mustBeScalarOrEmpty}\n"
    " end\n y = 1;\nend\na = f144(2); b = f144([]);")
check("arguments block gains mustBeA/mustBeScalarOrEmpty",
      _r144d.env["a"][0, 0] == 1 and _r144d.env["b"][0, 0] == 1)


# --- phase 145: Chebyshev approximation chebfun/chebfit/chebval/chebpol
# exp on [0,1]: integral e-1, value at 1/2 is sqrt(e)
_r145 = run_source(
    "f = chebfun(@(x) exp(x), [0 1]); a = f(0.5); b = sum(f);"
    " g = diff(f); d = g(0.5); h = cumsum(f); e = h(1); e0 = h(0);"
    " n = length(f); dom = f.Domain; deg = f.Degree;")
check("chebfun exp: value/integral/diff/cumsum to rounding level",
      abs(_r145.env["a"][0, 0] - np.sqrt(np.e)) < 1e-13
      and abs(_r145.env["b"][0, 0] - (np.e - 1)) < 1e-13
      and abs(_r145.env["d"][0, 0] - np.sqrt(np.e)) < 1e-12
      and abs(_r145.env["e"][0, 0] - (np.e - 1)) < 1e-13
      and abs(_r145.env["e0"][0, 0]) < 1e-13
      and _r145.env["n"][0, 0] == _r145.env["deg"][0, 0] + 1
      and np.allclose(_r145.env["dom"], [[0, 1]]))
# Runge 1/(1+25x^2) at 0.3 is 1/3.25; adaptive degree resolves it
_r145b = run_source(
    "u = chebfun(@(x) 1./(1 + 25*x.^2)); v = u(0.3);"
    " s = chebfun(@(x) sin(x)); t = sum(s);"
    " w = chebfun([0; 0; 1], [-1 1], 'coeffs'); z = w(0.5);")
check("chebfun Runge/sin/coeffs form",
      abs(_r145b.env["v"][0, 0] - 1 / 3.25) < 1e-12
      and abs(_r145b.env["t"][0, 0]) < 1e-13
      and abs(_r145b.env["z"][0, 0] + 0.5) < 1e-15)
# T_3(x)=4x^3-3x, T_3(1/2)=-1; T_2(1/2)=-1/2
_r145c = run_source(
    "p = chebpol(3, 0.5); q = chebpol([0 1 2 3], 0.5);"
    " [c, dom] = chebfit([0 1 2 3], [1 3 7 13], 2);"
    " r = chebval(c, 1.5, dom);")
check("chebpol values; chebfit/chebval roundtrip on x^2+x+1",
      _r145c.env["p"][0, 0] == -1
      and np.allclose(_r145c.env["q"], [[1, 0.5, -0.5, -1]])
      and abs(_r145c.env["r"][0, 0] - 4.75) < 1e-12
      and np.allclose(_r145c.env["dom"], [[0, 3]]))
_errs145 = 0
for _bad145 in ("f = chebfun(@(x) abs(x));",
                "f = chebfun(@(x) log(x), [0 1]);",
                "f = chebfun(@(x) exp(x), [1 0]);",
                "y = chebpol(-1, 0.5);",
                "f = chebfun(@(x) exp(x)); f.Domain = [0 1];"):
    try:
        run_source(_bad145)
    except EvalError:
        _errs145 += 1
check("chebfun nonsmooth/singular/bad-domain misuse errors",
      _errs145 == 5)
import tempfile as _tf145
with _tf145.TemporaryDirectory() as _td145:
    _fn145 = os.path.join(_td145, "c.mat")
    run_source(f"f = chebfun(@(x) exp(x), [0 1]);"
               f" save('{_fn145}', 'f');")
    _r145d = run_source(f"load('{_fn145}'); a = f(0.5);"
                        " b = sum(f);")
check("chebfun save/load roundtrip keeps value and integral",
      abs(_r145d.env["a"][0, 0] - np.sqrt(np.e)) < 1e-13
      and abs(_r145d.env["b"][0, 0] - (np.e - 1)) < 1e-13)


# --- phase 146: triple integrals integral3 / quad3d
# unit cube: int xyz = (1/2)^3, int exp(x+y+z) = (e-1)^3
_r146 = run_source(
    "a = integral3(@(x, y, z) x.*y.*z, 0, 1, 0, 1, 0, 1);"
    " b = integral3(@(x, y, z) exp(x + y + z), 0, 1, 0, 1, 0, 1);"
    " c = quad3d(@(x, y, z) x + y + z, 0, 1, 0, 1, 0, 1);")
check("integral3/quad3d on the unit cube (tiled)",
      _r146.env["a"][0, 0] == 0.125
      and abs(_r146.env["b"][0, 0] - (np.e - 1) ** 3) < 1e-8
      and _r146.env["c"][0, 0] == 1.5)
# tetrahedron x+y+z<=1 has volume 1/6, both methods
_r146b = run_source(
    "a = integral3(@(x, y, z) 1, 0, 1, 0, @(x) 1 - x, 0,"
    " @(x, y) 1 - x - y);"
    " b = integral3(@(x, y, z) 1, 0, 1, 0, @(x) 1 - x, 0,"
    " @(x, y) 1 - x - y, 'Method', 'tiled');")
check("integral3 tetrahedron via handle limits, iterated+tiled",
      abs(_r146b.env["a"][0, 0] - 1 / 6) < 1e-10
      and abs(_r146b.env["b"][0, 0] - 1 / 6) < 1e-10)
# infinite limits: int exp(-x-y-z) over the octant is 1,
# Gaussian over R^3 is pi^(3/2)
_r146c = run_source(
    "a = integral3(@(x, y, z) exp(-x - y - z), 0, inf, 0, inf,"
    " 0, inf);"
    " b = integral3(@(x, y, z) exp(-z), 0, 1, 0, 1, 0, inf);")
check("integral3 infinite limits (Gauss-Legendre cube)",
      abs(_r146c.env["a"][0, 0] - 1) < 1e-8
      and abs(_r146c.env["b"][0, 0] - 1) < 1e-8)
_r146d = run_source(
    "a = integral3(@(x, y, z) x + 1i*y, 0, 1, 0, 1, 0, 1,"
    " 'Method', 'iterated');")
check("integral3 complex integrand, iterated",
      abs(_r146d.env["a"][0, 0] - (0.5 + 0.5j)) < 1e-10)
_errs146 = 0
for _bad146 in ("a = integral3(@(x, y, z) x, 0, 1, 0, 1);",
                "a = quad3d(@(x, y, z) x, 0, inf, 0, 1, 0, 1);",
                "a = integral3(@(x, y, z) x, 0, 1, 0, 1, 0, 1,"
                " 'Method', 'magic');",
                "a = integral3(@(x, y, z) x, 0, inf, 0, 1, 0, 1,"
                " 'Method', 'tiled');"):
    try:
        run_source(_bad146)
    except EvalError:
        _errs146 += 1
check("integral3/quad3d misuse is an error", _errs146 == 4)


# --- phase 147: elliptic PDE on a grid (ellipticpde)
# manufactured u = sin(pi x) sin(pi y): -laplacian u = 2 pi^2 u,
# five-point scheme is second order (error quarters as h halves)
_err147 = []
for _n147 in (17, 33, 65):
    _r147 = run_source(
        "[u, x, y, info] = ellipticpde("
        "@(x, y) 2*pi^2*sin(pi*x).*sin(pi*y), 0, "
        f"{_n147}, {_n147});")
    _exact147 = np.outer(np.sin(np.pi * _r147.env["y"].ravel()),
                         np.sin(np.pi * _r147.env["x"].ravel()))
    _err147.append(float(np.max(np.abs(_r147.env["u"]
                                       - _exact147))))
check("ellipticpde manufactured solution, 2nd-order convergence",
      _err147[2] < 3e-4
      and 3.5 < _err147[0] / _err147[1] < 4.5
      and 3.5 < _err147[1] / _err147[2] < 4.5
      and _r147.env["info"].data[0][0]["residual"][0, 0] < 1e-9
      and _r147.env["info"].data[0][0]["unknowns"][0, 0] == 63 * 63)
# harmonic linear u = x + 2y is reproduced exactly, also through a
# left/right/bottom/top struct and on a non-unit rectangle
_r147b = run_source(
    "g = struct('left', @(y) 2*y, 'right', @(y) 2 + 2*y, "
    "'bottom', @(x) x, 'top', @(x) x + 2); "
    "[u, x, y] = ellipticpde(0, g, 9, 7, [0 2], [0 1]);")
check("ellipticpde harmonic exact, struct boundary, rectangle",
      _r147b.env["u"].shape == (7, 9)
      and np.max(np.abs(_r147b.env["u"]
                        - (_r147b.env["x"]
                           + 2 * _r147b.env["y"]))) < 1e-12)
# variable coefficient a = exp(x) and reaction c = 1:
# -div(a grad u) + u with u = sin(pi x) sin(pi y) is
# exp(x) (2 pi^2 u - pi cos(pi x) sin(pi y)) + u
_r147c = run_source(
    "[u, x, y] = ellipticpde(@(x, y) exp(x) .* "
    "(2*pi^2*sin(pi*x).*sin(pi*y) "
    "- pi*cos(pi*x).*sin(pi*y)) "
    "+ sin(pi*x).*sin(pi*y), 0, 65, 65, "
    "'Coefficient', @(x, y) exp(x), 'Reaction', 1);")
check("ellipticpde variable coefficient and reaction term",
      np.max(np.abs(_r147c.env["u"] - np.outer(
          np.sin(np.pi * _r147c.env["y"].ravel()),
          np.sin(np.pi * _r147c.env["x"].ravel())))) < 3e-4)
# matrix f/g on the grid: zero source, boundary from the matrix
_r147d = run_source(
    "G = [0 1 2 3 4; 0 0 0 0 4; 0 0 0 0 4; 0 0 0 0 4; "
    "0 1 2 3 8]; [u, x, y] = ellipticpde(zeros(5), G, 5, 5);")
check("ellipticpde matrix source and boundary values",
      _r147d.env["u"][0, 2] == 2 and _r147d.env["u"][4, 4] == 8
      and 0 < _r147d.env["u"][2, 2] < 4)
_errs147 = 0
for _bad147 in ("u = ellipticpde(1, 0, 2, 5);",
                "u = ellipticpde(ones(4), 0, 5, 5);",
                "u = ellipticpde(1, 0, 5, 5, [1 0], [0 1]);",
                "u = ellipticpde(1, 0, 5, 5, 'Coefficient', -1);",
                "u = ellipticpde(1, 0, 5, 5, 'Reaction', -1);",
                "u = ellipticpde(1, struct('middle', 1), 5, 5);"):
    try:
        run_source(_bad147)
    except EvalError:
        _errs147 += 1
check("ellipticpde misuse is an error", _errs147 == 6)



# --- phase 148: multiobjective GA (gamultiobj, NSGA-II)
# Schaffer: min [x^2, (x-2)^2] has Pareto set x in [0, 2]
_src148 = ("rng(42); [x, f, flag, out, pop, scores] = gamultiobj("
           "@(x) [x^2, (x-2)^2], 1, [], [], [], [], -5, 5, [], "
           "gaoptimset('PopulationSize', 40, "
           "'MaxGenerations', 60));")
_r148 = run_source(_src148)
_x148, _f148 = _r148.env["x"].ravel(), _r148.env["f"]
_dom148 = sum(1 for i in range(len(_f148))
              for j in range(len(_f148)) if i != j
              and np.all(_f148[j] <= _f148[i])
              and np.any(_f148[j] < _f148[i]))
check("gamultiobj Schaffer Pareto front on [0, 2]",
      len(_x148) >= 8 and _x148.min() > -0.05
      and _x148.max() < 2.05 and _f148[:, 0].min() < 0.01
      and _f148[:, 0].max() > 3.9 and _dom148 == 0
      and np.allclose(_f148, np.column_stack(
          [_x148 ** 2, (_x148 - 2) ** 2]))
      and _r148.env["pop"].shape == (40, 1)
      and _r148.env["scores"].shape == (40, 2))
check("gamultiobj reproducible under rng seed",
      np.array_equal(run_source(_src148).env["x"],
                     _r148.env["x"]))
_r148b = run_source(
    "rng(7); [x, f, flag] = gamultiobj("
    "@(x) [x(1)^2 + x(2)^2, (x(1)-2)^2 + x(2)^2], 2, "
    "[1 1], 1, [], [], [-2 -2], [2 2], [], "
    "gaoptimset('PopulationSize', 40, 'MaxGenerations', 50));")
check("gamultiobj linear constraint respected on the front",
      len(_r148b.env["x"]) >= 5
      and np.max(np.sum(_r148b.env["x"], axis=1)) <= 1 + 1e-9)
_errs148 = 0
for _bad148 in ("[x, f] = gamultiobj(@(x) x^2, 1, [], [], [], [],"
                " -5, 5);",
                "[x, f] = gamultiobj(@(x) [x^2, x^2], 1, [], [],"
                " [], [], 5, -5);",
                "[x, f] = gamultiobj(@(x) [x^2, x^2], 1, [], [],"
                " [], [], -5, 5, [], "
                "gaoptimset('ParetoFraction', 2));"):
    try:
        run_source(_bad148)
    except EvalError:
        _errs148 += 1
check("gamultiobj misuse is an error", _errs148 == 3)



# --- phase 149: quadratic programming (quadprog)
# MATLAB documentation example: x = [2/3; 4/3], fval = -74/9,
# ineqlin multipliers [28/9; 4/9; 0] by KKT by hand
_r149 = run_source(
    "[x, f, flag, out, lam] = quadprog([1 -1; -1 2], [-2; -6], "
    "[1 1; -1 2; 2 1], [2; 2; 3], [], [], [0; 0], []);")
check("quadprog documentation example with KKT lambda",
      np.allclose(_r149.env["x"].ravel(), [2 / 3, 4 / 3],
                  atol=1e-10)
      and abs(_r149.env["f"][0, 0] + 74 / 9) < 1e-10
      and _r149.env["flag"][0, 0] == 1
      and np.allclose(
          _r149.env["lam"].data[0][0]["ineqlin"].ravel(),
          [28 / 9, 4 / 9, 0], atol=1e-10)
      and _r149.env["out"].data[0][0]["firstorderopt"][0, 0]
      < 1e-10)
_r149b = run_source(
    "[x, f, flag, out, lam] = quadprog(eye(3), [], [], [], "
    "[1 1 1], 1, [0; 0; 0], []);")
check("quadprog equality projection onto the simplex",
      np.allclose(_r149b.env["x"].ravel(), [1 / 3] * 3,
                  atol=1e-10)
      and abs(_r149b.env["f"][0, 0] - 1 / 6) < 1e-10
      and abs(_r149b.env["lam"].data[0][0]["eqlin"][0, 0]
              + 1 / 3) < 1e-10)
_r149c = run_source(
    "[x1, f1, flag1] = quadprog(1, 0, 1, -1, [], [], 0, []);"
    "[x2, f2, flag2] = quadprog(diag([1 0]), [0; -1]);"
    "[x3, f3, flag3] = quadprog(-2, 0, [], [], [], [], -1, 1,"
    " 0.1);")
check("quadprog infeasible -2, unbounded -3, indefinite local",
      _r149c.env["flag1"][0, 0] == -2
      and _r149c.env["x1"].size == 0
      and _r149c.env["flag2"][0, 0] == -3
      and _r149c.env["x2"].size == 0
      and abs(_r149c.env["x3"][0, 0] - 1) < 1e-10
      and abs(_r149c.env["f3"][0, 0] + 1) < 1e-10)
_r149d = run_source(
    "p = struct('H', [2 0; 0 2], 'f', [-4; -2], 'lb', [0; 0], "
    "'solver', 'quadprog'); [x, f, flag] = quadprog(p);")
check("quadprog problem struct form",
      np.allclose(_r149d.env["x"].ravel(), [2, 1], atol=1e-10)
      and abs(_r149d.env["f"][0, 0] + 5) < 1e-10)
_errs149 = 0
for _bad149 in ("[x, f] = quadprog([1 2 3], [1; 1]);",
                "[x, f] = quadprog(eye(2), [1; 1; 1]);",
                "[x, f] = quadprog(eye(2), [], [1 1], [1; 2]);",
                "[x, f] = quadprog(eye(2), [], [], [], [], [],"
                " [2; 0], [1; 1]);"):
    try:
        run_source(_bad149)
    except EvalError:
        _errs149 += 1
check("quadprog misuse is an error", _errs149 == 4)



# --- phase 150: constrained linear least squares (lsqlin/nnls)
# eye(2), d = [1;-2], x >= 0: x = [1;0], residual [0;2],
# resnorm 4, lower multiplier [0;2] by KKT by hand
_r150 = run_source(
    "[x, r, res, flag, out, lam] = lsqlin(eye(2), [1; -2], "
    "[], [], [], [], [0; 0], []);")
check("lsqlin bound projection with resnorm/residual/lambda",
      np.allclose(_r150.env["x"].ravel(), [1, 0], atol=1e-10)
      and abs(_r150.env["r"][0, 0] - 4) < 1e-10
      and np.allclose(_r150.env["res"].ravel(), [0, 2],
                      atol=1e-10)
      and _r150.env["flag"][0, 0] == 1
      and np.allclose(
          _r150.env["lam"].data[0][0]["lower"].ravel(), [0, 2],
          atol=1e-10)
      and _r150.env["out"].data[0][0]["firstorderopt"][0, 0]
      < 1e-10)
_r150b = run_source(
    "[x, r, res, flag] = lsqlin(eye(3), [0; 0; 0], [], [], "
    "[1 1 1], 1, [0; 0; 0], []);"
    "[x2, r2, res2, flag2, out2, lam2] = lsqlin(eye(2), "
    "[2; 2], [1 1], 2);")
check("lsqlin equality simplex and inequality multiplier",
      np.allclose(_r150b.env["x"].ravel(), [1 / 3] * 3,
                  atol=1e-10)
      and abs(_r150b.env["r"][0, 0] - 1 / 3) < 1e-10
      and np.allclose(_r150b.env["x2"].ravel(), [1, 1],
                      atol=1e-10)
      and abs(_r150b.env["r2"][0, 0] - 2) < 1e-10
      and abs(_r150b.env["lam2"].data[0][0]["ineqlin"][0, 0]
              - 1) < 1e-10)
_r150c = run_source(
    "[x1, r1, res1, flag1] = lsqlin(1, 0, 1, -1, [], [], 0, []);"
    "p = struct('C', eye(2), 'd', [1; -2], 'lb', [0; 0], "
    "'solver', 'lsqlin'); [x2, r2, res2, flag2] = lsqlin(p);")
check("lsqlin infeasible -2 with empty outputs, problem struct",
      _r150c.env["flag1"][0, 0] == -2
      and _r150c.env["x1"].size == 0
      and _r150c.env["r1"].size == 0
      and np.allclose(_r150c.env["x2"].ravel(), [1, 0],
                      atol=1e-10)
      and _r150c.env["flag2"][0, 0] == 1)
# C = [1 .5; .5 1], d = [1;0]: unconstrained [4/3;-2/3], so the
# bound bites: x = [0.8;0], residual [-0.2;0.4], resnorm 0.2,
# lambda [0;0.3] by KKT by hand
_r150d = run_source(
    "[x, r, res, flag, out, lam] = lsqnonneg([1 0.5; 0.5 1], "
    "[1; 0]); [x2, r2] = nnls(eye(2), [3; -1]);")
check("lsqnonneg Lawson-Hanson and nnls alias",
      np.allclose(_r150d.env["x"].ravel(), [0.8, 0], atol=1e-10)
      and abs(_r150d.env["r"][0, 0] - 0.2) < 1e-10
      and np.allclose(_r150d.env["res"].ravel(), [-0.2, 0.4],
                      atol=1e-10)
      and np.allclose(_r150d.env["lam"].ravel(), [0, 0.3],
                      atol=1e-10)
      and _r150d.env["flag"][0, 0] == 1
      and np.allclose(_r150d.env["x2"].ravel(), [3, 0],
                      atol=1e-10)
      and abs(_r150d.env["r2"][0, 0] - 1) < 1e-10)
_errs150 = 0
for _bad150 in ("[x, r] = lsqlin(eye(2), [1; 1; 1]);",
                "[x, r] = lsqlin(eye(2), [1; 1], [1 1], [1; 2]);",
                "[x, r] = lsqnonneg(eye(2), [1; 1; 1]);",
                "[x, r] = nnls('a', [1; 1]);"):
    try:
        run_source(_bad150)
    except EvalError:
        _errs150 += 1
check("lsqlin/lsqnonneg misuse is an error", _errs150 == 4)



# --- phase 151: Kalman filter and RTS smoother
# scalar constant state, x0 = 0, P0 = 1, Q = 0, R = 1, y = [2 2]:
# gains 1/2 then 1/3, estimates 1 then 4/3, variances 1/2, 1/3
_r151 = run_source(
    "[x, P, K, inn] = kalman(1, 1, 0, 1, [2 2], 'x0', 0, "
    "'P0', 1); p2 = P(1, 1, 2);")
check("kalman scalar filter gains/innovations/covariance pages",
      np.allclose(_r151.env["x"].ravel(), [1, 4 / 3], atol=1e-12)
      and np.allclose(_r151.env["K"].ravel(), [1 / 2, 1 / 3],
                      atol=1e-12)
      and np.allclose(_r151.env["inn"].ravel(), [2, 1],
                      atol=1e-12)
      and abs(_r151.env["p2"][0, 0] - 1 / 3) < 1e-12)
# steady state A = C = Q = R = 1: Ppred = (1+sqrt(5))/2 and
# K = P = (sqrt(5)-1)/2 by the scalar Riccati equation by hand
_r151b = run_source("[K, P, Pp] = kalman(1, 1, 1, 1);")
check("kalman steady-state gain from the Riccati fixed point",
      abs(_r151b.env["K"][0, 0] - (np.sqrt(5) - 1) / 2) < 1e-10
      and abs(_r151b.env["P"][0, 0] - (np.sqrt(5) - 1) / 2)
      < 1e-10
      and abs(_r151b.env["Pp"][0, 0] - (1 + np.sqrt(5)) / 2)
      < 1e-10)
_r151c = run_source(
    "[x, P] = kalman([1 1; 0 1], [1 0], zeros(2), 1, [1 2 3], "
    "'x0', [0; 1], 'P0', zeros(2));"
    "[x2, P2, K2] = kalman(1, 1, 0, 1, [5], 'B', 1, 'u', [5], "
    "'x0', 0, 'P0', 0);")
check("kalman constant-velocity tracking and control input",
      np.allclose(_r151c.env["x"], [[1, 2, 3], [1, 1, 1]],
                  atol=1e-12)
      and np.max(np.abs(_r151c.env["P"])) == 0
      and abs(_r151c.env["x2"][0, 0] - 5) < 1e-12
      and abs(_r151c.env["K2"].ravel()[0]) < 1e-12)
# same scalar case smoothed: both steps conditioned on both
# measurements give the posterior mean 4/3 and variance 1/3
_r151d = run_source(
    "[xs, Ps, x, P] = kalmansmooth(1, 1, 0, 1, [2 2], 'x0', 0, "
    "'P0', 1);")
check("kalmansmooth RTS posterior at every step",
      np.allclose(_r151d.env["xs"].ravel(), [4 / 3, 4 / 3],
                  atol=1e-12)
      and np.allclose(_r151d.env["Ps"].ravel(), [1 / 3, 1 / 3],
                      atol=1e-12)
      and np.allclose(_r151d.env["x"].ravel(), [1, 4 / 3],
                      atol=1e-12))
_errs151 = 0
for _bad151 in ("[x, P] = kalman(1, 1, 0, 0, [2 2]);",
                "[x, P] = kalman(1, 1, -1, 1, [2 2]);",
                "[x, P] = kalman(eye(2), [1 0 0], eye(2), 1, "
                "[1 2]);",
                "[x, P] = kalman(1, 1, 0, 1, [2 2], 'nope', 1);",
                "[xs, Ps] = kalmansmooth(1, 1, 0, 1);"):
    try:
        run_source(_bad151)
    except EvalError:
        _errs151 += 1
check("kalman/kalmansmooth misuse is an error", _errs151 == 5)



# --- phase 152: discrete wavelet transform dwt/idwt (haar/db2)
# haar on [1 2 3 4]: cA = [3 7]/sqrt(2), cD = [-1 -1]/sqrt(2)
_r152 = run_source(
    "[cA, cD] = dwt([1 2 3 4], 'haar'); x = idwt(cA, cD, "
    "'haar');")
check("dwt haar coefficients and idwt exact inverse",
      np.allclose(_r152.env["cA"].ravel(),
                  np.array([3, 7]) / np.sqrt(2), atol=1e-12)
      and np.allclose(_r152.env["cD"].ravel(),
                      np.array([-1, -1]) / np.sqrt(2), atol=1e-12)
      and np.allclose(_r152.env["x"].ravel(), [1, 2, 3, 4],
                      atol=1e-12))
# db2 on a constant: LoD sums to sqrt(2) and HiD to 0, and the
# symmetric extension keeps the constant, so cA = sqrt(2) and
# cD = 0 everywhere; length floor((8+4-1)/2) = 5
_r152b = run_source("[cA, cD] = dwt(ones(1, 8), 'db2');")
check("dwt db2 constant signal and coefficient length",
      _r152b.env["cA"].shape == (1, 5)
      and np.allclose(_r152b.env["cA"], np.sqrt(2), atol=1e-12)
      and np.max(np.abs(_r152b.env["cD"])) < 1e-12)
_r152c = run_source(
    "x = [3 1 4 1 5 9 2]; [cA, cD] = dwt(x, 'db2'); "
    "xr = idwt(cA, cD, 'db2', 7);"
    "y = [3; 1; 4; 1; 5]; [cA2, cD2] = dwt(y, 'haar'); "
    "yr = idwt(cA2, cD2, 'haar', 5);")
check("dwt/idwt perfect reconstruction, odd lengths with L",
      np.allclose(_r152c.env["xr"].ravel(),
                  [3, 1, 4, 1, 5, 9, 2], atol=1e-12)
      and np.allclose(_r152c.env["yr"].ravel(),
                      [3, 1, 4, 1, 5], atol=1e-12)
      and _r152c.env["cA2"].shape == (3, 1))
_r152d = run_source(
    "[LoD, HiD, LoR, HiR] = wfilters('db2');"
    "[cA, cD] = dwt([1 2 3 4], LoD, HiD);"
    "x = idwt(cA, cD, LoR, HiR);"
    "[cA2, cD2] = dwt([1 10; 2 20; 3 30; 4 40], 'haar');"
    "x2 = idwt(cA2, cD2, 'haar');")
check("wfilters db2 values, custom filters, matrix columns",
      np.allclose(_r152d.env["LoD"].ravel(),
                  [0.4829629131445341, 0.8365163037378077,
                   0.2241438680420134, -0.1294095225512603],
                  atol=1e-12)
      and np.allclose(_r152d.env["LoR"].ravel(),
                      _r152d.env["LoD"].ravel()[::-1],
                      atol=1e-12)
      and np.allclose(_r152d.env["x"].ravel(), [1, 2, 3, 4],
                      atol=1e-12)
      and np.allclose(_r152d.env["x2"],
                      [[1, 10], [2, 20], [3, 30], [4, 40]],
                      atol=1e-12))
_errs152 = 0
for _bad152 in ("[cA, cD] = dwt([1 2 3], 'db9');",
                "x = idwt([1 2], [1], 'haar');",
                "x = idwt([1 2], [0 0], 'haar', 9);",
                "[LoD, HiD] = wfilters('sym4');"):
    try:
        run_source(_bad152)
    except EvalError:
        _errs152 += 1
check("dwt/idwt/wfilters misuse is an error", _errs152 == 4)



# --- phase 153: grayscale image I/O and imfilter
# [0 128; 255 64] round-trips exactly through PGM, PNG and BMP;
# a double image in [0, 1] scales by 255 (0.5 -> 128, 0.25 -> 64)
_img153 = tempfile.mkdtemp()
_r153 = run_source(
    f"imwrite([0 128; 255 64], '{_img153}/a.pgm');"
    f"A = imread('{_img153}/a.pgm');"
    f"imwrite([0 0.5; 1 0.25], '{_img153}/b.png');"
    f"B = imread('{_img153}/b.png');"
    f"imwrite(A, '{_img153}/c.bmp');"
    f"C = imread('{_img153}/c.bmp');"
    f"imwrite(A, '{_img153}/d', 'ppm');"
    f"D = imread('{_img153}/d');")
check("imwrite/imread pgm/png/bmp/ppm round-trip and [0,1] scale",
      np.allclose(_r153.env["A"], [[0, 128], [255, 64]])
      and np.allclose(_r153.env["B"], [[0, 128], [255, 64]])
      and np.allclose(_r153.env["C"], [[0, 128], [255, 64]])
      and np.allclose(_r153.env["D"], [[0, 128], [255, 64]]))
# ASCII P2 with maxval 15 scales by 17; PPM red (255,0,0) has
# BT.601 luma 0.299*255 = 76.245, green 0.587*255 = 149.685
with open(f"{_img153}/e.pgm", "w") as _fh153:
    _fh153.write("P2\n# comment\n2 2\n15\n0 15 7 3\n")
with open(f"{_img153}/f.ppm", "wb") as _fh153:
    _fh153.write(b"P6\n2 1\n255\n" + bytes(
        [255, 0, 0, 0, 255, 0]))
_r153b = run_source(
    f"E = imread('{_img153}/e.pgm');"
    f"F = imread('{_img153}/f.ppm');")
check("imread ASCII P2 maxval scaling and PPM luma",
      np.allclose(_r153b.env["E"], [[0, 255], [119, 51]])
      and np.allclose(_r153b.env["F"],
                      [[0.299 * 255, 0.587 * 255]]))
# 3x3 mean of 1..9 with replicate padding: centre 5, corner
# (1+1+2+1+1+2+4+4+5)/9 = 7/3; zero padding corner 12/9 = 4/3
_r153c = run_source(
    "A = [1 2 3; 4 5 6; 7 8 9];"
    "B = imfilter(A, ones(3)/9, 'replicate');"
    "C = imfilter(A, ones(3)/9);"
    "D = imfilter(A, ones(3)/9, 'circular');")
check("imfilter mean kernel, replicate/zero/circular padding",
      abs(_r153c.env["B"][1, 1] - 5) < 1e-12
      and abs(_r153c.env["B"][0, 0] - 7 / 3) < 1e-12
      and abs(_r153c.env["C"][0, 0] - 4 / 3) < 1e-12
      and abs(_r153c.env["D"][0, 0] - 5) < 1e-12)
# correlation is the default: [1 0 -1] on [1 2 4] gives centre
# 1 - 4 = -3; 'conv' flips the kernel and gives 3. 'full' of
# ones(3) on [1 2;3 4] is 4x4 with centre block 10
_r153d = run_source(
    "E = imfilter([1 2 4], [1 0 -1], 'replicate');"
    "F = imfilter([1 2 4], [1 0 -1], 'replicate', 'conv');"
    "G = imfilter([1 2; 3 4], ones(3), 'full');"
    "H = imfilter([1 2; 3 4], [0 1; 0 0], 9);")
check("imfilter corr default vs conv flip, full size, pad value",
      abs(_r153d.env["E"][0, 1] + 3) < 1e-12
      and abs(_r153d.env["F"][0, 1] - 3) < 1e-12
      and _r153d.env["G"].shape == (4, 4)
      and np.allclose(_r153d.env["G"][1:3, 1:3], 10)
      and _r153d.env["H"][0, 0] == 2
      and _r153d.env["H"][0, 1] == 9)
_errs153 = 0
for _bad153 in (f"A = imread('{_img153}/missing.pgm');",
                f"imwrite([1 2], '{_img153}/x.tiff');",
                "B = imfilter([1 2], ones(2), 'mirror');",
                f"imwrite([1+2i 3], '{_img153}/x.pgm');"):
    try:
        run_source(_bad153)
    except EvalError:
        _errs153 += 1
check("imread/imwrite/imfilter misuse is an error",
      _errs153 == 4)



# --- phase 154: ridge and lasso / elastic net
# y = x on [1;2;3], centred [-1;0;1]: k=0 gives slope 1 and
# intercept 0; k=1 shrinks slope to 2/(2+1) = 2/3 and the
# intercept becomes 2 - 2*(2/3) = 2/3
_r154 = run_source("B = ridge([1; 2; 3], [1; 2; 3], [0 1]);")
check("ridge penalty path, intercept first row",
      np.allclose(_r154.env["B"], [[0, 2 / 3], [1, 2 / 3]],
                  atol=1e-12))
# x scaled by 10: scaled ridge is unchanged in standardised
# units (slope 1/15, intercept 2/3); unscaled slope is
# 20/(200+1) = 20/201 and intercept 2 - 400/201 = 2/201
_r154b = run_source(
    "B = ridge([1; 2; 3], [10; 20; 30], 1);"
    "C = ridge([1; 2; 3], [10; 20; 30], 1, false);")
check("ridge scaled default vs unscaled penalty",
      np.allclose(_r154b.env["B"].ravel(), [2 / 3, 1 / 15],
                  atol=1e-12)
      and np.allclose(_r154b.env["C"].ravel(),
                      [2 / 201, 20 / 201], atol=1e-12))
# orthogonal centred design: (1/n)||x1||^2 = 1/2 and
# (1/n)x1'y = 3/2, (1/n)x2'y = 1/2, so lambda=1/2 soft-
# thresholds to b = [2; 0], residuals +-1, MSE 1, R2 = 4/5
_r154c = run_source(
    "X = [1 0; -1 0; 0 1; 0 -1]; y = [3; -3; 1; -1];"
    "[B, FI] = lasso(X, y, 'Lambda', 0.5, "
    "'Standardize', false);"
    "[B2, FI2] = lasso(X, y, 'Lambda', 10, "
    "'Standardize', false);")
check("lasso soft threshold, FitInfo, large lambda zeroes all",
      np.allclose(_r154c.env["B"].ravel(), [2, 0], atol=1e-12)
      and _r154c.env["FI"].data[0][0]["DF"][0, 0] == 1
      and abs(_r154c.env["FI"].data[0][0]["MSE"][0, 0] - 1)
      < 1e-12
      and abs(_r154c.env["FI"].data[0][0]["RSquared"][0, 0]
              - 0.8) < 1e-12
      and np.allclose(_r154c.env["B2"], 0, atol=1e-12)
      and abs(_r154c.env["FI2"].data[0][0]["Intercept"][0, 0])
      < 1e-12)
# elastic net Alpha=1/2, lambda=1: b1 = (3/2 - 1/2) /
# (1/2 + 1/2) = 1 and b2 stays 0; the default path has 100
# geometric lambdas from the zeroing value, first column zero
_r154d = run_source(
    "X = [1 0; -1 0; 0 1; 0 -1]; y = [3; -3; 1; -1];"
    "[B, FI] = lasso(X, y, 'Lambda', 1, 'Alpha', 0.5, "
    "'Standardize', false);"
    "[Bp, FIp] = lasso(X, y);")
check("lasso elastic net and default lambda path",
      np.allclose(_r154d.env["B"].ravel(), [1, 0], atol=1e-12)
      and _r154d.env["Bp"].shape == (2, 100)
      and np.allclose(_r154d.env["Bp"][:, 0], 0, atol=1e-12)
      and _r154d.env["FIp"].data[0][0]["Lambda"][0, 0] > 0
      and np.all(np.diff(
          _r154d.env["FIp"].data[0][0]["Lambda"].ravel()) < 0))
_errs154 = 0
for _bad154 in ("B = ridge([1; 2], [1; 2], -1);",
                "B = ridge([1; 2; 3], [1; 2], 1);",
                "[B, FI] = lasso([1; 2], [1; 2], 'Lambda', -1);",
                "[B, FI] = lasso([1; 2], [1; 2], 'Alpha', 0);"):
    try:
        run_source(_bad154)
    except EvalError:
        _errs154 += 1
check("ridge/lasso misuse is an error", _errs154 == 4)



# --- phase 155: factor analysis and varimax rotation
# data whose sample covariance is exactly lambda*lambda' +
# diag(psi) for lambda = [.9 .8 .7 .6] and psi = 1 - lambda.^2,
# built from orthogonal Hadamard patterns, so ML must recover
# both and the LR test against the saturated model is zero
_H155 = np.array([[1.0]])
while _H155.shape[0] < 16:
    _H155 = np.block([[_H155, _H155], [_H155, -_H155]])
_lam155 = np.array([0.9, 0.8, 0.7, 0.6])
_X155 = np.column_stack([
    _lam155[i] * _H155[1] + np.sqrt(1 - _lam155[i] ** 2)
    * _H155[i + 2] for i in range(4)])
_src155 = "[" + ";".join(
    " ".join(f"{v:.12g}" for v in row) for row in _X155) + "]"
_r155 = run_source(
    f"[L, psi, T, st, F] = factoran({_src155}, 1);")
check("factoran ML recovers exact one-factor covariance",
      np.allclose(_r155.env["L"].ravel(), _lam155, atol=1e-5)
      and np.allclose(_r155.env["psi"].ravel(),
                      1 - _lam155 ** 2, atol=1e-5)
      and _r155.env["st"].data[0][0]["dfe"][0, 0] == 2
      and _r155.env["st"].data[0][0]["chisq"][0, 0] < 1e-6
      and _r155.env["F"].shape == (16, 1))
# two block factors, noise sd 0.3 (psi near 0.09): varimax
# must find the blocks and scores must track the true factors
_r155b = run_source(
    "rng(1); Ft = randn(200, 2);"
    "X = Ft * [0.9 0.85 0.8 0 0 0; 0 0 0 0.9 0.85 0.8]"
    " + 0.3 * randn(200, 6);"
    "[L, psi, T, st, F] = factoran(X, 2);")
_L155 = np.abs(_r155b.env["L"])
_corr155 = np.corrcoef(np.column_stack(
    [_r155b.env["Ft"], _r155b.env["F"]]).T)[:2, 2:]
check("factoran varimax block structure and factor scores",
      np.all(np.max(_L155, axis=1) > 0.7)
      and np.all(np.min(_L155, axis=1) < 0.15)
      and np.all((_r155b.env["psi"].ravel() > 0.03)
                 & (_r155b.env["psi"].ravel() < 0.2))
      and _r155b.env["st"].data[0][0]["dfe"][0, 0] == 4
      and np.all(np.max(np.abs(_corr155), axis=1) > 0.9))
# simple loadings rotated by 30 degrees: varimax and
# quartimax both turn them back, T orthogonal, B = A*T
_th155 = np.pi / 6
_A155 = np.array([[1, 0], [1, 0], [0, 1], [0, 1]],
                 float) @ np.array(
                     [[np.cos(_th155), -np.sin(_th155)],
                      [np.sin(_th155), np.cos(_th155)]])
_src155b = "[" + ";".join(
    " ".join(f"{v:.12g}" for v in row) for row in _A155) + "]"
_r155c = run_source(
    f"[B, T] = rotatefactors({_src155b});"
    f"[Bq, Tq] = rotatefactors({_src155b}, 'Method', "
    "'quartimax');"
    "[Bn, Tn] = rotatefactors([1 0; 0 1], 'Method', 'none');")
check("rotatefactors varimax/quartimax recover simple structure",
      np.allclose(np.sort(np.abs(_r155c.env["B"]), axis=1),
                  [[0, 1]] * 4, atol=1e-9)
      and np.allclose(np.sort(np.abs(_r155c.env["Bq"]), axis=1),
                      [[0, 1]] * 4, atol=1e-9)
      and np.allclose(_r155c.env["T"].T @ _r155c.env["T"],
                      np.eye(2), atol=1e-12)
      and np.allclose(_r155c.env["B"], _A155 @ _r155c.env["T"],
                      atol=1e-12)
      and np.allclose(_r155c.env["Bn"], np.eye(2)))
_errs155 = 0
for _bad155 in ("[L, psi] = factoran(randn(20, 4), 4);",
                "[L, psi] = factoran(randn(20, 4), 0);",
                "[L, psi] = factoran(randn(20, 6), 2, "
                "'Rotate', 'promax');",
                "[B, T] = rotatefactors([1 0; 0 1], "
                "'Method', 'oblimin');"):
    try:
        run_source(_bad155)
    except EvalError:
        _errs155 += 1
check("factoran/rotatefactors misuse is an error",
      _errs155 == 4)


# --- phase 156: one-way random-intercept mixed model (fitlme)
# balanced 3x3, group means 2/5/8: REML is the ANOVA estimator
# sigma2 = MSW = 1, tau2 = (MSB-MSW)/3 = (27-1)/3 = 26/3, so
# ICC = 26/29 and the BLUP shrink lam/(1+3*lam) = 26/81 times
# the group residual sums (-9, 0, 9) gives (-26/9, 0, 26/9);
# Var(beta) = sigma2 / sum(3/(1+3*lam)) = 3
_r156 = run_source(
    "mdl = fitlme([1;2;3;4;5;6;7;8;9], [1;1;1;2;2;2;3;3;3]);")
_m156 = _r156.env["mdl"].data[0][0]
check("fitlme REML balanced equals ANOVA variance components",
      abs(_m156["Beta"][0, 0] - 5) < 1e-9
      and abs(_m156["Sigma"][0, 0] - 1) < 1e-6
      and abs(_m156["Tau"][0, 0] - np.sqrt(26 / 3)) < 1e-6
      and abs(_m156["ICC"][0, 0] - 26 / 29) < 1e-7
      and np.allclose(_m156["RandomEffects"].ravel(),
                      [-26 / 9, 0, 26 / 9], atol=1e-6)
      and abs(_m156["BetaSE"][0, 0] - np.sqrt(3)) < 1e-6
      and abs(_m156["Fitted"][0, 0] - 19 / 9) < 1e-6
      and abs(_m156["AIC"][0, 0]
              - (-2 * _m156["LogLikelihood"][0, 0] + 6)) < 1e-9
      and _m156["NumGroups"][0, 0] == 3)
# identical groups: MSB = 0, tau hits the 0 boundary exactly;
# REML sigma2 = SST/(N-1) = 6/8, ML sigma2 = SST/N = 6/9;
# cellstr labels keep their levels
_r156b = run_source(
    "y = [1;2;3;1;2;3;1;2;3];"
    "g = {'a';'a';'a';'b';'b';'b';'c';'c';'c'};"
    "mr_ = fitlme(y, g); mm = fitlme(y, g, 'FitMethod', 'ML');")
check("fitlme tau=0 boundary, REML vs ML sigma, cellstr groups",
      _r156b.env["mr_"].data[0][0]["Tau"][0, 0] == 0
      and abs(_r156b.env["mr_"].data[0][0]["Sigma"][0, 0] ** 2
              - 0.75) < 1e-9
      and abs(_r156b.env["mm"].data[0][0]["Sigma"][0, 0] ** 2
              - 2 / 3) < 1e-9
      and np.allclose(
          _r156b.env["mr_"].data[0][0]["RandomEffects"], 0)
      and _r156b.env["mr_"].data[0][0]["GroupLevels"].data
      == [["a"], ["b"], ["c"]])
# fixed slope plus group intercepts: y = 1 + 2x + b_g + e with
# b = (-3, 0, 3) and e = +/-0.1 alternating; beta and tau must
# come back close, fitted + residuals reconstruct y exactly
_r156c = run_source(
    "x = [0:9 0:9 0:9]';"
    "g = [ones(10,1); 2*ones(10,1); 3*ones(10,1)];"
    "b = [-3*ones(10,1); zeros(10,1); 3*ones(10,1)];"
    "e = 0.1 * repmat([1; -1], 15, 1);"
    "y = 1 + 2 * x + b + e;"
    "mdl = fitlme(y, g, [ones(30, 1) x]);")
_m156c = _r156c.env["mdl"].data[0][0]
check("fitlme fixed slope with random intercepts",
      np.allclose(_m156c["Beta"].ravel(), [1, 2], atol=0.05)
      and abs(_m156c["Tau"][0, 0] - 3) < 0.6
      and _m156c["Sigma"][0, 0] < 0.2
      and np.allclose(_m156c["Fitted"] + _m156c["Residuals"],
                      _r156c.env["y"], atol=1e-12))
_errs156 = 0
for _bad156 in ("mdl = fitlme([1;2;3], [1;1;1]);",
                "mdl = fitlme([1;2;3], [1;2]);",
                "mdl = fitlme([1;2;3;4], [1;1;2;2], "
                "'FitMethod', 'REML2');",
                "mdl = fitlme([1;2;3;4], [1;1;2;2], "
                "[ones(4,1) ones(4,1)]);"):
    try:
        run_source(_bad156)
    except EvalError:
        _errs156 += 1
check("fitlme misuse is an error", _errs156 == 4)


# --- phase 157: multiple comparisons (multcompare / Tukey)
# groups [1 2 3],[4 5 6],[7 8 9]: means 2/5/8, s = 1, df = 6,
# SE(diff) = sqrt(2/3); Tukey q(0.95; 3, 6) = 4.3392 from the
# studentized-range table, half width = q/sqrt(2)*sqrt(2/3)
_r157 = run_source(
    "[p, tbl, stats] = anova1([1 4 7; 2 5 8; 3 6 9]);"
    "[c, m, h, g] = multcompare(stats);")
_c157 = _r157.env["c"]
_half157 = 4.3391954765202785 / np.sqrt(2) * np.sqrt(2 / 3)
check("multcompare Tukey-Kramer intervals against q table",
      _c157.shape == (3, 6)
      and np.allclose(_c157[:, :2], [[1, 2], [1, 3], [2, 3]])
      and np.allclose(_c157[:, 3], [-3, -6, -3], atol=1e-12)
      and np.allclose(_c157[:, 4] - _c157[:, 3], _half157,
                      atol=1e-9)
      and np.allclose(_c157[:, 3] - _c157[:, 2], _half157,
                      atol=1e-9)
      and 0.01 < _c157[0, 5] < 0.05 and _c157[1, 5] < 0.01
      and np.allclose(_r157.env["m"],
                      [[2, 1 / np.sqrt(3)], [5, 1 / np.sqrt(3)],
                       [8, 1 / np.sqrt(3)]], atol=1e-12)
      and np.allclose(_r157.env["h"].ravel(), [1, 1, 1]))
# method ordering on the same stats: LSD narrowest, then Tukey,
# then Scheffe sqrt(2*F(0.95;2,6)) = sqrt(2*5.1433); adjusted
# p: lsd < dunn-sidak < bonferroni = 3 * lsd
_r157b = run_source(
    "[p, tbl, stats] = anova1([1 4 7; 2 5 8; 3 6 9]);"
    "cl = multcompare(stats, 'CType', 'lsd');"
    "ct = multcompare(stats);"
    "cs = multcompare(stats, 'CType', 'scheffe');"
    "cb = multcompare(stats, 'CType', 'bonferroni');"
    "cd = multcompare(stats, 'CType', 'dunn-sidak');")
_w157 = {k: _r157b.env[k][0, 4] - _r157b.env[k][0, 3]
         for k in ("cl", "ct", "cs")}
check("multcompare CType ordering and adjusted p-values",
      _w157["cl"] < _w157["ct"] < _w157["cs"]
      and abs(_w157["cs"]
              - np.sqrt(2 * 5.143252849784718) * np.sqrt(2 / 3))
      < 1e-9
      and _r157b.env["cl"][0, 5] < _r157b.env["cd"][0, 5]
      < _r157b.env["cb"][0, 5]
      and abs(_r157b.env["cb"][0, 5]
              - 3 * _r157b.env["cl"][0, 5]) < 1e-12)
# unequal n from a hand-built stats struct: SE ratio between
# pair (1,2) n=(2,4) and pair (1,3) n=(2,8) is sqrt(.75/.625);
# anova2 stats work through Estimate column/row
_r157c = run_source(
    "st = struct('means', [0 1 2], 'n', [2 4 8], 'df', 20, "
    "'s', 2); c = multcompare(st);"
    "[p2, t2, st2] = anova2([1 4; 2 6; 4 5]);"
    "cc = multcompare(st2); cr = multcompare(st2, 'Estimate', "
    "'row');")
check("multcompare unequal n and anova2 Estimate",
      abs((_r157c.env["c"][0, 4] - _r157c.env["c"][0, 3])
          / (_r157c.env["c"][1, 4] - _r157c.env["c"][1, 3])
          - np.sqrt(0.75 / 0.625)) < 1e-12
      and _r157c.env["cc"].shape == (1, 6)
      and abs(_r157c.env["cc"][0, 3] - (7 / 3 - 15 / 3)) < 1e-12
      and _r157c.env["cr"].shape == (3, 6))
_errs157 = 0
for _bad157 in ("[p, t, st] = anova1([1 4; 2 5; 3 6]);"
                "c = multcompare(st, 'CType', 'games-howell');",
                "[p, t, st] = anova1([1 4; 2 5; 3 6]);"
                "c = multcompare(st, 'Alpha', 1.5);",
                "c = multcompare(3);",
                "[p, t, st] = anova1([1 4; 2 5; 3 6]);"
                "c = multcompare(st, 'Estimate', 'row');"):
    try:
        run_source(_bad157)
    except EvalError:
        _errs157 += 1
check("multcompare misuse is an error", _errs157 == 4)


# --- phase 158: survival analysis (kmfit Kaplan-Meier, coxphfit)
# t = 1,2,3(censored),4: risk sets 4,3,1 give S = 3/4, 1/2, 0;
# Greenwood at t=2: 0.5*sqrt(1/(4*3) + 1/(3*2)) = 0.25 exactly
_r158 = run_source(
    "[S, x, se, st] = kmfit([1; 2; 3; 4], [0; 0; 1; 0]);"
    "[S2, x2] = kmfit([2; 1; 3]);"
    "[S3, x3, se3, st3] = kmfit([5; 6], [1; 1]);")
check("kmfit Kaplan-Meier steps, Greenwood se, median",
      np.allclose(_r158.env["x"].ravel(), [0, 1, 2, 4])
      and np.allclose(_r158.env["S"].ravel(), [1, 0.75, 0.5, 0])
      and abs(_r158.env["se"][2, 0] - 0.25) < 1e-12
      and _r158.env["st"].data[0][0]["Median"][0, 0] == 2
      and _r158.env["st"].data[0][0]["NumCensored"][0, 0] == 1
      and np.allclose(_r158.env["S2"].ravel(), [1, 2 / 3, 1 / 3, 0])
      and np.allclose(_r158.env["S3"].ravel(), [1])
      and np.isnan(_r158.env["st3"].data[0][0]["Median"][0, 0]))
# Cox hand case x = [0;1;0;1], t = 1..4, all events: partial
# logl(b) = -log(2+2e^b) + b - log(1+2e^b) - log(1+e^b), whose
# score root (solved independently) is b = -0.94061364... with
# logl = -2.86997626...; Breslow increments are 1/S0 per event
_r158b = run_source(
    "[b, logl, H, st] = coxphfit([0; 1; 0; 1], [1; 2; 3; 4]);")
_b158 = -0.9406136421071393
_e158 = np.exp(_b158)
check("coxphfit partial likelihood root and Breslow hazard",
      abs(_r158b.env["b"][0, 0] - _b158) < 1e-8
      and abs(_r158b.env["logl"][0, 0] - (-2.869976257303466))
      < 1e-8
      and abs(_r158b.env["st"].data[0][0]["HR"][0, 0] - _e158)
      < 1e-8
      and np.allclose(_r158b.env["H"][:, 0], [1, 2, 3, 4])
      and np.allclose(np.diff(np.concatenate(
          [[0], _r158b.env["H"][:, 1]])),
          [1 / (2 + 2 * _e158), 1 / (1 + 2 * _e158),
           1 / (1 + _e158), 1 / _e158], atol=1e-8))
# simulated proportional hazards, true HR = 2, censoring at 2:
# estimate within 3 standard errors and the HR interval covers 2
_r158c = run_source(
    "rng(3); x = [zeros(150, 1); ones(150, 1)];"
    "u = rand(300, 1); t = -log(u) ./ exp(x * log(2));"
    "c = double(t > 2); t = min(t, 2);"
    "[b, logl, H, st] = coxphfit(x, t, 'Censoring', c);")
_st158 = _r158c.env["st"].data[0][0]
check("coxphfit recovers simulated hazard ratio 2",
      abs(_r158c.env["b"][0, 0] - np.log(2))
      < 3 * _st158["se"][0, 0]
      and _st158["HRLower"][0, 0] < 2 < _st158["HRUpper"][0, 0]
      and _st158["p"][0, 0] < 0.05)
_errs158 = 0
for _bad158 in ("[S, x] = kmfit([1; -2]);",
                "[S, x] = kmfit([1; 2], [0; 2]);",
                "[S, x] = kmfit([1; 2], [0; 1], 'Censoring', "
                "[0; 0]);",
                "[b] = coxphfit(ones(4, 1), [1; 2; 3; 4]);",
                "[b] = coxphfit([0; 1], [1; 2], 'Censoring', "
                "[1; 1]);"):
    try:
        run_source(_bad158)
    except EvalError:
        _errs158 += 1
check("kmfit/coxphfit misuse is an error", _errs158 == 5)


# --- phase 159: discrete-time Markov chain (dtmc)
# P = [0.9 0.1; 0.5 0.5]: pi solves pi1*0.1 = pi2*0.5, so
# pi = [5/6, 1/6]; mfpt off-diagonal is geometric: 1/0.1 = 10
# and 1/0.5 = 2, diagonal recurrence 1/pi = [1.2, 6]
_r159 = run_source(
    "mc = dtmc([0.9 0.1; 0.5 0.5], 'StateNames', {'a', 'b'});"
    "pi = asymptotics(mc); M = mfpt(mc); e = isergodic(mc);"
    "info = classify(mc); pi2 = asymptotics([0.9 0.1; 0.5 0.5]);")
check("dtmc stationary distribution and mfpt hand values",
      np.allclose(_r159.env["pi"], [[5 / 6, 1 / 6]], atol=1e-12)
      and np.allclose(_r159.env["pi2"], _r159.env["pi"])
      and np.allclose(_r159.env["M"], [[1.2, 10], [2, 6]],
                      atol=1e-10)
      and bool(_r159.env["e"][0, 0])
      and _r159.env["mc"].data[0][0]["NumStates"][0, 0] == 2
      and _r159.env["info"].data[0][0]["NumClasses"][0, 0] == 1)
# absorbing chain: state 1 recurrent/absorbing, state 2
# transient, pi = [1 0]; periodic swap chain: pi = [0.5 0.5]
# but not ergodic, and its path from state 1 alternates exactly
_r159b = run_source(
    "mc = dtmc([1 0; 0.5 0.5]); info = classify(mc);"
    "pi = asymptotics(mc); e = isergodic(mc);"
    "sw = dtmc([0 1; 1 0]); pis = asymptotics(sw);"
    "es = isergodic(sw); X = simulate(sw, 4, 'X0', 1);")
_i159 = _r159b.env["info"].data[0][0]
check("dtmc absorbing/periodic classification and exact path",
      np.allclose(_r159b.env["pi"], [[1, 0]])
      and list(_i159["IsRecurrent"].ravel()) == [True, False]
      and list(_i159["IsAbsorbing"].ravel()) == [True, False]
      and not bool(_r159b.env["e"][0, 0])
      and np.allclose(_r159b.env["pis"], [[0.5, 0.5]])
      and not bool(_r159b.env["es"][0, 0])
      and np.allclose(_r159b.env["X"].ravel(), [1, 2, 1, 2, 1]))
# simulate reproducibility under rng and empirical frequency
# near pi1 = 5/6 over a long seeded run (fixed seed, loose band)
_r159c = run_source(
    "mc = dtmc([0.9 0.1; 0.5 0.5]);"
    "rng(7); X1 = simulate(mc, 20000, 'X0', 1);"
    "rng(7); X2 = simulate(mc, 20000, 'X0', 1);")
check("dtmc simulate reproducible and frequency near pi",
      np.array_equal(_r159c.env["X1"], _r159c.env["X2"])
      and _r159c.env["X1"].shape == (20001, 1)
      and abs(np.mean(_r159c.env["X1"] == 1) - 5 / 6) < 0.02)
_errs159 = 0
for _bad159 in ("mc = dtmc([0.9 0.2; 0.5 0.5]);",
                "mc = dtmc([1.1 -0.1; 0.5 0.5]);",
                "mc = dtmc([0.5 0.5]);",
                "pi = asymptotics(dtmc([1 0; 0 1]));",
                "M = mfpt(dtmc([0 1; 1 0]));",
                "X = simulate(dtmc([0.5 0.5; 0.5 0.5]), 3, "
                "'X0', 3);"):
    try:
        run_source(_bad159)
    except EvalError:
        _errs159 += 1
check("dtmc misuse is an error", _errs159 == 6)

# --- phase 160: rough-cut and detailed capacity (rccp/crp)
# bill' * mps: center loads [2*10+5, 2*20+5; 10+3*5, 20+3*5]
# = [25 45; 25 35] against capacity [30 40; 20 40]
_r160 = run_source(
    "[load, util, over, info] = rccp([10 20; 5 5], [2 1; 1 3],"
    " [30 40; 20 40]);"
    "[l2, u2, o2, i2] = rccp([10 20; 5 5], [2 1; 1 3], [50; 50],"
    " 'Efficiency', 0.5);")
check("rccp load/util/overload hand values and efficiency",
      np.allclose(_r160.env["load"], [[25, 45], [25, 35]])
      and np.allclose(_r160.env["util"],
                      [[25 / 30, 45 / 40], [25 / 20, 35 / 40]])
      and np.allclose(_r160.env["over"], [[0, 5], [5, 0]])
      and _r160.env["info"].data[0][0]["OverloadedCells"][0, 0]
      == 2
      and not bool(_r160.env["info"].data[0][0]["Feasible"][0, 0])
      and np.allclose(_r160.env["u2"],
                      [[1, 45 / 25], [1, 35 / 25]]))
# crp: due period 1 with offset 1 falls pre-horizon into
# period 1 (10*2+5 setup = 25), due period 3 lands period 2
# (20*2+5 = 45); two-center routing spreads the same order
_r160b = run_source(
    "[load, util, over, info] = crp([10 0 20], 2, 1,"
    " [100 100 100], 'Setup', 5);"
    "[l2, u2, o2, i2] = crp([10 10], [1 3], [0 1], 40);")
check("crp offset/setup/pre-horizon hand values",
      np.allclose(_r160b.env["load"], [[25, 45, 0]])
      and np.allclose(
          _r160b.env["info"].data[0][0]["PreHorizonLoad"],
          [[25]])
      and bool(_r160b.env["info"].data[0][0]["Feasible"][0, 0])
      and np.allclose(_r160b.env["l2"], [[10, 10], [60, 0]])
      and np.allclose(_r160b.env["o2"], [[0, 0], [20, 0]]))
_errs160 = 0
for _bad160 in ("[l, u] = rccp([10 20], [2 1; 1 3], 40);",
                "[l, u] = rccp([10; -5], [2; 1], 40);",
                "[l, u] = rccp([10], 2, 40, 'Efficiency', 1.5);",
                "[l, u] = crp([10 10], [1 3], [0 0.5], 40);",
                "[l, u] = crp([10 10], [1 3], [0 1], [40 40 40]);"):
    try:
        run_source(_bad160)
    except EvalError:
        _errs160 += 1
check("rccp/crp misuse is an error", _errs160 == 5)

# --- phase 161: economic lot scheduling (elsp)
# one item is EPQ: T = sqrt(2*50/(2*100*0.5)) = 1, Q = 100,
# cost 50 setup + 50 holding. Two items d=[100;50],
# S=[50;200], h=[2;4], p=[400;200]: rho = [0.25;0.25],
# h*d*(1-rho) = [150;150], common T = sqrt(500/300),
# cost = 250/T + 150*T; independent cost is the lower bound
# sqrt(2*50*150) + sqrt(2*200*150); rotation with setup
# times 0.4+0.4 needs T >= 0.8/0.5 = 1.6
_r161 = run_source(
    "[T, Q, c, info] = elsp(100, 50, 2, 200);"
    "[T2, Q2, c2, i2] = elsp([100; 50], [50; 200], [2; 4],"
    " [400; 200]);"
    "[T3, Q3, c3, i3] = elsp([100; 50], [50; 200], [2; 4],"
    " [400; 200], 'Policy', 'independent');"
    "[T4, Q4, c4, i4] = elsp([100; 50], [50; 200], [2; 4],"
    " [400; 200], 'Policy', 'rotation', 'SetupTime',"
    " [0.4; 0.4]);")
_T161 = np.sqrt(500 / 300)
check("elsp common/independent/rotation hand values",
      abs(_r161.env["T"][0, 0] - 1) < 1e-12
      and abs(_r161.env["Q"][0, 0] - 100) < 1e-12
      and abs(_r161.env["c"][0, 0] - 100) < 1e-12
      and abs(_r161.env["T2"][0, 0] - _T161) < 1e-12
      and np.allclose(_r161.env["Q2"].ravel(),
                      [100 * _T161, 50 * _T161])
      and abs(_r161.env["c2"][0, 0]
              - (250 / _T161 + 150 * _T161)) < 1e-9
      and abs(_r161.env["c3"][0, 0]
              - (np.sqrt(15000) + np.sqrt(60000))) < 1e-9
      and _r161.env["c3"][0, 0] < _r161.env["c2"][0, 0]
      and abs(_r161.env["T4"][0, 0] - 1.6) < 1e-12
      and abs(_r161.env["c4"][0, 0] - 396.25) < 1e-9
      and abs(_r161.env["i2"].data[0][0]["Utilization"][0, 0]
              - 0.5) < 1e-12
      and bool(_r161.env["i4"].data[0][0]["Feasible"][0, 0]))
_errs161 = 0
for _bad161 in ("[T, Q] = elsp([100; 50], [50; 200], [2; 4],"
                " [90; 200]);",
                "[T, Q] = elsp([100; 50], [50], [2; 4],"
                " [400; 200]);",
                "[T, Q] = elsp([100; 50], [50; 200], [2; 4],"
                " [200; 100]);",
                "[T, Q] = elsp(100, 50, 2, 200, 'Policy',"
                " 'basic');"):
    try:
        run_source(_bad161)
    except EvalError:
        _errs161 += 1
check("elsp misuse is an error", _errs161 == 4)

# --- phase 162: job shop dispatch scheduling (jobshop)
# J1: M1(3)->M2(2), J2: M2(2)->M1(4), spt: J2/M2 0-2 and
# J1/M1 0-3 first, then J1/M2 3-5, J2/M1 3-7, makespan 7,
# M1 busy 7/7, M2 busy 4/7. One machine p=[3;1;2]: spt order
# 2,3,1; lpt order 1,3,2 with due 4: tardiness [0;2;1].
_r162 = run_source(
    "[s, ms, g, i] = jobshop([1 2; 2 1], [3 2; 2 4]);"
    "[s2, ms2] = jobshop([1; 1; 1], [3; 1; 2]);"
    "[s3, ms3, g3, i3] = jobshop([1; 1; 1], [3; 1; 2],"
    " 'Rule', 'lpt', 'Due', [4; 4; 4]);")
check("jobshop dispatch/gantt hand values",
      _r162.env["ms"][0, 0] == 7
      and np.allclose(_r162.env["i"].data[0][0]["Completion"],
                      [[5], [7]])
      and np.allclose(
          _r162.env["i"].data[0][0]["MachineUtil"],
          [[1, 4 / 7]])
      and "M1: J1[0-3] J2[3-7]" in _r162.env["g"]
      and np.allclose(_r162.env["s2"][:, 0], [2, 3, 1])
      and np.allclose(_r162.env["s3"][:, 0], [1, 3, 2])
      and np.allclose(
          _r162.env["i3"].data[0][0]["Tardiness"],
          [[0], [2], [1]])
      and _r162.env["i3"].data[0][0]["NTardy"][0, 0] == 2)
_errs162 = 0
for _bad162 in ("[s, ms] = jobshop([1 2], [3]);",
                "[s, ms] = jobshop([0 2], [3 2]);",
                "[s, ms] = jobshop([1; 1], [3; 1], 'Rule',"
                " 'edd');",
                "[s, ms] = jobshop([1; 1], [3; 1], 'Rule',"
                " 'atc');"):
    try:
        run_source(_bad162)
    except EvalError:
        _errs162 += 1
check("jobshop misuse is an error", _errs162 == 4)

# --- phase 163: stochastic line balancing (slinebal)
# mu=[6 5 4 3 2], cycle 10 balances to loads [10 10] in two
# stations; sigma=0 must reproduce that exactly. With
# sigma=1 each station load is ~N(10, sqrt(2)) / N(10,
# sqrt(3)), so overload ~0.5 each, service ~0.25 and the
# mean synchronous cycle exceeds 10 (E[max] > max of means).
_r163 = run_source(
    "rng(7); [a, el, ov, i] = slinebal([6 5 4 3 2],"
    " [0 0 0 0 0], [0; 0; 0; 0; 0], 10);"
    "rng(7); [a2, el2, ov2, i2] = slinebal([6 5 4 3 2],"
    " [1 1 1 1 1], [0; 0; 0; 0; 0], 10, 'Reps', 20000);")
_i163 = _r163.env["i"].data[0][0]
_i163b = _r163.env["i2"].data[0][0]
check("slinebal deterministic exact + stochastic theory",
      np.allclose(_r163.env["el"], [[10, 10]])
      and np.allclose(_r163.env["ov"], [[0, 0]])
      and _i163["MeanCycle"][0, 0] == 10
      and _i163["ServiceLevel"][0, 0] == 1
      and _i163["Efficiency"][0, 0] == 1
      and np.all(np.abs(_r163.env["ov2"] - 0.5) < 0.03)
      and abs(_i163b["ServiceLevel"][0, 0] - 0.25) < 0.03
      and 10.5 < _i163b["MeanCycle"][0, 0] < 11.3
      and abs(_i163b["StationSd"][0, 0] - np.sqrt(2)) < 0.05
      and abs(_i163b["StationSd"][0, 1] - np.sqrt(3)) < 0.05)
_errs163 = 0
for _bad163 in ("[a, el] = slinebal([6 5], [1], [0; 0], 10,"
                " 'Distribution', 'gamma');",
                "[a, el] = slinebal([6 5], [1 -1], [0; 0], 10);",
                "[a, el] = slinebal([6 5], [1 1], [2; 0], 10,"
                " 'Assign', [1 2]);",
                "[a, el] = slinebal([6 5], [1 1], [0; 0], 10,"
                " 'Reps', 0);"):
    try:
        run_source(_bad163)
    except EvalError:
        _errs163 += 1
check("slinebal misuse is an error", _errs163 == 4)

# --- phase 164: serial multi-echelon base stock
# mu=10, sigma=3, lead=[1;2], h=[5;2], service 0.95
# (z=1.644854): Lambda=[1;3], safety=z*3*[1;sqrt(3)],
# Se=10*Lambda+safety, S=diff([0;Se]), h_e=[3;2],
# holding cost 3*safety(1)+2*safety(2). One stage, Z=0
# collapses to mu*lead.
_r164 = run_source(
    "[Se, S, ss, i] = multiechelon(10, 3, [1; 2], [5; 2]);"
    "[Se1, S1] = multiechelon(10, 3, 1, 5, 'Z', 0);")
_z164 = 1.6448536269514722
_ss164 = _z164 * 3 * np.array([1.0, np.sqrt(3)])
check("multiechelon echelon base stock hand values",
      np.allclose(_r164.env["ss"].ravel(), _ss164)
      and np.allclose(_r164.env["Se"].ravel(),
                      [10, 30] + _ss164)
      and np.allclose(_r164.env["S"].ravel(),
                      [10 + _ss164[0],
                       20 + _ss164[1] - _ss164[0]])
      and np.allclose(
          _r164.env["i"].data[0][0]["EchelonHolding"],
          [[3], [2]])
      and abs(_r164.env["i"].data[0][0]["HoldingCost"][0, 0]
              - (3 * _ss164[0] + 2 * _ss164[1])) < 1e-9
      and _r164.env["Se1"][0, 0] == 10
      and _r164.env["S1"][0, 0] == 10)
_errs164 = 0
for _bad164 in ("[Se, S] = multiechelon(10, 3, [1; 2],"
                " [2; 5]);",
                "[Se, S] = multiechelon(10, 3, [1; 2], [5]);",
                "[Se, S] = multiechelon(10, 3, 1, 5,"
                " 'Service', 1);",
                "[Se, S] = multiechelon(10, 3, 1, 5,"
                " 'Service', 0.9, 'Z', 1);"):
    try:
        run_source(_bad164)
    except EvalError:
        _errs164 += 1
check("multiechelon misuse is an error", _errs164 == 4)


# --- phase 165: dynamic pricing DP and overbooking limit
# One seat, two periods, prices [100 50] selling with
# prob [0.4 0.9]: last period EV max(40, 45) = 45 at price
# 50; two periods left max(0.4*100+0.6*45, 0.9*50+0.1*45)
# = max(67, 49.5) = 67 at price 100, bid price 67.
# Overbooking: capacity 1, 10 periods, price 100 selling
# surely, show prob 0.5, denied cost 300: net(B) =
# 100B - 300*E[max(0, Bin(B,0.5)-1)] gives B=1: 100,
# B=2: 200-75=125, B=3: 300-187.5=112.5, so limit 2.
_r165 = run_source(
    "[pol, v, i] = dynprice(1, 2, [100 50], [0.4 0.9]);"
    "[pol2, v2, i2] = dynprice(1, 10, 100, 1,"
    " 'ShowProb', 0.5, 'DeniedCost', 300);")
check("dynprice DP policy and overbooking limit hand values",
      np.allclose(_r165.env["pol"], [[0, 50], [0, 100]])
      and _r165.env["v"][0, 0] == 67
      and _r165.env["i"].data[0][0]["BidPrice"][0, 0] == 67
      and _r165.env["v2"][0, 0] == 125
      and _r165.env["i2"].data[0][0]["BookingLimit"][0, 0] == 2
      and _r165.env["i2"].data[0][0]["ExpectedDenied"][0, 0]
      == 0.25)
_errs165 = 0
for _bad165 in ("[p, v] = dynprice(1, 2, [100 50], [0.4]);",
                "[p, v] = dynprice(1, 2, 100, 1.5);",
                "[p, v] = dynprice(0, 2, 100, 0.5);",
                "[p, v] = dynprice(1, 2, 100, 0.5,"
                " 'ShowProb', 0.5);"):
    try:
        run_source(_bad165)
    except EvalError:
        _errs165 += 1
check("dynprice misuse is an error", _errs165 == 4)

# --- phase 166: multiclass BCMP product-form network
# One PS node, classes arriving 1 and 2, service 4 each:
# rho = 3/4, L = [(1/4)/(1/4); (2/4)/(1/4)] = [1; 2],
# W = 1 each. Tandem FCFS -> IS: lambda = [2 2],
# node 1 rho 1/2 gives L = 1, W = 1/2; IS node L = 2/2 = 1,
# W = 1/2; Ltot = 2 and Wtot = 2/2 = 1 by Little.
_r166 = run_source(
    "[L, W, lam, i] = bcmp([1; 2], 0, [4; 4], 2);"
    "[L2, W2, lam2, i2] = bcmp([2 0], [0 1; 0 0],"
    " [4 2], [1 3]);")
check("bcmp PS and tandem FCFS-IS hand values",
      np.allclose(_r166.env["L"].ravel(), [1, 2])
      and np.allclose(_r166.env["W"].ravel(), [1, 1])
      and np.allclose(_r166.env["L2"], [[1, 1]])
      and np.allclose(_r166.env["W2"], [[0.5, 0.5]])
      and np.allclose(_r166.env["lam2"], [[2, 2]])
      and _r166.env["i2"].data[0][0]["Ltot"][0, 0] == 2
      and _r166.env["i2"].data[0][0]["Wtot"][0, 0] == 1)
_errs166 = 0
for _bad166 in ("[L, W] = bcmp([1; 2], 0, [4; 5], 1);",
                "[L, W] = bcmp([3; 2], 0, [4; 4], 2);",
                "[L, W] = bcmp([1 0], [0 1; 0 0],"
                " [4 2], [1 5]);",
                "[L, W] = bcmp([1 0], [0 1.2; 0 0],"
                " [4 2], [1 3]);"):
    try:
        run_source(_bad166)
    except EvalError:
        _errs166 += 1
check("bcmp misuse is an error", _errs166 == 4)

# --- phase 167: Weibull PHM fit and age-replacement
# threshold. Seeded lifetimes from alpha=10, beta=2,
# b=0.7 with censoring at 15 must recover the parameters;
# the threshold at cp=1, cf=10 beats run-to-failure, the
# eta=4 threshold is half the eta=1 one (T scales as
# eta^(-1/beta)), and beta=1 never replaces preventively.
_r167 = run_source(
    "rng(7); n = 400; x = [zeros(200,1); ones(200,1)];"
    "eta = exp(0.7*x);"
    "t = 10*(-log(1-rand(n,1))./eta).^(1/2);"
    "cens = t > 15; t = min(t, 15);"
    "[b, alpha, beta, i] = phm(t, x, 'Censoring', cens);"
    "[T, g, ip] = phmpolicy(10, 2, 1, 1, 10);"
    "[T4, g4] = phmpolicy(10, 2, 4, 1, 10);"
    "[Ti, gi] = phmpolicy(10, 1, 1, 1, 10);")
check("phm recovers parameters, phmpolicy threshold scales",
      abs(_r167.env["b"][0, 0] - 0.7) < 0.15
      and abs(_r167.env["alpha"][0, 0] - 10) < 1
      and abs(_r167.env["beta"][0, 0] - 2) < 0.25
      and _r167.env["g"][0, 0]
      < _r167.env["ip"].data[0][0]["RunToFailure"][0, 0]
      and abs(_r167.env["T4"][0, 0]
              / _r167.env["T"][0, 0] - 0.5) < 1e-6
      and np.isinf(_r167.env["Ti"][0, 0])
      and _r167.env["gi"][0, 0] == 1)
_errs167 = 0
for _bad167 in ("[b, a, be] = phm([2; 3; 5], [1; 1; 1]);",
                "[b, a, be] = phm([2; -3; 5], [0; 0; 1]);",
                "[T, g] = phmpolicy(10, 2, 0, 1, 10);",
                "[T, g] = phmpolicy(10, 2, 1, -1, 10);"):
    try:
        run_source(_bad167)
    except EvalError:
        _errs167 += 1
check("phm/phmpolicy misuse is an error", _errs167 == 4)

# --- phase 168: fixed-charge facility location
# fixed [5;5], cost [1 100;100 1]: opening both costs
# 5+5+1+1 = 12 against 106 for either alone. With zero
# fixed cost, demand [6 6] and capacity 10 each, the cheap
# facility cannot take both (load 12 > 10), so one customer
# goes to facility 2: 6*1 + 6*2 = 18. MaxOpen 1 forces the
# 106 single-facility answer.
_r168 = run_source(
    "[o, a, t, i] = facloc([5; 5], [1 100; 100 1]);"
    "[o2, a2, t2, i2] = facloc([0; 0], [1 1; 2 2],"
    " 'Demand', [6 6], 'Capacity', [10; 10]);"
    "[o3, a3, t3] = facloc([5; 5], [1 100; 100 1],"
    " 'MaxOpen', 1);")
check("facloc fixed-charge, capacity and MaxOpen hand values",
      np.allclose(_r168.env["o"].ravel(), [1, 1])
      and np.allclose(_r168.env["a"].ravel(), [1, 2])
      and _r168.env["t"][0, 0] == 12
      and _r168.env["i"].data[0][0]["FixedCost"][0, 0] == 10
      and _r168.env["i"].data[0][0]["TransportCost"][0, 0] == 2
      and np.allclose(_r168.env["o2"].ravel(), [1, 1])
      and _r168.env["t2"][0, 0] == 18
      and np.allclose(
          _r168.env["i2"].data[0][0]["Load"].ravel(), [6, 6])
      and np.allclose(
          _r168.env["i2"].data[0][0]["Utilization"].ravel(),
          [0.6, 0.6])
      and _r168.env["o3"].sum() == 1
      and _r168.env["t3"][0, 0] == 106)
_errs168 = 0
for _bad168 in ("[o, a, t] = facloc([-5; 5], [1 2; 3 4]);",
                "[o, a, t] = facloc([5; 5], [1 2]);",
                "[o, a, t] = facloc([0; 0], [1 1; 2 2],"
                " 'Demand', [6 6], 'Capacity', [5; 5]);",
                "[o, a, t] = facloc([5; 5], [1 2; 3 4],"
                " 'MaxOpen', 3);"):
    try:
        run_source(_bad168)
    except EvalError:
        _errs168 += 1
check("facloc misuse is an error", _errs168 == 4)

# --- phase 169: agent-based warehouse simulation
# Constant demand 2/day, order-up-to 10, lead 1, initial
# stock 10: day 1 no order, then 2/day ordered; ending
# stock 8,6,6,6,6 (avg 6.4), 4 orders of 2, fill rate 1.
# Scarce warehouse: 2 agents, demand 5 each, order-up-to 5,
# no initial stock, warehouse 7, lead 0: only 7 of the 30
# demanded units ever ship, ending backlog 10 + 13 = 23.
# Poisson runs reproduce exactly under rng(seed).
_r169 = run_source(
    "[t, s, d] = agentsim(5, 2, 1, 'OrderUpTo', 10,"
    " 'Distribution', 'constant');"
    "[t2, s2] = agentsim(3, 5, 0, 'Agents', 2,"
    " 'OrderUpTo', 5, 'InitialStock', 0,"
    " 'WarehouseStock', 7, 'Distribution', 'constant');"
    "rng(3); [t3, s3] = agentsim(20, 4, 2, 'Agents', 3);"
    "rng(3); [t4, s4] = agentsim(20, 4, 2, 'Agents', 3);")
check("agentsim constant hand values, scarcity, seeded rng",
      np.allclose(_r169.env["t"],
                  [[1, 10, 10, 1, 6.4, 4, 8, 6, 0]])
      and _r169.env["s"].data[0][0]["FillRate"][0, 0] == 1
      and np.allclose(_r169.env["d"][:, 3], [8, 6, 6, 6, 6])
      and _r169.env["s2"].data[0][0]["TotalFilled"][0, 0] == 7
      and np.allclose(_r169.env["t2"][:, 8], [10, 13])
      and abs(_r169.env["s2"].data[0][0]
              ["WarehouseFillRate"][0, 0] - 7 / 30) < 1e-12
      and np.array_equal(_r169.env["t3"], _r169.env["t4"]))
_errs169 = 0
for _bad169 in ("[t, s] = agentsim(0, 2, 1);",
                "[t, s] = agentsim(5, -2, 1);",
                "[t, s] = agentsim(5, 2, 1,"
                " 'Distribution', 'weibull');",
                "[t, s] = agentsim(5, [2 3], 1, 'Agents', 3);"):
    try:
        run_source(_bad169)
    except EvalError:
        _errs169 += 1
check("agentsim misuse is an error", _errs169 == 4)

# --- phase 170: PDF plot and script report output
# saveas/print write a one-page vector PDF (header, page
# object, title text, EOF); publish(format='pdf') writes an
# A4 report with section heading, code, output and the
# figure title as vector text. Poppler pdfinfo/pdftotext
# validated both shapes independently during development.
_dir170 = tempfile.mkdtemp()
_fig170 = os.path.join(_dir170, "fig.pdf")
_rep170 = os.path.join(_dir170, "rep.m")
with open(_rep170, "w", encoding="utf-8") as _f170:
    _f170.write("%% Section One\n% prose\nx = 2 + 3;\n"
                "disp(x)\nplot([1 2 3], [3 1 2]);"
                " title('Curve');\n")
_r170 = run_source(
    "plot([1 2 3], [2 5 4], 'o-'); title('Demo');"
    " xlabel('x'); grid on; legend('series');"
    f" saveas('{_fig170}');"
    f" p = publish('{_rep170}', 'format', 'pdf',"
    f" 'outputDir', '{_dir170}');")
_pdf170 = open(_fig170, "rb").read()
_reppdf170 = open(os.path.join(_dir170, "rep.pdf"),
                  "rb").read()
check("saveas PDF figure and publish PDF report",
      _pdf170.startswith(b"%PDF-1.4")
      and _pdf170.rstrip().endswith(b"%%EOF")
      and b"/MediaBox [0 0 800 500]" in _pdf170
      and b"(Demo)" in _pdf170 and b"(series)" in _pdf170
      and _reppdf170.startswith(b"%PDF-1.4")
      and b"/MediaBox [0 0 595 842]" in _reppdf170
      and b"(Section One)" in _reppdf170
      and b"(Curve)" in _reppdf170)
_errs170 = 0
for _bad170 in ("plot([1 2]); saveas('fig.png');",
                "plot([1 2]); print('fig.svg', '-dpdf');",
                "plot([1 2]); print('fig.pdf', '-dpng');",
                f"p = publish('{_rep170}', 'format', 'docx');"):
    try:
        run_source(_bad170)
    except EvalError:
        _errs170 += 1
check("PDF output misuse is an error", _errs170 == 4)


# --- phase 171: XML and YAML read/write
# xmlread gives a DOM struct; readstruct/writestruct round-trip a
# struct through .xml/.yaml/.json; yamlencode/yamldecode are the
# text pair. Emitter and parser were cross-checked against
# PyYAML in both directions during development.
_dir171 = tempfile.mkdtemp()
_r171 = run_source(
    "d = xmlread('<root a=\"2\"><item id=\"1\">10</item>"
    "<item id=\"2\">20</item><name>x</name></root>');"
    "s.cfg.n = 3;"
    "s.cfg.items = struct('id', {1, 2}, 'w', {0.5, 1.5});"
    "s.cfg.tags = {'a', 'b'}; s.cfg.mat = [1 2; 3 4];"
    f"writestruct(s, '{_dir171}/c.xml');"
    f"t = readstruct('{_dir171}/c.xml');"
    f"writestruct(s, '{_dir171}/c.yaml');"
    f"u = readstruct('{_dir171}/c.yaml');"
    f"writestruct(s, '{_dir171}/c.json');"
    f"v = readstruct('{_dir171}/c.json');"
    "y = yamldecode(sprintf('list:\\n  - name: a\\n    v: 1"
    "\\n  - name: b\\n    v: 2\\nflow: {x: [1, 2], y: z}"
    "\\nnote: |\\n  line1\\n  line2\\n'));")
_e171 = _r171.env
check("xmlread DOM and struct round-trip xml/yaml/json",
      _e171["d"].data[0][0]["Name"] == "root"
      and _e171["d"].data[0][0]["Attributes"].data[0][0]["a"]
      == "2"
      and _e171["d"].data[0][0]["Children"].data[0][1]
      .data[0][0]["Text"] == "20"
      and _e171["t"].data[0][0]["cfg"].data[0][0]["n"][0, 0]
      == 3
      and _e171["t"].data[0][0]["cfg"].data[0][0]["items"]
      .data[0][1]["w"][0, 0] == 1.5
      and _e171["t"].data[0][0]["cfg"].data[0][0]["tags"]
      .data[0][1] == "b"
      and np.array_equal(
          _e171["t"].data[0][0]["cfg"].data[0][0]["mat"],
          [[1, 2], [3, 4]])
      and _e171["u"].data[0][0]["cfg"].data[0][0]["items"]
      .data[0][0]["id"][0, 0] == 1
      and np.array_equal(
          _e171["u"].data[0][0]["cfg"].data[0][0]["mat"],
          [[1, 2], [3, 4]])
      and _e171["v"].data[0][0]["cfg"].data[0][0]["n"][0, 0]
      == 3
      and _e171["y"].data[0][0]["list"].data[0][1]["name"]
      == "b"
      and np.array_equal(_e171["y"].data[0][0]["flow"]
                         .data[0][0]["x"], [[1, 2]])
      and _e171["y"].data[0][0]["note"] == "line1\nline2\n")
_errs171 = 0
for _bad171 in ("d = xmlread('<a><b></a>');",
                "d = xmlread('<!DOCTYPE a [<!ENTITY x \"y\">]>"
                "<a>&x;</a>');",
                "v = yamldecode('a: &anchor 1');",
                "v = yamldecode(sprintf('a:\\n\tb: 1'));",
                f"s = readstruct('{_dir171}/c.txt');"):
    try:
        run_source(_bad171)
    except EvalError:
        _errs171 += 1
check("XML/YAML misuse is an error", _errs171 == 5)


# --- phase 172: HTTP webread/webwrite/weboptions
# A local ThreadingHTTPServer on 127.0.0.1 (proxy bypassed for
# localhost): JSON GET with query and header, text GET, form and
# JSON POST echo, and a 404 that must surface as an EvalError.
import json as _json172
import threading as _threading172
from http.server import (BaseHTTPRequestHandler as _Handler172,
                         ThreadingHTTPServer as _Server172)
from urllib.parse import parse_qs as _parse_qs172
from urllib.parse import urlparse as _urlparse172


class _Web172(_Handler172):
    def log_message(self, *args):
        pass

    def _send172(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = _urlparse172(self.path)
        if u.path == "/json":
            q = _parse_qs172(u.query)
            self._send172(200, _json172.dumps({
                "q": q.get("q", [""])[0], "n": 3,
                "hdr": self.headers.get("X-Test", "")}).encode(),
                "application/json")
        elif u.path == "/text":
            self._send172(200, b"hello taraz",
                          "text/plain; charset=utf-8")
        else:
            self._send172(404, b"nope", "text/plain")

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        ct = self.headers.get("Content-Type", "")
        if "json" in ct:
            data = _json172.loads(raw)
        else:
            data = {k: v[0] for k, v in
                    _parse_qs172(raw.decode()).items()}
        self._send172(200, _json172.dumps(
            {"echo": data, "ct": ct}).encode(),
            "application/json")


_srv172 = _Server172(("127.0.0.1", 0), _Web172)
_port172 = _srv172.server_address[1]
_threading172.Thread(target=_srv172.serve_forever,
                     daemon=True).start()
_r172 = run_source(
    f"base = 'http://127.0.0.1:{_port172}';"
    "d = webread([base '/json'], 'q', 'x y',"
    " weboptions('HeaderFields', {'X-Test', 'yes'}));"
    "t = webread([base '/text']);"
    "s.name = 'a'; s.v = 2;"
    "r = webwrite([base '/echo'], s);"
    "r2 = webwrite([base '/echo'], s,"
    " weboptions('MediaType', 'application/json'));")
_e172 = _r172.env
check("webread JSON/text and webwrite form/JSON echo",
      _e172["d"].data[0][0]["q"] == "x y"
      and _e172["d"].data[0][0]["n"][0, 0] == 3
      and _e172["d"].data[0][0]["hdr"] == "yes"
      and _e172["t"] == "hello taraz"
      and _e172["r"].data[0][0]["echo"].data[0][0]["name"]
      == "a"
      and _e172["r"].data[0][0]["ct"]
      == "application/x-www-form-urlencoded"
      and _e172["r2"].data[0][0]["echo"].data[0][0]["v"][0, 0]
      == 2
      and _e172["r2"].data[0][0]["ct"] == "application/json")
_errs172 = 0
for _bad172 in (f"webread('http://127.0.0.1:{_port172}/missing')",
                "webread('ftp://example.com/x')",
                "opts = weboptions('Timeout', -1);",
                "opts = weboptions('ContentType', 'xml');"):
    try:
        run_source(_bad172)
    except EvalError:
        _errs172 += 1
check("HTTP misuse and 404 are errors", _errs172 == 4)
_srv172.shutdown()

print(f"\n{PASS} tests passed")
