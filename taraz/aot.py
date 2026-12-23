#!/usr/bin/env python3
"""AOT prototype: compile Taraz's numeric subset to a native binary.

Plan-2 speed axis, step 16 (Vafa's order 2026-12-22 21:57: measured
binary-compile prototype before building the axis on it).

Boundary, stated plainly:
  Compiled subset (real scalars + real 2-D arrays):
    - scalar assignment, arithmetic + - * / ^, comparisons, && || ~,
      unary minus
    - for loops over a:b and a:step:b, while, if/elseif/else,
      break/continue (step 17: the interpreter implements them
      with MATLAB semantics, so the compiled subset may too;
      outside a loop they fall back and the interpreter errors)
    - zeros/ones/eye (one or two dimensions), matrix literals,
      1-based indexed read/write a(i,j) and linear a(k)
      (column-major, as MATLAB), copy b=a, transpose b=a' / a.',
      elementwise + - .* ./ .^ and scalar scaling as a single
      assignment operation, matrix multiply b=a*c, unary -a,
      sum(a) total (COMPAT D01), sum(a,1) / sum(a,2) / sum(a,'all'),
      sum(sum(a)), length(a), numel(a), size(a) / size(a,dim),
      trace(a) (step 20: 2-D arrays and small matrix operations;
      nested matrix expressions and implicit expansion fall back)
    - runtime shape failures (dimension mismatch, out-of-bounds
      or non-integer index, growth assignment, invalid dimension)
      exit the binary with code 42 and run_aot falls back to the
      interpreter, which reproduces the exact MATLAB behaviour
      or error; a compiled program never guesses a shape
    - whitelisted scalar math: sqrt exp log log10 sin cos tan asin
      acos atan atan2 abs floor ceil round sign mod rem min max
    - user scalar functions (step 19): a top-level definition with
      one output and plain scalar parameters, called after its
      definition in the script (the interpreter does not hoist, so
      a call before the definition falls back and errors there);
      inside a body every top-level function is visible, so
      recursion and mutual recursion compile. The output must be
      definitely assigned on every path and at every return, else
      the program falls back and the interpreter reports the
      unassigned output. Multi-output, nested and duplicate
      definitions, and varargin/nargin tricks fall back.
  Interpreter stays (anything else): cells, structs, strings,
    classdef, eval, function handles, plotting, I/O,
    complex values, arrays beyond 2-D, retyping a name between
    scalar and array, dynamic typing tricks.
  Identifiers are mangled (taraz_v_<name>) so a Taraz variable
  named int or sqrt cannot collide with C or libm; assigning a
  name that the same scope also calls (shadowing a builtin or a
  user function, where the interpreter would index instead)
  falls back, as does reading any scalar before it is definitely
  assigned on every path to the read (step 24).
  Automatic fallback: transpile() raises AotUnsupported naming the
    offending construct; run_aot() catches it and runs the source
    through the interpreter unchanged, so behaviour never changes,
    only speed does. A compiled program that disagrees with the
    interpreter is a bug, and test_aot.py guards the boundary.

The generated C is compiled with cc -O2 -lm. Compilation is a
one-time cost, measured separately from run time in bench_aot.py.

Plan-2 step 18: that one-time cost is paid once per program, not
once per run. compile_cached() keys the binary on a hash of the
Taraz source, the result variable, the generated C (so a transpiler
change that changes the C misses), the compiler identity and the
flags; the second run of the same program compiles nothing.
Publishing is atomic (build in a temp dir inside the cache, then
os.replace), a corrupt entry is evicted and rebuilt once, and the
cache is capped so it cannot grow without bound. Cache directory:
$TARAZ_AOT_CACHE_DIR, else $XDG_CACHE_HOME/taraz/aot, else
~/.cache/taraz/aot. run_aot(use_cache=False) restores the step-16
compile-every-time behaviour.

Plan-2 step 21 (speed axis item 4, first half): disp() of a scalar,
an array variable, or a char/string literal joins the subset with
the interpreter's short-format rendering, and build_standalone()
turns a subset script into one native binary that needs no Python
at run time (`taraz build file.m -o prog`). A standalone binary has
no interpreter to fall back to, so the boundary is enforced at
build time instead: an unsupported construct fails the build and
leaves any existing output untouched, and a runtime shape check
prints an error and exits 1 rather than the fallback code 42.
The full interpreter as one binary, and a Windows install, still
have no witness on this machine and are not claimed.

Plan-2 step 22 (compatibility, found by differential probing of
the compiled subset against the interpreter and MathWorks'
official mod/rem/round references): mod/rem/sign now follow
MATLAB exactly in both paths (mod takes the divisor's sign and
mod(x,0) is x; rem takes the dividend's sign and rem(x,0) is
NaN; sign(NaN) is NaN; round is halfway away from zero, with
round(A,n) in the interpreter), and a scalar operation whose
MATLAB result would be complex (sqrt/log/log10 of a negative,
asin/acos outside [-1,1], a negative base to a non-integer
power) exits the binary with the fallback code so the
interpreter produces the complex value; a standalone binary
reports it and exits 1 instead of printing NaN. The compiled
subset previously returned NaN or the wrong sign for all of
these, silently changing behaviour, which the boundary forbids.

Plan-2 step 23 (compatibility, same differential probing, now
over for loops): a compiled for loop previously ran as a C for
loop over the loop variable itself, re-evaluating the bound and
step expressions every iteration. Eight of twelve probed cases
diverged from the interpreter and MATLAB: the loop variable
ended one step past its last value, an empty range overwrote
it, modifying the loop variable or the bound or the step in
the body changed the iteration, continue left it one step
further on, a nested loop over the same variable truncated
the outer loop, and a descending zero step (3:0:1) looped
forever. The generated code now evaluates start, step and
stop once, fixes the iteration count with the interpreter's
own colon formula, and assigns start + step*k each iteration,
which is MATLAB's for semantics exactly.

Plan-2 step 24 (compatibility, same differential probing, now
over definite assignment): C locals start at 0.0, and a scalar
read compiled for any name assigned anywhere in the scope, so
twenty of thirty probed cases silently read 0 where the
interpreter errors or means something else: a never-assigned
name, a read before its assignment, a name assigned only in a
branch that does not run or a loop that is empty, a loop-top
read of a name assigned at the loop's bottom, a function
reading a script variable or its own unassigned output, and
the builtin constants eps/realmax, ans, and end inside an
index expression (A(end/3+1) read A(1)). The generator now
tracks definite assignment at each program point -- parameters
and straight-line assignments are definite, an if joins by
intersection, loop bodies contribute nothing after the loop --
and any other scalar read, a disp of a maybe-assigned array,
or a result variable that is not definitely assigned falls
back to the interpreter, which reproduces its exact error or
value. Programs that compiled correctly before compile still:
the hot loops assign their accumulators before the loop.

Plan-2 step 26 (compatibility, same differential probing, now
over call depth): MATLAB's default RecursionLimit is 500
(MathWorks documentation), but neither path honoured it. The
interpreter's own check said 500 while Python's default frame
limit killed plain recursion at depth 58; the compiled binary
had no limit at all and returned f(2000) = 2000 against the
interpreter's error. The interpreter now raises Python's limit
so its 500 binds (mr._ensure_recursion_headroom), and the
generated C counts user-function call depth -- mutual recursion
and a chain of distinct functions count too, depth is released
on every return -- exiting with the fallback code at the 501st
call so run_aot reproduces the interpreter's exact error; a
standalone binary reports the limit and exits 1.

Plan-2 step 27 (compatibility, same differential probing, now
over summation accuracy against exact arithmetic): a plain
double accumulation loses every small term beside a large one.
Ones(1,100000) with 1e16 first and -1e16 last summed to 0 in
the compiled binary and 99982 in the interpreter (0 along the
non-contiguous axis, trace 986 on a like diagonal, mean 0),
against the exact 99998. Both paths now accumulate sum and
trace (and mean, interpreter-side) in long double and round
once to double, so the small terms survive beside the large
one and the two paths agree on the correctly rounded result;
inf and NaN propagate unchanged.

Plan-2 step 31 (compatibility, same differential probing, now
over the colon operator against MathWorks' published colon
algorithm): the count was floor((b-a)/step)+1 in both paths, so
0:0.1:0.3 had three elements ending at 0.2 where MATLAB gives
four ending at exactly 0.3 (0.3/0.1 is 2.9999999999999996), and
a non-finite operand crashed the interpreter. Both paths now
run MathWorks' algorithm: tol = 2*eps*max(|a|,|b|), integer
start/step counted exactly, otherwise n = round((b-a)/step)
backed off only on an overshoot beyond tol, the right endpoint
snapped to b within tol, values built symmetrically (first
half from a, second half back from the right endpoint, exact
midpoint (a+c)/2), and a non-finite operand is the single NaN.
"""
import hashlib
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile

from mr import RECURSION_LIMIT, _colon_params, parse_source, \
    run_source


class AotUnsupported(Exception):
    """Source uses a construct outside the compiled subset."""


class AotRuntimeFallback(Exception):
    """Compiled binary hit a runtime shape check (exit 42).

    The interpreter must decide: dimension mismatch, growth
    assignment and friends are its semantics to reproduce,
    including raising its exact error.
    """


_MATH1 = {"sqrt", "exp", "log", "log10", "sin", "cos", "tan", "asin",
          "acos", "atan", "fabs", "floor", "ceil", "round"}
# sqrt/log/log10/asin/acos go through domain-checked helpers:
# where MATLAB's result would be complex, the binary must fall
# back to the interpreter, never print NaN (step 22). round is
# halfway away from zero like C round(), but through a helper:
# the interpreter's sign(x)*floor(abs(x)+0.5) maps -0 to +0
# where C round(-0) keeps -0 (step 29).
_CALL1 = {"sqrt": "taraz_sqrt", "exp": "exp", "log": "taraz_log",
          "log10": "taraz_log10",
          "sin": "sin", "cos": "cos", "tan": "tan",
          "asin": "taraz_asin", "acos": "taraz_acos",
          "atan": "atan", "abs": "fabs",
          "floor": "floor", "ceil": "ceil", "round": "taraz_round"}
# mod takes the divisor's sign (mod(x,0) is x), rem the
# dividend's (rem(x,0) is NaN): neither is C remainder(), and
# only rem is fmod(). power() (a builtin since step 40) is not
# compiled either; it falls back to the interpreter, whose
# complex-domain result stands.
_CALL2 = {"atan2": "atan2", "mod": "taraz_mod", "rem": "fmod",
          "min": "taraz_min", "max": "taraz_max"}
_BIN = {"+", "-", "*", "/", "==", "~=", "<", ">", "<=", ">=",
        "&&", "||", "&", "|"}


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SPECIAL = {"i", "j", "inf", "Inf", "nan", "NaN", "true", "false"}


def _c(name):
    return "taraz_v_" + name


def _c_literal(text):
    """C string literal for Taraz char/string text, byte-exact UTF-8."""
    out = []
    for byte in text.encode("utf-8"):
        ch = chr(byte)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif 32 <= byte < 127:
            out.append(ch)
        else:
            out.append("\\%03o" % byte)
    return '"' + "".join(out) + '"'


class _Gen:
    def __init__(self, functions=None, all_functions=None,
                 assigned=(), output=None, definite=()):
        self.scalars = []      # declaration order
        # name -> (static rows, static cols); each int or None.
        # Runtime dimensions live in taraz_r_<name>/taraz_c_<name>,
        # captured at allocation, so later variable changes and
        # reallocation with a new size stay correct.
        self.arrays = {}
        self.temp = 0
        self.lines = []
        self.depth = 1
        self.loop_depth = 0
        # name -> (params, output, body) callable from this scope;
        # the script scope grows it as definitions are passed, a
        # function body sees every top-level definition at once.
        self.functions = dict(functions or {})
        self.all_functions = all_functions or {}
        self.assigned = set(assigned)  # scalar-assigned in scope
        # Definitely assigned at the current program point (step
        # 24): a scalar read is compiled only for a name in this
        # set. C locals start at 0.0, so reading a name that is
        # merely assigned somewhere in the scope -- later, in a
        # branch that may not run, in a loop that may be empty,
        # in the script outside a function -- silently read 0
        # where the interpreter errors (or, for eps/realmax/ans/
        # end, means something else entirely). Such reads fall
        # back; the interpreter decides.
        self.definite = set(definite)
        self.output = output           # function output name or None
        self.used_functions = set()
        # Sequencing temps (step 25), declared at scope top:
        # C leaves the evaluation order of function arguments
        # and of most binary operands unspecified, and gcc
        # evaluates call arguments right to left, so a disp()
        # side effect in g(f(1),f(2)) printed reversed against
        # the interpreter's left-to-right order. A
        # comma sequence into fresh temps pins the order
        # inside any expression, including a while condition
        # that re-evaluates it; -O2 removes the temps when no
        # side effect needs them.
        self.temps = []

    def emit(self, text):
        self.lines.append("    " * self.depth + text)

    def declare(self, name):
        if not _IDENT.match(name):
            raise AotUnsupported(f"identifier {name!r}")
        if name not in self.scalars and name not in self.arrays:
            self.scalars.append(name)

    def _tmp(self):
        self.temp += 1
        return f"taraz_t{self.temp}"

    def _seq(self, c_exprs):
        """(temps, comma parts) evaluating c_exprs left to right."""
        temps, parts = [], []
        for c_expr in c_exprs:
            name = f"taraz_s{len(self.temps) + 1}"
            self.temps.append(name)
            temps.append(name)
            parts.append(f"{name} = {c_expr}")
        return temps, parts

    def temp_decls(self):
        return "".join(f"    double {name};\n" for name in self.temps)

    def register_array(self, name, static_rows, static_cols):
        if not _IDENT.match(name):
            raise AotUnsupported(f"identifier {name!r}")
        if name in self.scalars:
            raise AotUnsupported(f"{name} retyped as array")
        if name == self.output:
            raise AotUnsupported("function output is an array")
        self.arrays[name] = (static_rows, static_cols)

    def array_decls(self):
        return "".join(
            f"    double *{_c(name)} = NULL;\n"
            f"    long taraz_r_{name} = 0, taraz_c_{name} = 0;\n"
            for name in self.arrays)

    # ---- expressions -------------------------------------------------
    def expr(self, node):
        kind = node[0]
        if kind == "num":
            return repr(float(node[1]))
        if kind == "var":
            name = node[1]
            if name in ("nargin", "nargout", "varargin", "varargout"):
                raise AotUnsupported(name)
            if name in self.arrays:
                raise AotUnsupported(f"array {name} used as scalar")
            if name in self.definite:
                self.declare(name)
                return _c(name)
            if name == "pi" and name not in self.assigned:
                return "3.14159265358979323846"
            # Never assigned here: undefined, a builtin constant
            # (eps, realmax), ans, end inside an index expression,
            # a special value (i, inf, true), or a function used
            # as a value. Maybe assigned (a branch, a loop, later
            # in the scope): the interpreter's answer depends on
            # the path taken. Either way the C local's initial
            # 0.0 is not that answer, so fall back.
            raise AotUnsupported(
                f"read of {name} before definite assignment")
        if kind == "un":
            op, sub = node[1], self.expr(node[2])
            if op == "-":
                return f"(-{sub})"
            if op == "~":
                return f"(!({sub}))"
            if op == "+":
                return f"(+{sub})"
            raise AotUnsupported(f"unary {op}")
        if kind == "bin":
            op = node[1]
            if op == "^":
                temps, parts = self._seq(
                    [self.expr(node[2]), self.expr(node[3])])
                return ("(" + ", ".join(parts)
                        + f", taraz_pow({temps[0]}, {temps[1]}))")
            if op not in _BIN:
                raise AotUnsupported(f"operator {op}")
            if op in ("&&", "||"):
                # MATLAB's short-circuit pair: C's own operators
                # already evaluate the left side first and the
                # right side only when needed.
                return (f"({self.expr(node[2])} {op}"
                        f" {self.expr(node[3])})")
            # Every other binary operator evaluates both sides,
            # left first, in the interpreter. That includes &
            # and |, which are NOT short-circuit in MATLAB:
            # mapping them to C &&/|| (the pre-step-25 code)
            # silently skipped a disp() side effect, and even
            # an out-of-range index error, on the right side
            # whenever the left side decided the result.
            temps, parts = self._seq(
                [self.expr(node[2]), self.expr(node[3])])
            if op in ("&", "|"):
                c_op = "&&" if op == "&" else "||"
                core = (f"({temps[0]} != 0.0) {c_op}"
                        f" ({temps[1]} != 0.0)")
            else:
                c_op = "!=" if op == "~=" else op
                core = f"{temps[0]} {c_op} {temps[1]}"
            return "(" + ", ".join(parts) + f", {core})"
        if kind == "call":
            return self.call(node[1], node[2])
        raise AotUnsupported(f"expression {kind}")

    def call(self, name, args):
        if name in self.arrays:
            if len(args) == 1:
                return (f"taraz_at1({_c(name)}, taraz_r_{name},"
                        f" taraz_c_{name}, {self.expr(args[0])})")
            if len(args) == 2:
                temps, parts = self._seq(
                    [self.expr(args[0]), self.expr(args[1])])
                return ("(" + ", ".join(parts)
                        + f", taraz_at({_c(name)}, taraz_r_{name},"
                        f" taraz_c_{name}, {temps[0]}, {temps[1]}))")
            raise AotUnsupported(f"indexing {name} with {len(args)} subs")
        if name in self.functions:
            params = self.functions[name][0]
            if len(args) != len(params):
                raise AotUnsupported(
                    f"user function {name} called with {len(args)} args")
            self.used_functions.add(name)
            if len(args) < 2:
                inner = ", ".join(self.expr(a) for a in args)
                return f"taraz_fn_{name}({inner})"
            temps, parts = self._seq([self.expr(a) for a in args])
            return ("(" + ", ".join(parts)
                    + f", taraz_fn_{name}({', '.join(temps)}))")
        if name in _CALL1 and len(args) == 1:
            return f"{_CALL1[name]}({self.expr(args[0])})"
        if name in _CALL2 and len(args) == 2:
            temps, parts = self._seq(
                [self.expr(args[0]), self.expr(args[1])])
            return ("(" + ", ".join(parts)
                    + f", {_CALL2[name]}({temps[0]}, {temps[1]}))")
        if name == "sign" and len(args) == 1:
            return f"taraz_sign({self.expr(args[0])})"
        if name == "sum" and len(args) == 1 and args[0][0] == "call" \
                and args[0][1] == "sum" and len(args[0][2]) == 1 \
                and args[0][2][0][0] == "var" \
                and args[0][2][0][1] in self.arrays:
            arr = args[0][2][0][1]  # sum(sum(A)): total, any shape
            return (f"taraz_sum_all({_c(arr)}, taraz_r_{arr},"
                    f" taraz_c_{arr})")
        if name in ("sum", "length", "numel", "size", "trace") \
                and args and args[0][0] == "var" \
                and args[0][1] in self.arrays:
            arr = args[0][1]
            ptr = f"{_c(arr)}, taraz_r_{arr}, taraz_c_{arr}"
            if name == "sum" and len(args) == 1:
                # Taraz semantics (COMPAT D01): sum without a
                # dimension is the total, whatever the shape.
                return f"taraz_sum_all({ptr})"
            if name == "sum" and len(args) == 2 \
                    and args[1] == ("str", "all"):
                return f"taraz_sum_all({ptr})"
            if name == "length" and len(args) == 1:
                return f"taraz_length({ptr})"
            if name == "numel" and len(args) == 1:
                return f"taraz_numel({ptr})"
            if name == "size" and len(args) == 2:
                return f"taraz_size({ptr}, {self.expr(args[1])})"
            if name == "trace" and len(args) == 1:
                return f"taraz_trace({ptr})"
        raise AotUnsupported(f"call {name}")

    # ---- statements --------------------------------------------------
    def block(self, stmts):
        for stmt in stmts:
            self.stmt(stmt)

    def stmt(self, node):
        kind = node[0]
        if kind == "assign":
            self.assign(node[1], node[2])
            if isinstance(node[1], str):
                # Only now: the right-hand side read the old
                # value, which had to be definite already.
                self.definite.add(node[1])
        elif kind == "for":
            self.for_loop(node)
        elif kind == "while":
            self.emit(f"while ({self.expr(node[1])}) {{")
            self.depth += 1
            self.loop_depth += 1
            before = self.definite
            self.definite = set(before)
            self.block(node[2])
            # The body may run zero times, and a read at its top
            # sees the first iteration, not the last: nothing
            # assigned only inside is definite after (or at the
            # top of) the loop.
            self.definite = before
            self.loop_depth -= 1
            self.depth -= 1
            self.emit("}")
        elif kind == "if":
            branches, otherwise = node[1], node[2]
            before = self.definite
            ends = []
            for i, (cond, body) in enumerate(branches):
                self.definite = set(before)
                head = "if" if i == 0 else "} else if"
                self.emit(f"{head} ({self.expr(cond)}) {{")
                self.depth += 1
                self.block(body)
                self.depth -= 1
                ends.append(self.definite)
            if otherwise:
                self.definite = set(before)
                self.emit("} else {")
                self.depth += 1
                self.block(otherwise)
                self.depth -= 1
                ends.append(self.definite)
            else:
                ends.append(set(before))
            self.emit("}")
            # Definite after the if only if definite on every
            # path through it.
            self.definite = set.intersection(*ends)
        elif kind in ("break", "continue"):
            if not self.loop_depth:
                raise AotUnsupported(kind + " outside a loop")
            self.emit(kind + ";")
        elif kind == "return":
            if self.output is None:
                raise AotUnsupported("return outside a function")
            # Release the call depth taken at entry (step 26);
            # every exit from a compiled function goes through
            # here or the fallthrough return in _gen_function.
            self.emit("{ taraz_call_depth--; "
                      f"return {_c(self.output)}; }}")
        elif kind == "expr":
            self.expr_stmt(node[1], semi=len(node) > 3 and node[3])
        else:
            raise AotUnsupported(f"statement {kind}")

    def expr_stmt(self, node, semi=False):
        # disp(x) is the one output statement in the subset (step
        # 21): a standalone binary must be able to show its result.
        # A user function or an assigned variable named disp keeps
        # the interpreter's meaning, so it falls back.
        if node[0] == "call" and node[1] == "disp" \
                and ("disp" in self.arrays or "disp" in self.assigned):
            raise AotUnsupported("disp shadowed by a variable")
        if node[0] == "call" and node[1] == "disp" \
                and "disp" not in self.functions:
            args = node[2]
            if len(args) != 1:
                raise AotUnsupported(f"disp with {len(args)} args")
            arg = args[0]
            if arg[0] == "str":
                self.emit(f"puts({_c_literal(arg[1])});")
            elif arg[0] == "string":
                self.emit(f"puts({_c_literal(chr(34) + arg[1] + chr(34))});")
            elif arg[0] == "var" and arg[1] in self.arrays:
                name = arg[1]
                if name not in self.definite:
                    # taraz_disp_array prints [] for a NULL
                    # buffer; a maybe-assigned array is the
                    # interpreter's undefined-variable error,
                    # not an empty array (step 24).
                    raise AotUnsupported(
                        f"disp of {name} before definite assignment")
                self.emit(f"taraz_disp_array({_c(name)}, taraz_r_{name},"
                          f" taraz_c_{name});")
            else:
                self.emit(f"taraz_disp({self.expr(arg)});")
            return
        if not semi and not (node[0] == "call"
                             and node[1] in self.functions):
            # A bare expression echoes its value in the interpreter
            # (a bare user-function call echoes nothing, observed)
            # (ans display); the subset does not replicate echo
            # semantics, so it falls back and the interpreter
            # prints exactly what it always printed. disp() above
            # is the compiled way to show a result.
            raise AotUnsupported("bare expression echo (add disp or ;)")
        self.emit(f"{self.expr(node)};")

    # ---- matrix assignment (step 20) ---------------------------------
    def _static_dim(self, node):
        if node[0] == "num" and float(node[1]).is_integer() \
                and node[1] >= 0:
            return int(node[1])
        return None

    def _ensure(self, target, rows_expr, cols_expr):
        self.emit(f"taraz_ensure(&{_c(target)}, &taraz_r_{target},"
                  f" &taraz_c_{target}, taraz_dim({rows_expr}),"
                  f" taraz_dim({cols_expr}));")

    def _swap_in(self, target, tmp, rows, cols):
        """Adopt a freshly computed buffer as target's value.

        Used where the source may alias the target (copy, transpose,
        matmul, dimensional sum): compute aside, then swap, so the
        old buffer is freed only after every read is done.
        """
        self.emit(f"free({_c(target)}); {_c(target)} = {tmp};"
                  f" taraz_r_{target} = {rows};"
                  f" taraz_c_{target} = {cols};")

    def _array_operand(self, node):
        """Array variable name of an operand, else None."""
        if node[0] == "var" and node[1] in self.arrays:
            return node[1]
        return None

    def assign(self, target, value):
        if not isinstance(target, str):
            raise AotUnsupported(f"assign target {target!r}")
        kind = value[0]
        # a = zeros/ones/eye(...)
        if kind == "call" and value[1] in ("zeros", "ones", "eye"):
            self._assign_construct(target, value)
            return
        # a = [1 2; 3 4]
        if kind == "matrix":
            self._assign_literal(target, value)
            return
        # b = a  (value copy, never aliasing)
        src = self._array_operand(value)
        if src is not None:
            self.register_array(target, *self.arrays[src])
            if target != src:
                self.emit(f"{{ if (!{_c(src)}) taraz_fail();")
                self.depth += 1
                self._ensure(target, f"(double)taraz_r_{src}",
                             f"(double)taraz_c_{src}")
                self.emit(f"memcpy({_c(target)}, {_c(src)},"
                          f" (size_t)(taraz_r_{src} * taraz_c_{src})"
                          " * sizeof(double));")
                self.depth -= 1
                self.emit("}")
                return
            tmp = self._tmp()
            self.emit(f"{{ double *{tmp} = taraz_copy({_c(src)},"
                      f" taraz_r_{src}, taraz_c_{src});")
            self.depth += 1
            self._swap_in(target, tmp, f"taraz_r_{src}",
                          f"taraz_c_{src}")
            self.depth -= 1
            self.emit("}")
            return
        # b = a' / a.'  (real subset: both are the transpose)
        if kind in ("transpose", "ctranspose"):
            src = self._array_operand(value[1])
            if src is None:
                raise AotUnsupported("transpose of non-array")
            rows, cols = self.arrays[src]
            self.register_array(target, cols, rows)
            tmp, i, j = self._tmp(), self._tmp(), self._tmp()
            self.emit(f"{{ if (!{_c(src)}) taraz_fail();")
            self.depth += 1
            if target != src:
                self._ensure(target, f"(double)taraz_c_{src}",
                             f"(double)taraz_r_{src}")
                dest = _c(target)
            else:
                self.emit(f"double *{tmp} = taraz_alloc(taraz_c_{src},"
                          f" taraz_r_{src});")
                dest = tmp
            self.emit(f"for (long {j} = 0; {j} < taraz_c_{src}; {j}++)"
                      f" for (long {i} = 0; {i} < taraz_r_{src}; {i}++)"
                      f" {dest}[{j} + {i} * taraz_c_{src}] ="
                      f" {_c(src)}[{i} + {j} * taraz_r_{src}];")
            if target == src:
                self._swap_in(target, tmp, f"taraz_c_{src}",
                              f"taraz_r_{src}")
            self.depth -= 1
            self.emit("}")
            return
        # b = -a / +a
        if kind == "un" and value[1] in ("-", "+"):
            src = self._array_operand(value[2])
            if src is not None:
                self._assign_elementwise(target, src, None, value[1])
                return
        # b = a <op> c / a <op> scalar / scalar <op> a / a * c
        if kind == "bin":
            left = self._array_operand(value[2])
            right = self._array_operand(value[3])
            if left is not None or right is not None:
                self._assign_binop(target, value, left, right)
                return
            if value[2][0] == "matrix" or value[3][0] == "matrix":
                raise AotUnsupported("matrix literal in expression")
        # b = sum(a,dim); sum(a) and sum(a,'all') are scalar totals
        if kind == "call" and value[1] == "sum" and len(value[2]) == 2 \
                and value[2][0][0] == "var" \
                and value[2][0][1] in self.arrays \
                and value[2][1] != ("str", "all"):
            self._assign_sum(target, value)
            return
        # b = size(a)
        if kind == "call" and value[1] == "size" and len(value[2]) == 1 \
                and value[2][0][0] == "var" \
                and value[2][0][1] in self.arrays:
            src = value[2][0][1]
            self.register_array(target, 1, 2)
            r, c = self._tmp(), self._tmp()
            self.emit(f"{{ if (!{_c(src)}) taraz_fail();"
                      f" long {r} = taraz_r_{src}, {c} = taraz_c_{src};")
            self.depth += 1
            self._ensure(target, "1.0", "2.0")
            self.emit(f"{_c(target)}[0] = (double){r};"
                      f" {_c(target)}[1] = (double){c};")
            self.depth -= 1
            self.emit("}")
            return
        # scalar assignment
        if target in self.arrays:
            raise AotUnsupported(f"{target} retyped as scalar")
        self.declare(target)
        self.emit(f"{_c(target)} = {self.expr(value)};")

    def _assign_construct(self, target, value):
        name, args = value[1], value[2]
        if len(args) == 1:
            rows = cols = args[0]
        elif len(args) == 2:
            rows, cols = args
        else:
            raise AotUnsupported(f"{name} with {len(args)} dimensions")
        self.register_array(target, self._static_dim(rows),
                            self._static_dim(cols))
        # Dimension expressions evaluate left to right into
        # temps before taraz_ensure runs, so they still read
        # the target's old value; a single dimension (zeros(n))
        # evaluates once, not once per axis (step 25: the old
        # code emitted the expression twice and a disp() side
        # effect in it printed twice). Then the buffer is
        # reused at the same size or reallocated.
        if len(args) == 1:
            dim = self._tmp()
            self.emit(f"double {dim} = {self.expr(rows)};")
            self._ensure(target, dim, dim)
        else:
            dim_r, dim_c = self._tmp(), self._tmp()
            self.emit(f"double {dim_r} = {self.expr(rows)};")
            self.emit(f"double {dim_c} = {self.expr(cols)};")
            self._ensure(target, dim_r, dim_c)
        n = f"(taraz_r_{target} * taraz_c_{target})"
        if name == "zeros":
            self.emit(f"memset({_c(target)}, 0, {n} * sizeof(double));")
        elif name == "ones":
            k = self._tmp()
            self.emit(f"for (long {k} = 0; {k} < {n}; {k}++)"
                      f" {_c(target)}[{k}] = 1.0;")
        else:  # eye
            k, d = self._tmp(), self._tmp()
            self.emit(f"memset({_c(target)}, 0, {n} * sizeof(double));")
            self.emit(f"for (long {k} = 0, {d} = taraz_r_{target}"
                      f" < taraz_c_{target} ? taraz_r_{target}"
                      f" : taraz_c_{target}; {k} < {d}; {k}++)"
                      f" {_c(target)}[{k} + {k} * taraz_r_{target}]"
                      " = 1.0;")

    def _assign_literal(self, target, value):
        rows = value[1]
        if not rows or not rows[0] \
                or any(len(row) != len(rows[0]) for row in rows):
            raise AotUnsupported("ragged or empty matrix literal")
        n_rows, n_cols = len(rows), len(rows[0])
        # Evaluate every element aside first: a literal may read
        # the target's own old elements.
        temps = {}
        for i, row in enumerate(rows):
            for j, node in enumerate(row):
                tmp = self._tmp()
                temps[i, j] = tmp
                self.emit(f"double {tmp} = {self.expr(node)};")
        self.register_array(target, n_rows, n_cols)
        self._ensure(target, f"{n_rows}.0", f"{n_cols}.0")
        for (i, j), tmp in temps.items():  # column-major storage
            self.emit(f"{_c(target)}[{i} + {j} * {n_rows}] = {tmp};")

    def _assign_elementwise(self, target, src, other, op):
        """target = src <op> other, other an array name, a scalar
        C expression, or None for unary. In-place is safe: each
        element is read and written at its own index only, and a
        scalar operand is precomputed by the caller."""
        rows, cols = self.arrays[src]
        self.register_array(target, rows, cols)
        k = self._tmp()
        check = f"if (!{_c(src)}) taraz_fail();"
        if isinstance(other, str) and other in self.arrays:
            check += (f" if (!{_c(other)} || taraz_r_{other}"
                      f" != taraz_r_{src} || taraz_c_{other}"
                      f" != taraz_c_{src}) taraz_fail();")
            rhs = f"{_c(src)}[{k}] {op} {_c(other)}[{k}]"
        elif other is None:
            rhs = f"{op}{_c(src)}[{k}]"
        else:
            rhs = f"{_c(src)}[{k}] {op} ({other})"
        self.emit(f"{{ {check}")
        self.depth += 1
        self._ensure(target, f"(double)taraz_r_{src}",
                     f"(double)taraz_c_{src}")
        self.emit(f"for (long {k} = 0; {k} < taraz_r_{target}"
                  f" * taraz_c_{target}; {k}++)"
                  f" {_c(target)}[{k}] = {rhs};")
        self.depth -= 1
        self.emit("}")

    def _assign_binop(self, target, value, left, right):
        op = value[1]
        elem = {"+": "+", "-": "-", ".*": "*", "./": "/", ".^": None}
        if left is not None and right is not None:
            if op == "*":
                self._assign_matmul(target, left, right)
                return
            if op not in elem:
                raise AotUnsupported(f"matrix operator {op}")
            if op == ".^":
                self._assign_pow(target, left, None, other=right)
                return
            self._assign_elementwise(target, left, right, elem[op])
            return
        # one array, one scalar expression (precomputed aside, as
        # it may read the target's old elements)
        src = left if left is not None else right
        scalar_node = value[3] if left is not None else value[2]
        if op == "*":
            op = ".*"
        if op == "/" and left is not None:
            op = "./"
        if op == "^" and left is None:
            op = ".^"  # scalar ^ array: elementwise, as parsed
        if op not in elem and not (op == ".^"):
            raise AotUnsupported(f"matrix operator {op}")
        tmp = self._tmp()
        self.emit(f"double {tmp} = {self.expr(scalar_node)};")
        if op == ".^":
            if left is not None:
                self._assign_pow(target, src, tmp)
            else:
                self._assign_pow_scalar_base(target, src, tmp)
            return
        if left is not None:
            self._assign_elementwise(target, src, tmp, elem[op])
        else:  # scalar <op> array: operand order matters
            rows, cols = self.arrays[src]
            self.register_array(target, rows, cols)
            k = self._tmp()
            self.emit(f"{{ if (!{_c(src)}) taraz_fail();")
            self.depth += 1
            self._ensure(target, f"(double)taraz_r_{src}",
                         f"(double)taraz_c_{src}")
            self.emit(f"for (long {k} = 0; {k} < taraz_r_{target}"
                      f" * taraz_c_{target}; {k}++)"
                      f" {_c(target)}[{k}] = {tmp} {elem[op]}"
                      f" {_c(src)}[{k}];")
            self.depth -= 1
            self.emit("}")

    def _assign_pow(self, target, src, exponent, other=None):
        rows, cols = self.arrays[src]
        self.register_array(target, rows, cols)
        k = self._tmp()
        exp = f"{_c(other)}[{k}]" if other is not None else exponent
        check = f"if (!{_c(src)}) taraz_fail();"
        if other is not None:  # array .^ array: shapes must match
            check += (f" if (!{_c(other)} || taraz_r_{other}"
                      f" != taraz_r_{src} || taraz_c_{other}"
                      f" != taraz_c_{src}) taraz_fail();")
        self.emit(f"{{ {check}")
        self.depth += 1
        self._ensure(target, f"(double)taraz_r_{src}",
                     f"(double)taraz_c_{src}")
        self.emit(f"for (long {k} = 0; {k} < taraz_r_{target}"
                  f" * taraz_c_{target}; {k}++)"
                  f" {_c(target)}[{k}] = taraz_pow({_c(src)}[{k}], {exp});")
        self.depth -= 1
        self.emit("}")

    def _assign_pow_scalar_base(self, target, src, base):
        rows, cols = self.arrays[src]
        self.register_array(target, rows, cols)
        k = self._tmp()
        self.emit(f"{{ if (!{_c(src)}) taraz_fail();")
        self.depth += 1
        self._ensure(target, f"(double)taraz_r_{src}",
                     f"(double)taraz_c_{src}")
        self.emit(f"for (long {k} = 0; {k} < taraz_r_{target}"
                  f" * taraz_c_{target}; {k}++)"
                  f" {_c(target)}[{k}] = taraz_pow({base}, {_c(src)}[{k}]);")
        self.depth -= 1
        self.emit("}")

    def _assign_matmul(self, target, left, right):
        l_rows, _ = self.arrays[left]
        _, r_cols = self.arrays[right]
        self.register_array(target, l_rows, r_cols)
        tmp, i, j, k, b = (self._tmp() for _ in range(5))
        reuse = target not in (left, right)
        self.emit(f"{{ if (!{_c(left)} || !{_c(right)}"
                  f" || taraz_c_{left} != taraz_r_{right})"
                  " taraz_fail();")
        self.depth += 1
        if reuse:
            # Hot-loop shape c=a*b: keep c's buffer across
            # iterations instead of allocating per multiply.
            self._ensure(target, f"(double)taraz_r_{left}",
                         f"(double)taraz_c_{right}")
            self.emit(f"memset({_c(target)}, 0, (size_t)(taraz_r_{left}"
                      f" * taraz_c_{right}) * sizeof(double));")
            dest = _c(target)
        else:
            self.emit(f"double *{tmp} = taraz_alloc(taraz_r_{left},"
                      f" taraz_c_{right});")
            dest = tmp
        # Column-major ikj: inner loop walks contiguous columns.
        self.emit(f"for (long {j} = 0; {j} < taraz_c_{right}; {j}++)")
        self.depth += 1
        self.emit(f"for (long {k} = 0; {k} < taraz_c_{left}; {k}++) {{")
        self.depth += 1
        self.emit(f"double {b} = {_c(right)}[{k} + {j}"
                  f" * taraz_r_{right}];")
        self.emit(f"for (long {i} = 0; {i} < taraz_r_{left}; {i}++)"
                  f" {dest}[{i} + {j} * taraz_r_{left}] +="
                  f" {_c(left)}[{i} + {k} * taraz_r_{left}] * {b};")
        self.depth -= 1
        self.emit("}")
        self.depth -= 1
        if not reuse:
            self._swap_in(target, tmp, f"taraz_r_{left}",
                          f"taraz_c_{right}")
        self.depth -= 1
        self.emit("}")

    def _assign_sum(self, target, value):
        """b = sum(a,dim) with a literal dimension 1 or 2."""
        src = value[2][0][1]
        rows, cols = self.arrays[src]
        if value[2][1][0] == "num" and value[2][1][1] in (1.0, 2.0):
            dim = int(value[2][1][1])
        else:
            raise AotUnsupported("sum with non-literal dimension")
        self.register_array(target, 1 if dim == 1 else rows,
                            cols if dim == 1 else 1)
        tmp, i, j = self._tmp(), self._tmp(), self._tmp()
        # An empty dimension's MATLAB shape is the interpreter's
        # to reproduce; fall back rather than guessing it.
        self.emit(f"{{ if (!{_c(src)} || taraz_r_{src} == 0"
                  f" || taraz_c_{src} == 0) taraz_fail();")
        self.depth += 1
        reuse = target != src
        if dim == 1:
            if reuse:
                self._ensure(target, "1.0", f"(double)taraz_c_{src}")
                self.emit(f"memset({_c(target)}, 0,"
                          f" (size_t)taraz_c_{src} * sizeof(double));")
                dest = _c(target)
            else:
                self.emit(f"double *{tmp} = taraz_alloc(1,"
                          f" taraz_c_{src});")
                dest = tmp
            acc = self._tmp()
            self.emit(f"for (long {j} = 0; {j} < taraz_c_{src}; {j}++) {{"
                      f" long double {acc} = 0.0L;"
                      f" for (long {i} = 0; {i} < taraz_r_{src}; {i}++)"
                      f" {acc} += (long double){_c(src)}[{i} + {j}"
                      f" * taraz_r_{src}];"
                      f" {dest}[{j}] = (double){acc}; }}")
            if not reuse:
                self._swap_in(target, tmp, "1", f"taraz_c_{src}")
        else:
            if reuse:
                self._ensure(target, f"(double)taraz_r_{src}", "1.0")
                self.emit(f"memset({_c(target)}, 0,"
                          f" (size_t)taraz_r_{src} * sizeof(double));")
                dest = _c(target)
            else:
                self.emit(f"double *{tmp} = taraz_alloc(taraz_r_{src},"
                          " 1);")
                dest = tmp
            acc = self._tmp()
            self.emit(f"for (long {i} = 0; {i} < taraz_r_{src}; {i}++) {{"
                      f" long double {acc} = 0.0L;"
                      f" for (long {j} = 0; {j} < taraz_c_{src}; {j}++)"
                      f" {acc} += (long double){_c(src)}[{i} + {j}"
                      f" * taraz_r_{src}];"
                      f" {dest}[{i}] = (double){acc}; }}")
            if not reuse:
                self._swap_in(target, tmp, f"taraz_r_{src}", "1")
        self.depth -= 1
        self.emit("}")

    @staticmethod
    def _literal_number(node):
        if node[0] == "num":
            return float(node[1])
        if node[0] == "un" and node[1] in ("-", "+"):
            value = _Gen._literal_number(node[2])
            if value is not None:
                return -value if node[1] == "-" else value
        return None

    @classmethod
    def _range_nonempty(cls, rng):
        """Literal a:step:b with a positive colon count."""
        start = cls._literal_number(rng[1])
        step = cls._literal_number(rng[2]) if rng[2] is not None \
            else 1.0
        stop = cls._literal_number(rng[3])
        if start is None or step is None or stop is None:
            return False
        count, _ = _colon_params(start, step, stop)
        return count > 0 and all(
            math.isfinite(v) for v in (start, step, stop))

    def for_loop(self, node):
        _, var, rng, body = node[0], node[1], node[2], node[3]
        if rng[0] != "range":
            raise AotUnsupported("for over non-range")
        start = self.expr(rng[1])
        step = self.expr(rng[2]) if rng[2] is not None else "1.0"
        stop = self.expr(rng[3])
        if var in self.arrays:
            raise AotUnsupported(f"loop variable {var} is an array")
        self.declare(var)
        # MATLAB for semantics (step 23, differential probing):
        # the range is evaluated once before the first iteration,
        # the iteration count is fixed then, and each value is
        # start + step*k. Modifying the loop variable, the bound
        # or the step inside the body therefore changes nothing,
        # an empty range leaves the loop variable untouched, a
        # finished loop leaves it at its last value (not one step
        # past), and a zero step is an empty range in either
        # direction. The count and values are MathWorks' colon
        # algorithm (step 31), the interpreter's own _colon_params
        # transcribed: tol = 2*eps*max(|a|,|b|), integer start
        # and step counted exactly, otherwise round((b-a)/step)
        # backed off only on an overshoot beyond tol, the right
        # endpoint snapped to b within tol, values symmetric
        # (first half from a, second half back from c, exact
        # midpoint), so 0:0.1:0.3 iterates four times ending at
        # exactly 0.3 in both paths; a non-finite operand is the
        # single NaN iteration, and an unbounded count falls
        # back to the interpreter.
        ta, ts, tb, tn, tk = (self._tmp() for _ in range(5))
        tc, td = self._tmp(), self._tmp()
        self.emit("{")
        self.depth += 1
        self.emit(f"double {ta} = {start};")
        self.emit(f"double {ts} = {step};")
        self.emit(f"double {tb} = {stop};")
        self.emit(f"long long {tn} = 0;")
        self.emit(f"double {tc} = {tb}; double {td} = -1.0;")
        self.emit(f"if (!isfinite({ta}) || !isfinite({ts})"
                  f" || !isfinite({tb})) {{ {tn} = 1; {tc} = NAN; }}")
        self.emit(f"else if ({ts} != 0.0 && !({ta} < {tb}"
                  f" && {ts} < 0.0) && !({tb} < {ta}"
                  f" && {ts} > 0.0)) {{")
        self.depth += 1
        self.emit(f"double {tk}tol = 2.0 * 2.220446049250313e-16"
                  f" * fmax(fabs({ta}), fabs({tb}));")
        self.emit(f"double {tk}sig = {ts} > 0.0 ? 1.0 : -1.0;")
        self.emit(f"if ({ta} == floor({ta}) && {ts} == 1.0)"
                  f" {td} = floor({tb}) - {ta};")
        self.emit(f"else if ({ta} == floor({ta})"
                  f" && {ts} == floor({ts})) {{"
                  f" double {tk}qq = floor({ta} / {ts});"
                  f" double {tk}rr = {ta} - {tk}qq * {ts};"
                  f" {td} = floor(({tb} - {tk}rr) / {ts})"
                  f" - {tk}qq; }}")
        self.emit(f"else {{ {td} = taraz_round(({tb} - {ta})"
                  f" / {ts}); if ({tk}sig * ({ta} + {td} * {ts}"
                  f" - {tb}) > {tk}tol) {td} -= 1.0; }}")
        self.emit(f"if (!({td} <= 9e15)) taraz_fail();")
        self.emit(f"{tc} = {ta} + {td} * {ts};")
        self.emit(f"if ({tk}sig * ({tc} - {tb}) > -{tk}tol)"
                  f" {tc} = {tb};")
        self.emit(f"{tn} = (long long){td} + 1;")
        self.depth -= 1
        self.emit("}")
        self.emit(f"for (long long {tk} = 0; {tk} < {tn};"
                  f" {tk}++) {{")
        self.depth += 1
        self.emit(f"{_c(var)} = !isfinite({tc}) ? NAN"
                  f" : 2.0 * (double){tk} < {td}"
                  f" ? {ta} + {ts} * (double){tk}"
                  f" : 2.0 * (double){tk} > {td}"
                  f" ? {tc} - {ts} * ({td} - (double){tk})"
                  f" : ({ta} + {tc}) / 2.0;")
        self.loop_depth += 1
        before = self.definite
        # The loop variable is assigned each iteration, so it is
        # definite in the body; nothing else assigned only in
        # the body is definite after the loop (it may be empty)
        # or at the body's top (first iteration). A variable
        # definite before stays definite: an empty range
        # preserves it (step 23).
        self.definite = set(before) | {var}
        self.block(body)
        self.definite = before
        if self._range_nonempty(rng):
            # A literal range with a positive colon count runs
            # at least once, and the loop variable is assigned
            # before the body (hence before any break in it),
            # so it is definite after the loop even if it was
            # not definite before (step 23's after-loop value).
            # Body assignments get no such credit: a break in a
            # branch may precede them on the only iteration.
            self.definite = set(before) | {var}
        self.loop_depth -= 1
        self.depth -= 1
        self.emit("}")
        self.depth -= 1
        self.emit("}")


def _indexed_assign_target(node):
    """Parser shape for a(i)=v, if any; probed in tests."""
    return node


def _rhs_is_array(value, array_names):
    """Syntactic array-producing right-hand side, given the array
    names known so far in source order (step 20). Approximate by
    design: the generator re-checks every assignment and falls
    back on any disagreement, so this only decides which names
    count as scalar-assigned for the shadowing check."""
    if not isinstance(value, tuple) or not value:
        return False
    kind = value[0]
    if kind == "matrix":
        return True
    if kind == "var":
        return value[1] in array_names
    if kind in ("transpose", "ctranspose"):
        return _rhs_is_array(value[1], array_names)
    if kind == "un":
        return _rhs_is_array(value[2], array_names)
    if kind == "bin":
        return (_rhs_is_array(value[2], array_names)
                or _rhs_is_array(value[3], array_names))
    if kind == "call":
        if value[1] in ("zeros", "ones", "eye"):
            return True
        if value[1] == "sum" and len(value[2]) == 2 and \
                value[2][1] != ("str", "all"):
            return True
        if value[1] == "size" and len(value[2]) == 1:
            return True
    return False


def _scope_names(stmts):
    """(scalar-assigned, called) names in one scope.

    Function-definition subtrees are a different scope and are
    skipped; an array assignment declares an array, whose a(i,j)
    calls are indexing, not shadowing. Statements are walked in
    source order so a copy or matrix operation can see the array
    names declared before it.
    """
    assigned, called, array_names = set(), set(), set()

    def collect_calls(node):
        if isinstance(node, tuple):
            if node and node[0] == "function":
                return
            if node and node[0] == "call" and isinstance(node[1], str):
                called.add(node[1])
            for part in node:
                collect_calls(part)
        elif isinstance(node, list):
            for part in node:
                collect_calls(part)

    def walk(stmts):
        for stmt in stmts:
            if not isinstance(stmt, tuple) or not stmt:
                continue
            kind = stmt[0]
            if kind == "function":
                continue
            collect_calls(stmt)
            if kind == "assign" and isinstance(stmt[1], str):
                if _rhs_is_array(stmt[2], array_names):
                    array_names.add(stmt[1])
                else:
                    assigned.add(stmt[1])
            elif kind == "for":
                if isinstance(stmt[1], str):
                    assigned.add(stmt[1])
                walk(stmt[3])
            elif kind == "while":
                walk(stmt[2])
            elif kind == "if":
                for _, body in stmt[1]:
                    walk(body)
                walk(stmt[2])

    walk(stmts)
    return assigned, called


def _check_scope(stmts):
    assigned, called = _scope_names(stmts)
    shadowed = assigned & called
    if shadowed:
        raise AotUnsupported(
            f"assigned name also called: {sorted(shadowed)[0]}")
    return assigned


def _definitely_assigned(stmts, assigned, output):
    """Assigned set after stmts, or None if control cannot fall
    through. Raises if a return is reached with output unassigned:
    the interpreter errors there, so the program must fall back."""
    assigned = set(assigned)
    for stmt in stmts:
        kind = stmt[0]
        if kind == "assign" and isinstance(stmt[1], str):
            # An array-valued output is rejected by the generator
            # (register_array); here every assignment counts, so a
            # scalar sum of a local vector is not lost.
            assigned.add(stmt[1])
        elif kind == "for":
            _definitely_assigned(stmt[3], assigned | {stmt[1]}, output)
        elif kind == "while":
            _definitely_assigned(stmt[2], assigned, output)
        elif kind == "if":
            ends = [_definitely_assigned(body, assigned, output)
                    for _, body in stmt[1]]
            ends.append(_definitely_assigned(stmt[2], assigned, output)
                        if stmt[2] else set(assigned))
            live = [e for e in ends if e is not None]
            if not live:
                return None
            assigned = set.intersection(*live) if len(live) > 1 else live[0]
        elif kind == "return":
            if output not in assigned:
                raise AotUnsupported("function output may be unassigned")
            return None
        elif kind in ("break", "continue"):
            return None
    return assigned


def _gen_function(name, params, outputs, body, all_functions):
    if len(outputs) != 1:
        raise AotUnsupported(f"user function {name}: {len(outputs)} outputs")
    output = outputs[0]
    for ident in list(params) + [output]:
        if not _IDENT.match(ident) or ident in (
                "varargin", "varargout", "nargin", "nargout"):
            raise AotUnsupported(f"user function {name}: {ident}")
    if len(set(params)) != len(params):
        raise AotUnsupported(f"user function {name}: duplicate parameter")
    stmts = _normalise(body)
    assigned = _check_scope(stmts) | set(params)
    end = _definitely_assigned(stmts, set(params), output)
    if end is not None and output not in end:
        raise AotUnsupported("function output may be unassigned")
    gen = _Gen(functions=all_functions, all_functions=all_functions,
               assigned=assigned, output=output, definite=params)
    for param in params:
        gen.declare(param)
    gen.block(stmts)
    locals_ = [n for n in gen.scalars if n not in params]
    decls = ("".join(f"    double {_c(n)} = 0.0;\n" for n in locals_)
             + gen.array_decls() + gen.temp_decls())
    signature = ", ".join(f"double {_c(p)}" for p in params) or "void"
    # Call-depth limit (step 26): the interpreter allows
    # RECURSION_LIMIT nested user calls and errors on the next;
    # the binary falls back at the same call so that error is
    # reproduced exactly, never a deeper silent success.
    entry = (f"    if (taraz_call_depth >= {RECURSION_LIMIT}) "
             "taraz_recursion_fail();\n"
             "    taraz_call_depth++;\n")
    text = (f"static double taraz_fn_{name}({signature}) {{\n"
            f"{entry}{decls}" + "\n".join(gen.lines) +
            f"\n    taraz_call_depth--;\n"
            f"    return {_c(output)};\n}}\n")
    return text, gen.used_functions


_C_HELPERS = """
/* Step 20 runtime shape checks: any mismatch exits 42 and
   run_aot falls back to the interpreter, which reproduces the
   exact MATLAB behaviour or error. Storage is column-major. */
static int taraz_standalone = 0;
static void taraz_fail(void) {
    if (taraz_standalone) {
        fprintf(stderr, "taraz: runtime shape error "
                        "(dimension mismatch or index out of range)\\n");
        exit(1);
    }
    exit(42);
}
/* Step 22 scalar domain checks: where MATLAB's result would be
   complex, the real subset must not guess NaN. Non-standalone
   exits 42 and the interpreter produces the complex value;
   standalone has no interpreter, so it reports and exits 1. */
static void taraz_domain_fail(void) {
    if (taraz_standalone) {
        fprintf(stderr, "taraz: complex result is outside the "
                        "standalone numeric subset\\n");
        exit(1);
    }
    exit(42);
}
/* Step 26 call-depth limit: MATLAB's default RecursionLimit,
   enforced by the interpreter as RECURSION_LIMIT nested user
   calls. Non-standalone exits 42 and the interpreter raises
   its exact recursion error; standalone reports and exits 1. */
static long taraz_call_depth = 0;
static void taraz_recursion_fail(void) {
    if (taraz_standalone) {
        fprintf(stderr, "taraz: maximum recursion limit of "
                        "__TARAZ_RECURSION_LIMIT__ reached\\n");
        exit(1);
    }
    exit(42);
}
static double taraz_sqrt(double x) {
    if (x < 0.0) taraz_domain_fail();
    return sqrt(x);
}
static double taraz_log(double x) {
    if (x < 0.0) taraz_domain_fail();
    return log(x);
}
static double taraz_log10(double x) {
    if (x < 0.0) taraz_domain_fail();
    return log10(x);
}
static double taraz_asin(double x) {
    if (fabs(x) > 1.0) taraz_domain_fail();
    return asin(x);
}
static double taraz_acos(double x) {
    if (fabs(x) > 1.0) taraz_domain_fail();
    return acos(x);
}
static double taraz_pow(double base, double exponent) {
    if (base < 0.0 && isfinite(exponent)
            && exponent != trunc(exponent))
        taraz_domain_fail();
    return pow(base, exponent);
}
static double taraz_mod(double x, double y) {
    if (y == 0.0) return x;  /* MATLAB convention */
    double r = fmod(x, y);
    if (r != 0.0 && ((r < 0.0) != (y < 0.0))) r += y;
    return r;
}
static double taraz_round(double x) {
    /* Interpreter rounds to the exact nearest integer, ties
       away (step 30), as C round does; only round(-0) differs:
       the interpreter gives +0, C round(-0) is -0 and
       1/round(-0) flipped sign. */
    if (x == 0.0) return 0.0;
    return round(x);
}
static double taraz_min(double a, double b) {
    /* Element-wise min omits NaN (step 28) and on a tie takes
       the first argument; C fmin(0,-0) returns -0 where the
       interpreter returns the first +0, flipping 1/min(0,-0). */
    if (isnan(a)) return b;
    if (isnan(b)) return a;
    return a <= b ? a : b;
}
static double taraz_max(double a, double b) {
    if (isnan(a)) return b;
    if (isnan(b)) return a;
    return a >= b ? a : b;
}
static double taraz_sign(double x) {
    if (isnan(x)) return x;  /* sign(NaN) is NaN, not 0 */
    return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0);
}
/* disp() rendering: the interpreter's short format (_format_number):
   NaN/Inf named, integral values as exact integers, else %.6g. */
static void taraz_print_num(double x) {
    if (isnan(x)) printf("NaN");
    else if (isinf(x)) printf(x > 0 ? "Inf" : "-Inf");
    else if (x == 0.0) printf("0");
    else if (x == trunc(x)) printf("%.0f", x);
    else printf("%.6g", x);
}
static void taraz_disp(double x) {
    taraz_print_num(x);
    printf("\\n");
}
static void taraz_disp_array(const double *a, long r, long c) {
    if (!a || r == 0 || c == 0) { printf("[]\\n"); return; }
    for (long i = 0; i < r; i++) {
        for (long j = 0; j < c; j++) {
            if (j) printf("  ");
            taraz_print_num(a[j * r + i]);
        }
        printf("\\n");
    }
}
static long taraz_dim(double x) {
    if (!(x >= 0.0) || x != floor(x) || x > 2147483647.0) taraz_fail();
    return (long)x;
}
static double *taraz_alloc(long r, long c) {
    if (r > 0 && c > 2147483647L / r) taraz_fail();
    long n = r * c;
    double *p = (double *)calloc(n ? (size_t)n : 1, sizeof(double));
    if (!p) taraz_fail();
    return p;
}
static void taraz_ensure(double **p, long *pr, long *pc, long r, long c) {
    if (*p && *pr == r && *pc == c) return;
    free(*p);
    *p = taraz_alloc(r, c);
    *pr = r;
    *pc = c;
}
static double *taraz_copy(const double *a, long r, long c) {
    if (!a) taraz_fail();
    double *p = taraz_alloc(r, c);
    memcpy(p, a, (size_t)(r * c) * sizeof(double));
    return p;
}
static long taraz_idx(double x, long n) {
    if (!(x >= 1.0) || x != floor(x) || x > (double)n) taraz_fail();
    return (long)x - 1;
}
static double taraz_at(const double *a, long r, long c, double i, double j) {
    if (!a) taraz_fail();
    return a[taraz_idx(j, c) * r + taraz_idx(i, r)];
}
static double taraz_at1(const double *a, long r, long c, double k) {
    if (!a) taraz_fail();
    return a[taraz_idx(k, r * c)];
}
static void taraz_set(double *a, long r, long c, double i, double j,
                      double v) {
    if (!a) taraz_fail();
    a[taraz_idx(j, c) * r + taraz_idx(i, r)] = v;
}
static void taraz_set1(double *a, long r, long c, double k, double v) {
    if (!a) taraz_fail();
    a[taraz_idx(k, r * c)] = v;
}
static double taraz_sum_all(const double *a, long r, long c) {
    if (!a) taraz_fail();
    /* Long-double accumulation, rounded once (step 27), in
       row-major logical order as the interpreter flattens. */
    long double s = 0.0L;
    for (long i = 0; i < r; i++)
        for (long j = 0; j < c; j++) s += (long double)a[j * r + i];
    return (double)s;
}
static double taraz_length(const double *a, long r, long c) {
    if (!a) taraz_fail();
    if (r == 0 || c == 0) return 0.0;
    return (double)(r > c ? r : c);
}
static double taraz_numel(const double *a, long r, long c) {
    if (!a) taraz_fail();
    return (double)(r * c);
}
static double taraz_size(const double *a, long r, long c, double dim) {
    if (!a || !(dim >= 1.0) || dim != floor(dim)) taraz_fail();
    if (dim == 1.0) return (double)r;
    if (dim == 2.0) return (double)c;
    return 1.0;
}
static double taraz_trace(const double *a, long r, long c) {
    if (!a || r != c) taraz_fail();
    long double s = 0.0L;  /* step 27, as taraz_sum_all */
    for (long k = 0; k < r; k++) s += (long double)a[k + k * r];
    return (double)s;
}
""".replace("__TARAZ_RECURSION_LIMIT__", str(RECURSION_LIMIT))

def transpile(src, result_var=None, standalone=False):
    """Taraz source (numeric subset) -> C source.

    With result_var, main prints it at full precision (the run_aot
    channel). Without it, main only runs the program, whose output
    is whatever disp() prints; standalone=True also turns runtime
    shape checks into a printed error with exit 1, since no
    interpreter waits behind the binary to fall back to.
    """
    # indexed assignment arrives as ('assign', ('call', name, [idx]), v)
    # in some parser shapes; normalise by rewriting before generation.
    stmts = _normalise(parse_source(src))
    all_functions = {}
    for stmt in stmts:
        if stmt[0] == "function":
            # ('function', name, params, outputs, body, line, ...)
            if stmt[1] in all_functions:
                raise AotUnsupported(f"duplicate function {stmt[1]}")
            if not _IDENT.match(stmt[1]):
                raise AotUnsupported(f"identifier {stmt[1]!r}")
            all_functions[stmt[1]] = (stmt[2], stmt[3], stmt[4])
    assigned = _check_scope(stmts)
    gen = _Gen(all_functions=all_functions, assigned=assigned)
    for stmt in stmts:
        if stmt[0] == "function":
            # Visible only from here on in the script, as in the
            # interpreter; bodies see all definitions (below).
            gen.functions[stmt[1]] = all_functions[stmt[1]]
        else:
            gen.stmt(stmt)
    if result_var is not None:
        if result_var in gen.arrays:
            raise AotUnsupported("result is an array")
        if result_var not in gen.definite:
            # Printing the C local would report its initial 0.0
            # for a result the interpreter never assigned
            # (step 24).
            raise AotUnsupported(
                f"result {result_var} not definitely assigned")
        gen.declare(result_var)
    # Generate only reachable user functions, transitively.
    fn_texts, queue, done = [], list(gen.used_functions), set()
    while queue:
        name = queue.pop()
        if name in done:
            continue
        done.add(name)
        params, outputs, body = all_functions[name]
        text, used = _gen_function(name, params, outputs, body,
                                   all_functions)
        fn_texts.append(text)
        queue.extend(used - done)
    prototypes = "".join(
        f"static double taraz_fn_{name}("
        + (", ".join("double" for _ in all_functions[name][0]) or "void")
        + ");\n" for name in sorted(done))
    decls = ("".join(f"    double {_c(name)} = 0.0;\n"
                      for name in gen.scalars)
             + gen.array_decls() + gen.temp_decls())
    body = "\n".join(gen.lines)
    return (
        "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n"
        "#include <math.h>\n"
        + _C_HELPERS
        + prototypes
        + "".join(fn_texts)
        + "int main(void) {\n"
        + ("    taraz_standalone = 1;\n" if standalone else "")
        + f"{decls}{body}\n"
        + (f"    printf(\"%.17g\\n\", {_c(result_var)});\n"
           if result_var is not None else "")
        + "    return 0;\n}\n"
    )


def transpile_program(src):
    """Taraz script (numeric subset) -> standalone C program."""
    return transpile(src, None, standalone=True)


def _normalise(stmts):
    out = []
    for stmt in stmts:
        if stmt[0] == "iassign":
            # ('iassign', name, [idx], value, line, semi)
            out.append(("index_assign", stmt[1], stmt[2], stmt[3]))
        elif stmt[0] == "assign" and isinstance(stmt[1], tuple) \
                and stmt[1][0] == "call":
            out.append(("index_assign", stmt[1][1], stmt[1][2], stmt[2]))
        elif stmt[0] == "for":
            out.append((stmt[0], stmt[1], stmt[2],
                        _normalise(stmt[3]), stmt[4]))
        elif stmt[0] == "while":
            out.append((stmt[0], stmt[1], _normalise(stmt[2]), stmt[3]))
        elif stmt[0] == "if":
            out.append((stmt[0],
                        [(c, _normalise(b)) for c, b in stmt[1]],
                        _normalise(stmt[2]), stmt[3]))
        else:
            out.append(stmt)
    return out


# index_assign support, added to _Gen without disturbing the class body
_orig_stmt = _Gen.stmt


def _stmt_with_index(self, node):
    if node[0] == "index_assign":
        _, name, idx, value = node
        if name not in self.arrays or len(idx) not in (1, 2):
            raise AotUnsupported(f"indexed assign to {name}")
        # The interpreter evaluates the value first, then the
        # subscripts left to right (step 25); C argument order
        # is unspecified and gcc reversed the subscripts.
        val = self._tmp()
        self.emit(f"double {val} = {self.expr(value)};")
        subs = []
        for sub in idx:
            tmp = self._tmp()
            self.emit(f"double {tmp} = {self.expr(sub)};")
            subs.append(tmp)
        if len(idx) == 1:
            self.emit(f"taraz_set1({_c(name)}, taraz_r_{name},"
                      f" taraz_c_{name}, {subs[0]}, {val});")
        else:
            self.emit(f"taraz_set({_c(name)}, taraz_r_{name},"
                      f" taraz_c_{name}, {subs[0]}, {subs[1]},"
                      f" {val});")
        return
    _orig_stmt(self, node)


_Gen.stmt = _stmt_with_index


_CACHE_FORMAT = "taraz-aot-cache-v1"
_CACHE_MAX_ENTRIES = 128
_CC_FLAGS = ("-O2", "-lm")
# ELF, Mach-O (32/64, both byte orders, fat), PE/COFF.
_BINARY_MAGICS = (b"\x7fELF", b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe",
                  b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe",
                  b"\xca\xfe\xba\xbe", b"MZ")


def _cc():
    return os.environ.get("CC", "cc")


def _compile_c(c_src, bin_path):
    c_path = bin_path + ".c"
    with open(c_path, "w") as fh:
        fh.write(c_src)
    proc = subprocess.run([_cc(), "-O2", "-o", bin_path, c_path, "-lm"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"cc failed: {proc.stderr.strip()}")
    return bin_path


def compile_binary(src, result_var, workdir=None):
    """Compile subset source to a native binary; return its path.

    Always compiles (the step-16 behaviour bench_aot.py measures).
    Raises AotUnsupported outside the subset, RuntimeError if cc fails.
    """
    c_src = transpile(src, result_var)
    workdir = workdir or tempfile.mkdtemp(prefix="taraz-aot-")
    return _compile_c(c_src, os.path.join(workdir, "prog"))


def build_standalone(src, out_path):
    """Compile a subset script to one native binary at out_path.

    The binary needs no Python (or Taraz) at run time; its output
    is the script's disp() output. Raises AotUnsupported outside
    the subset and RuntimeError if cc fails; either way an existing
    file at out_path is left untouched, because the build happens
    in a temp dir beside it and publishes with os.replace.
    Returns out_path.
    """
    c_src = transpile_program(src)
    out_path = os.path.abspath(out_path)
    parent = os.path.dirname(out_path)
    build_dir = tempfile.mkdtemp(prefix=".taraz-build-", dir=parent)
    try:
        built = _compile_c(c_src, os.path.join(build_dir, "prog"))
        os.chmod(built, 0o755)
        os.replace(built, out_path)
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)
    return out_path


def default_cache_dir():
    override = os.environ.get("TARAZ_AOT_CACHE_DIR")
    if override:
        return override
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = xdg if xdg else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "taraz", "aot")


def _cc_fingerprint(cc):
    """Compiler identity without running it: resolved path + stat.

    A compiler upgrade that replaces the binary changes size or
    mtime and so misses the cache; a wrapper script is fingerprinted
    by its own stat, which is the identity the caller chose.
    """
    resolved = shutil.which(cc) or cc
    try:
        st = os.stat(resolved)
        return f"{resolved}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return resolved


def cache_key(src, result_var, c_src=None):
    """Hash naming one compiled program; any input change misses."""
    if c_src is None:
        c_src = transpile(src, result_var)
    digest = hashlib.sha256()
    for field in (_CACHE_FORMAT, src, result_var, c_src,
                  _cc_fingerprint(_cc()), " ".join(_CC_FLAGS),
                  platform.system(), platform.machine()):
        digest.update(field.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _valid_binary(path):
    try:
        if os.path.getsize(path) == 0:
            return False
        if sys.platform != "win32" and not os.access(path, os.X_OK):
            return False
        with open(path, "rb") as fh:
            magic = fh.read(4)
    except OSError:
        return False
    return any(magic.startswith(m) for m in _BINARY_MAGICS)


def _cache_entries(cache_dir):
    try:
        names = os.listdir(cache_dir)
    except OSError:
        return []
    return [os.path.join(cache_dir, n) for n in names
            if n.startswith("prog-") and not n.endswith(".c")]


def _prune_cache(cache_dir, max_entries):
    entries = _cache_entries(cache_dir)
    if len(entries) <= max_entries:
        return
    entries.sort(key=lambda p: os.path.getmtime(p))
    for path in entries[:len(entries) - max_entries]:
        try:
            os.remove(path)
        except OSError:
            pass


def compile_cached(src, result_var, cache_dir=None,
                   max_entries=_CACHE_MAX_ENTRIES):
    """Compile once per program; return (binary_path, cache_hit).

    Raises AotUnsupported outside the subset (nothing is cached),
    RuntimeError if cc fails.
    """
    c_src = transpile(src, result_var)
    cache_dir = cache_dir or default_cache_dir()
    suffix = ".exe" if sys.platform == "win32" else ""
    bin_path = os.path.join(
        cache_dir, f"prog-{cache_key(src, result_var, c_src)}{suffix}")
    if _valid_binary(bin_path):
        try:
            os.utime(bin_path, None)  # LRU: a hit is a use
        except OSError:
            pass
        return bin_path, True
    if not os.path.isdir(cache_dir):
        os.makedirs(cache_dir, mode=0o700, exist_ok=True)
    build_dir = tempfile.mkdtemp(prefix=".build-", dir=cache_dir)
    try:
        built = _compile_c(c_src, os.path.join(build_dir, "prog"))
        os.chmod(built, 0o755)
        os.replace(built, bin_path)  # atomic: no partial entry, ever
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)
    _prune_cache(cache_dir, max_entries)
    return bin_path, False


def clear_cache(cache_dir=None):
    """Remove every cached binary; return how many were removed."""
    cache_dir = cache_dir or default_cache_dir()
    removed = 0
    for path in _cache_entries(cache_dir):
        try:
            os.remove(path)
            removed += 1
        except OSError:
            pass
    return removed


def run_binary(bin_path):
    proc = subprocess.run([bin_path], capture_output=True, text=True)
    if proc.returncode == 42:
        raise AotRuntimeFallback("runtime shape check")
    if proc.returncode != 0:
        raise RuntimeError(f"binary failed: {proc.stderr.strip()}")
    # disp() output precedes the result line, which main prints
    # last; forward the program's own output, parse only the tail.
    lines = proc.stdout.splitlines()
    for line in lines[:-1]:
        print(line)
    return float(lines[-1])


def _run_interpreter(src, result_var):
    interp = run_source(src)
    for line in interp.output:
        print(line)
    value = interp.env[result_var].ravel()[0]
    # A domain fallback (step 22) lands here precisely because
    # the MATLAB result is complex; return it as complex rather
    # than crashing on float().
    if getattr(value, "imag", 0) or type(value).__name__ == "complex128":
        return complex(value), "interpreter"
    return float(value), "interpreter"


def run_aot(src, result_var, cache_dir=None, use_cache=True):
    """Compiled if in subset, interpreter otherwise; same answer.

    Returns (value, path) where path is 'compiled' or 'interpreter'.
    With the cache on (default) the same program compiles only on
    its first run; a cached binary that fails to run is evicted,
    rebuilt once and run again, so a corrupt entry self-heals.
    """
    try:
        if use_cache:
            bin_path, hit = compile_cached(src, result_var, cache_dir)
        else:
            bin_path, hit = compile_binary(src, result_var), False
    except AotUnsupported:
        return _run_interpreter(src, result_var)
    try:
        return run_binary(bin_path), "compiled"
    except AotRuntimeFallback:
        return _run_interpreter(src, result_var)
    except (RuntimeError, OSError, ValueError):
        if not hit:
            raise
        try:
            os.remove(bin_path)
        except OSError:
            pass
        bin_path, _ = compile_cached(src, result_var, cache_dir)
        try:
            return run_binary(bin_path), "compiled"
        except AotRuntimeFallback:
            return _run_interpreter(src, result_var)
