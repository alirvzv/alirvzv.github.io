#!/usr/bin/env python3
"""Phase 764 tests: shor. Known factorisations and periods.

Each case runs once and every field is read from that single run,
because the QPE state-vector simulation is the expensive part.
"""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    info = env["info"].data[0][0]
    f = env["f"]
    return (int(f[0, 0]), int(f[0, 1])), info


def field(info, name):
    v = info[name]
    return v if isinstance(v, str) else float(v[0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# 15 = 3*5; base 2 has period 4 (2^2=4, 2^4=16=1 mod 15) and
# gcd(2^2-1,15)=3, gcd(2^2+1,15)=5.
f, info = run("[f, info] = shor(15);")
assert f == (3, 5)
assert field(info, "base") == 2
assert field(info, "period") == 4
assert field(info, "countingQubits") == 8
assert field(info, "method") == "qpe"
# The used outcome carries probability 1/4 for period 4.
assert abs(field(info, "outcomeProb") - 0.25) < 1e-9
# 21 = 3*7; order of 2 mod 21 is 6.
f, info = run("[f, info] = shor(21);")
assert f == (3, 7)
assert field(info, "period") == 6
# 35 = 5*7; order of 2 mod 35 is 12.
f, info = run("[f, info] = shor(35);")
assert f == (5, 7)
assert field(info, "period") == 12
# 91 = 7*13; order of 2 mod 91 is 12 (2^6=64, gcd(63,91)=7).
f, info = run("[f, info] = shor(91);")
assert f == (7, 13)
assert field(info, "period") == 12
# Explicit base: 7 mod 15 also has period 4.
f, info = run("[f, info] = shor(15, 7);")
assert f == (3, 5)
assert field(info, "period") == 4
# gcd preprocessing: gcd(6,15) = 3.
f, info = run("[f, info] = shor(15, 6);")
assert f == (3, 5)
assert field(info, "method") == "gcd"
# Even and perfect-power preprocessing are labelled honestly.
f, info = run("[f, info] = shor(14);")
assert f == (2, 7)
assert field(info, "method") == "even"
f, info = run("[f, info] = shor(27);")
assert f == (3, 9)
assert field(info, "method") == "perfectpower"
# Base 14 = -1 mod 15: period 2 but a^(r/2) = -1, so it must fail.
expect_error("[f, info] = shor(15, 14);")
expect_error("[f, info] = shor(13);")
expect_error("[f, info] = shor(200);")
expect_error("[f, info] = shor(15, 1);")
expect_error("[f, info] = shor(15, 15);")
print("phase 764 shor: all tests passed")
