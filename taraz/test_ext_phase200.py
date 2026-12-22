"""Phase 200 tests: prioqueue simulation vs Cobham/Erlang-C theory.
Fixed seeds; tolerances are Monte-Carlo sized (theory itself is
asserted exactly)."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


# single class M/M/1 lambda .8 mu 1: theory Wq = rho/(mu(1-rho)) = 4,
# system 5, utilization .8
e = env("[tbl, info] = prioqueue(0.8, 1, 1, 'Arrivals', 40000,"
        "'Seed', 3);")
d = e["info"].data[0][0]
assert abs(d["TheoryWait"][0, 0] - 4) < 1e-12
assert abs(d["TheorySystem"][0, 0] - 5) < 1e-12
assert abs(e["tbl"][0, 3] - 4) < 0.6           # simulated mean wait
assert abs(e["tbl"][0, 4] - 5) < 0.6
assert abs(d["Utilization"][0, 0] - 0.8) < 0.03
assert e["tbl"][0, 7] == 40000                 # all served

# two classes nonpreemptive, lambda [.3 .4], mu 1: sigma = [.3 .7],
# W0 = .7; Wq1 = .7/(1*.7) = 1; Wq2 = .7/(.7*.3) = 10/3
e = env("[tbl, info] = prioqueue([0.3 0.4], 1, 1,"
        "'Arrivals', 60000, 'Seed', 5);")
d = e["info"].data[0][0]
assert np.allclose(d["TheoryWait"].ravel(), [1, 10 / 3], atol=1e-12)
assert abs(e["tbl"][0, 3] - 1) < 0.25
assert abs(e["tbl"][1, 3] - 10 / 3) < 0.7
assert e["tbl"][0, 3] < e["tbl"][1, 3]         # priority works
# Little: mean queue class2 = lambda2 * Wq2 ~ .4*10/3
assert abs(e["tbl"][1, 5] - 0.4 * e["tbl"][1, 3]) < 1e-9

# preemptive: class 1 wait drops vs nonpreemptive theory:
# resp1 = 1/(1-0) + .3/((1)(.7)) = 1 + 3/7 -> wait 3/7 ~ .4286
e = env("[tbl, info] = prioqueue([0.3 0.4], 1, 1,"
        "'Arrivals', 60000, 'Seed', 5, 'Preemptive', true);")
d = e["info"].data[0][0]
assert abs(d["TheoryWait"][0, 0] - 3 / 7) < 1e-12
assert abs(e["tbl"][0, 3] - 3 / 7) < 0.15
assert e["tbl"][0, 3] < 1.0                    # beats nonpreemptive
assert bool(d["Preemptive"][0, 0])

# M/M/2 single class lambda 1.6 mu 1: Erlang C: a=1.6,
# P(wait) = [a^2/2 * 2/(2-a)] / [1 + a + a^2/2*2/(2-a)]
#         = [1.28*5] / [2.6 + 6.4] = 6.4/9; Wq = P/(2-1.6) = 16/9
e = env("[tbl, info] = prioqueue(1.6, 1, 2, 'Arrivals', 60000,"
        "'Seed', 11);")
d = e["info"].data[0][0]
assert abs(d["TheoryWait"][0, 0] - 16 / 9) < 1e-9
assert abs(e["tbl"][0, 3] - 16 / 9) < 0.35
assert abs(d["Utilization"][0, 0] - 0.8) < 0.03

# deterministic under seed; different seed differs
src = ("[tbl, info] = prioqueue([0.3 0.4], 1, 1, 'Arrivals', 5000,"
       "'Seed', 42);")
e1, e2 = env(src), env(src)
assert np.allclose(e1["tbl"], e2["tbl"])
e3 = env(src.replace("42", "43"))
assert not np.allclose(e1["tbl"][:, 3], e3["tbl"][:, 3])

# per-class mu: fast high priority class waits less
e = env("[tbl, info] = prioqueue([0.5 0.5], [2 1], 1,"
        "'Arrivals', 40000, 'Seed', 2);")
assert e["tbl"][0, 3] < e["tbl"][1, 3]
assert abs(e["tbl"][0, 2] - 0.25) < 1e-12       # rho1 = .5/2
assert abs(e["tbl"][1, 2] - 0.5) < 1e-12

errs = 0
for bad in ("[t, i] = prioqueue([0.6 0.6], 1, 1);",      # unstable
            "[t, i] = prioqueue([0.3 0.4], 1, 2,"
            "'Preemptive', true);",
            "[t, i] = prioqueue([-0.5], 1, 1);",
            "[t, i] = prioqueue([0.3 0.4], [1 1 1], 1);",
            "[t, i] = prioqueue(0.5, 1, 1, 'Arrivals', 10);"):
    try:
        run_source(bad)
    except EvalError:
        errs += 1
assert errs == 5, errs

print("phase200 prioqueue: all tests passed")
