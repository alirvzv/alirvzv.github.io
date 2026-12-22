"""Phase 259 tests: schedpm LPT / SPT parallel machines."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# p = [7 6 5 4 3], m = 2, LPT order 7,6,5,4,3:
# 7->M1, 6->M2, 5->M2 (11), 4->M1 (11), 3->M1 (tie, first machine, 14).
# Makespan 14; lower bound max(7, 25/2) = 12.5.
src = ("[assign, loads, ms, schedule, info] = schedpm([7 6 5 4 3], 2, 'lpt');"
       "s1 = schedule{1}; lb = info.lowerBound;")
e = env(src)
assert e["assign"].tolist() == [[1.0, 2.0, 2.0, 1.0, 1.0]]
assert e["loads"].tolist() == [[14.0, 11.0]]
assert e["ms"].tolist() == [[14.0]]
assert e["s1"].tolist() == [[1.0, 4.0, 5.0]]
assert e["lb"].tolist() == [[12.5]]

# Same jobs, SPT order 3,4,5,6,7:
# 3->M1, 4->M2, 5->M1 (8), 6->M2 (10), 7->M1 (15). Makespan 15.
# Completions: job1 15, job2 10, job3 8, job4 4, job5 3 -> mean 8.
src = ("[assign, loads, ms, schedule, info] = schedpm([7 6 5 4 3], 2, 'spt');"
       "mc = info.meanCompletion;")
e = env(src)
assert e["assign"].tolist() == [[1.0, 2.0, 1.0, 2.0, 1.0]]
assert e["loads"].tolist() == [[15.0, 10.0]]
assert e["ms"].tolist() == [[15.0]]
assert abs(e["mc"].tolist()[0][0] - 8.0) < 1e-12

# Default rule is LPT; more machines than jobs leaves idle machines.
e = env("[assign, loads, ms] = schedpm([5 3], 3);")
assert e["assign"].tolist() == [[1.0, 2.0]]
assert e["loads"].tolist() == [[5.0, 3.0, 0.0]]
assert e["ms"].tolist() == [[5.0]]

# One machine: makespan is the sum under either rule.
for rule in ("lpt", "spt"):
    e = env(f"[assign, loads, ms] = schedpm([2 3 4], 1, '{rule}');")
    assert e["ms"].tolist() == [[9.0]], rule
    assert e["assign"].tolist() == [[1.0, 1.0, 1.0]], rule

# Errors: zero machines, non-positive processing time, unknown rule.
expect_error("schedpm([1 2], 0);")
expect_error("schedpm([1 0], 2);")
expect_error("schedpm([1 2], 2, 'fifo');")
expect_error("schedpm([1 2], 1.5);")

print("test_ext_phase259: OK")
