"""Phase 260 tests: projectcrash LP crashing with cost slopes."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Activities 1 (4) and 2 (3) both precede 3 (2): normal makespan 6.
# Target 5: shorten path 1-3 by 1; cheapest is activity 1 (slope 10)
# vs activity 3 (slope 100) -> total 10, durations [3 3 2].
PRED = "[0 0 1; 0 0 1; 0 0 0]"
src = (f"[tbl, total, ms, info] = projectcrash([4 3 2], {PRED}, "
       "[2 2 1], [10 5 100], 5);"
       "nms = info.normalMakespan; mms = info.minMakespan;"
       "crit = info.critical;")
e = env(src)
assert abs(e["total"].tolist()[0][0] - 10.0) < 1e-9
assert abs(e["ms"].tolist()[0][0] - 5.0) < 1e-9
assert e["nms"].tolist() == [[6.0]]
assert e["mms"].tolist() == [[3.0]]
tbl = e["tbl"].tolist()
assert [row[3] for row in tbl] == [3.0, 3.0, 2.0]      # durations
assert [row[4] for row in tbl] == [1.0, 0.0, 0.0]      # reductions
assert tbl[2][1] == 3.0 and tbl[2][2] == 5.0            # act 3 start/finish
# Both paths are tight at 5, so every activity is critical.
assert e["crit"].tolist() == [[1.0, 2.0, 3.0]]

# Target 4: path 1-3 must lose 2, path 2-3 must lose 1. Cheapest:
# crash 1 by 2 (20) and 2 by 1 (5) -> 25, beating any use of slope 100.
src = (f"[tbl, total, ms] = projectcrash([4 3 2], {PRED}, "
       "[2 2 1], [10 5 100], 4);")
e = env(src)
assert abs(e["total"].tolist()[0][0] - 25.0) < 1e-9
assert abs(e["ms"].tolist()[0][0] - 4.0) < 1e-9

# No target: crash to the minimum makespan 3 (paths 2+1 and 2+1).
# Need 1-3 to lose 3: crash 1 by 2 (20) and 3 by 1 (100); 2-3 then
# already fits (3+1=4 > 3, so crash 2 by 1 too: 5). Total 125.
src = (f"[tbl, total, ms] = projectcrash([4 3 2], {PRED}, "
       "[2 2 1], [10 5 100]);")
e = env(src)
assert abs(e["ms"].tolist()[0][0] - 3.0) < 1e-9
assert abs(e["total"].tolist()[0][0] - 125.0) < 1e-9

# Target beyond the normal makespan: no crashing, zero cost.
src = (f"[tbl, total, ms] = projectcrash([4 3 2], {PRED}, "
       "[2 2 1], [10 5 100], 10);")
e = env(src)
assert abs(e["total"].tolist()[0][0]) < 1e-9
assert abs(e["ms"].tolist()[0][0] - 6.0) < 1e-9

# No precedence ([]): makespan is the longest activity; target 3 with
# durations [5 2], min [1 1], slopes [4 100] -> crash act 1 by 2, cost 8.
src = "[tbl, total, ms] = projectcrash([5 2], [], [1 1], [4 100], 3);"
e = env(src)
assert abs(e["total"].tolist()[0][0] - 8.0) < 1e-9
assert abs(e["ms"].tolist()[0][0] - 3.0) < 1e-9

# Errors: unreachable target, minDur > dur, precedence cycle, bad slope.
expect_error(f"projectcrash([4 3 2], {PRED}, [2 2 1], [10 5 100], 2);")
expect_error("projectcrash([2 3], [], [5 1], [1 1], 2);")
expect_error("projectcrash([2 3], [0 1; 1 0], [1 1], [1 1], 2);")
expect_error("projectcrash([2 3], [], [1 1], [1 -1], 2);")

print("test_ext_phase260: OK")
