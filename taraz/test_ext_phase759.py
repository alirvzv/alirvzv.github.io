#!/usr/bin/env python3
"""Phase 759 tests: lsm. Final contents computed by hand."""
import math

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# memtable 2: put a,b flush; put c,a=9 flush -> compaction (fanout 2)
# merges to {a:9,b:2,c:3}; get a -> 9; del b; get b -> not found.
src = ("out = lsm({'put:a:1','put:b:2','put:c:3','put:a:9',"
       "'get:a','del:b','get:b'}, 2, 2); ")
assert val(src + "x = out.keys{1};") == "a"
assert val(src + "x = out.keys{2};") == "c"
assert list(val(src + "x = out.values;")[0]) == [9, 3]
gets = list(val(src + "x = out.getResults;")[0])
assert gets[0] == 9 and math.isnan(gets[1])
assert list(val(src + "x = out.getFound;")[0]) == [True, False]
assert val(src + "x = out.userWrites;")[0, 0] == 5
assert val(src + "x = out.flushes;")[0, 0] >= 2
assert val(src + "x = out.compactions;")[0, 0] >= 1
# Write amplification at least 1 (every write reaches disk once).
assert val(src + "x = out.writeAmplification;")[0, 0] >= 1
# Overwrite before flush: only newest value survives.
src2 = "out = lsm({'put:x:1','put:x:2','put:x:3','get:x'}, 10, 2); "
assert list(val(src2 + "x = out.values;")[0]) == [3]
assert list(val(src2 + "x = out.getResults;")[0]) == [3]
# Delete of a flushed key: tombstone hides it immediately and the
# final contents exclude it after compaction drops the tombstone.
src3 = ("out = lsm({'put:a:1','put:b:2','del:a','put:c:3',"
        "'get:a','put:d:4','put:e:5'}, 2, 2); ")
assert list(val(src3 + "x = out.getFound;")[0]) == [False]
keys3 = run_source(src3).env["out"].data[0][0]["keys"].data[0]
assert "a" not in keys3 and set(keys3) == {"b", "c", "d", "e"}
# Reference check against a plain dict on a generated workload.
ops = []
ref = {}
for i in range(60):
    k = f"k{i % 17}"
    if i % 5 == 4:
        ops.append(f"'del:{k}'")
        ref.pop(k, None)
    else:
        ops.append(f"'put:{k}:{i}'")
        ref[k] = float(i)
src4 = f"out = lsm({{{','.join(ops)}}}, 4, 3); "
env = run_source(src4).env["out"].data[0][0]
got_keys = env["keys"].data[0]
got_vals = list(env["values"][0])
assert got_keys == sorted(ref)
assert got_vals == [ref[k] for k in sorted(ref)]
expect_error("out = lsm({'put:a'}, 2, 2);")
expect_error("out = lsm({'scan:a'}, 2, 2);")
expect_error("out = lsm({'put:a:xyz'}, 2, 2);")
print("phase 759 lsm: all tests passed")
