"""Phase 252 tests: setcover greedy weighted set cover with LP bound."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Three 2-element sets over 3 elements, cost 2 each: greedy takes set 1
# (covers 1,2), then set 2 (covers 3); total 4. LP optimum is x=1/2 each
# -> lower bound 3, ratio 4/3, guarantee H(2)=1.5.
src = ("[chosen, total, info] = setcover([1 1 0; 1 0 1; 0 1 1], [2 2 2]);"
       "lb = info.lowerBound; ratio = info.ratio; g = info.guarantee;")
e = env(src)
assert e["chosen"].tolist() == [[1.0, 2.0]]
assert e["total"].tolist() == [[4.0]]
assert abs(e["lb"].tolist()[0][0] - 3.0) < 1e-9
assert abs(e["ratio"].tolist()[0][0] - 4.0 / 3.0) < 1e-9
assert abs(e["g"].tolist()[0][0] - 1.5) < 1e-12

# Weighted choice: set 1 covers {1,2} for 10, sets 2,3 cover one each for
# 3: cost-per-element 5 vs 3, so greedy picks 2 then 3, total 6 (optimal).
src = "[chosen, total] = setcover([1 1 0; 1 0 1], [10 3 3]);"
e = env(src)
assert e["chosen"].tolist() == [[2.0, 3.0]]
assert e["total"].tolist() == [[6.0]]

# Default unit costs; one set covers everything.
src = "[chosen, total, info] = setcover([1 0; 1 1; 1 0]); cov = info.covered;"
e = env(src)
assert e["chosen"].tolist() == [[1.0]]
assert e["total"].tolist() == [[1.0]]
assert e["cov"].tolist() == [[3.0]]

# Errors: uncoverable element, non-binary A, non-positive cost.
expect_error("setcover([1 0; 0 0]);")
expect_error("setcover([1 2; 0 1]);")
expect_error("setcover([1 0; 0 1], [1 0]);")
expect_error("setcover([1 0; 0 1], [1]);")

print("test_ext_phase252: OK")
