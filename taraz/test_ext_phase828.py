#!/usr/bin/env python3
"""Phase 828 tests: freightmode total logistics cost.
Hand-computed components."""
import math
import numpy as np
from mr import run_source, EvalError

def env(src):
    return run_source(src).env

def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Modes: truck [500, 0.05, 60, 4], rail [100, 0.02, 25, 12];
# distance 800, tons 20, value 5000, holding 0.25.
# Transport: truck 500+0.05*800*20=1300; rail 100+320=420.
# Transit hours: 13.3333 and 32. In-transit per mode:
# 20*5000*0.25*h/8760 = 25000*h/8760.
# Safety: 25000*1.65*sigma/8760.
e = env("[best,info]=freightmode([500 0.05 60 4;100 0.02 25 12],"
        "800,20,5000,0.25);")
info = e["info"].data[0][0]
assert np.allclose(info["transportCost"], [[1300, 420]])
assert np.allclose(info["transitHours"], [[800/60, 32]])
assert np.allclose(info["inTransitCost"],
                   [[25000*(800/60)/8760, 25000*32/8760]])
assert np.allclose(info["safetyCost"],
                   [[25000*1.65*4/8760, 25000*1.65*12/8760]])
total_truck = 1300 + 25000*(800/60)/8760 + 25000*1.65*4/8760
total_rail = 420 + 25000*32/8760 + 25000*1.65*12/8760
assert np.allclose(info["totalCost"], [[total_truck, total_rail]])
assert e["best"][0, 0] == (1 if total_truck < total_rail else 2)
assert math.isnan(info["shares"][0, 0])

# Very valuable cargo flips the winner to the fast mode:
# value 500000 -> holding costs x100, truck wins clearly.
e = env("[best,info]=freightmode([500 0.05 60 4;100 0.02 25 12],"
        "800,20,500000,0.25);")
assert e["best"][0, 0] == 1

# Worthless cargo: pure transport cost, rail wins.
e = env("[best,info]=freightmode([500 0.05 60 4;100 0.02 25 12],"
        "800,20,0,0.25);")
assert e["best"][0, 0] == 2
assert np.allclose(e["info"].data[0][0]["totalCost"],
                   [[1300, 420]])

# Logit shares sum to 1 and favour the cheaper mode.
e = env("[best,info]=freightmode([500 0.05 60;100 0.02 25],"
        "800,20,0,0.25,0.01);")
shares = e["info"].data[0][0]["shares"]
assert abs(float(np.sum(shares)) - 1.0) < 1e-12
assert shares[0, 1] > shares[0, 0]

expect_error("freightmode([500 0.05 0],800,20,5000,0.25);")  # speed
expect_error("freightmode([500 0.05],800,20,5000,0.25);")    # cols
expect_error("freightmode([500 0.05 60],0,20,5000,0.25);")   # dist
print("phase828 ok")
