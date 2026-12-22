"""Phase 195 tests: aggplan LP, hand-computed optima.
plan columns: [demand regular overtime inventory backlog workers
hire fire]."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


# level workforce: 1 worker makes 10/period, demand 10+10, wage 100
# -> keep the worker, produce 10+10, cost 200, no hire/fire/overtime
e = env("[plan, total, info] = aggplan([10 10], 'ProdPerWorker', 10,"
        "'InitialWorkers', 1, 'Wage', 100, 'HireCost', 500,"
        "'FireCost', 500, 'OvertimeCost', 5, 'MinWorkers', 1);")
assert abs(e["total"][0, 0] - 200) < 1e-6
assert np.allclose(e["plan"][:, 1], [10, 10])      # regular
assert np.allclose(e["plan"][:, 5], [1, 1])        # workers
assert np.allclose(e["plan"][:, 2], [0, 0])        # overtime
assert abs(e["info"].data[0][0]["WageCost"][0, 0] - 200) < 1e-6

# overtime cheaper than hiring: demand [10 15], 1 worker (cap 10,
# overtime cap 5).  Overtime 5 units at 2 = 10 extra; hiring half a
# worker costs 0.5*(hire 100 + wage 100) = 100.  Optimum: wage 200
# + overtime 10 = 210, workers stay 1.
e = env("[plan, total] = aggplan([10 15], 'ProdPerWorker', 10,"
        "'InitialWorkers', 1, 'Wage', 100, 'OvertimeCost', 2,"
        "'HireCost', 100, 'FireCost', 100, 'MinWorkers', 1,"
        "'HoldingCost', 100);")
assert abs(e["total"][0, 0] - 210) < 1e-6
assert np.allclose(e["plan"][:, 2], [0, 5])
assert np.allclose(e["plan"][:, 5], [1, 1])

# hiring cheaper than overtime: overtime unit 50 -> 5*50 = 250 vs
# hire 0.5 worker: hire 0.5*100 + wage extra 0.5*100 = 100.
# Total = wage (1 + 1.5)*100 + hire 50 = 300, no overtime.
e = env("[plan, total] = aggplan([10 15], 'ProdPerWorker', 10,"
        "'InitialWorkers', 1, 'Wage', 100, 'OvertimeCost', 50,"
        "'HireCost', 100, 'FireCost', 100, 'MinWorkers', 1,"
        "'HoldingCost', 100);")
assert abs(e["total"][0, 0] - 300) < 1e-6
assert np.allclose(e["plan"][:, 2], [0, 0], atol=1e-7)
assert np.allclose(e["plan"][:, 5], [1, 1.5])

# inventory smoothing: demand [0 20], holding 1/unit, wage 100,
# hire/fire 1000 (workforce fixed at 1 by cost), overtime forbidden
# (OvertimeFrac 0): produce 10 in period 1, hold 10 (cost 10),
# produce 10 in period 2.  Total = 200 wage + 10 holding = 210.
e = env("[plan, total] = aggplan([0 20], 'ProdPerWorker', 10,"
        "'OvertimeFrac', 0, 'InitialWorkers', 1, 'Wage', 100,"
        "'HireCost', 1000, 'FireCost', 1000, 'HoldingCost', 1);")
assert abs(e["total"][0, 0] - 210) < 1e-6
assert np.allclose(e["plan"][:, 1], [10, 10])
assert np.allclose(e["plan"][:, 3], [10, 0])       # inventory

# initial inventory covers demand: no production, fire the worker
# is not worth it if FireCost > wage saved... wage 0 here, so any
# plan costs 0; check demand met with zero production possible:
# with MaterialCost 3, producing costs, so use the stock.
e = env("[plan, total] = aggplan([10], 'ProdPerWorker', 10,"
        "'InitialInventory', 10, 'MaterialCost', 3);")
assert abs(e["total"][0, 0]) < 1e-9
assert np.allclose(e["plan"][0, 1:3], [0, 0])
assert np.allclose(e["plan"][0, 3], [0])

# backlog chosen when cheap: capacity 10 (1 worker, no overtime, no
# hiring via MaxWorkers 1), demand 15, backlog cost 1/unit vs
# material 100/unit -> produce 0?  No: producing a unit costs 100
# and saves backlog 1, so produce nothing, backlog 15, cost 15.
e = env("[plan, total, info] = aggplan([15], 'ProdPerWorker', 10,"
        "'OvertimeFrac', 0, 'InitialWorkers', 1, 'MaxWorkers', 1,"
        "'MaterialCost', 100, 'BacklogCost', 1);")
assert abs(e["total"][0, 0] - 15) < 1e-6
assert np.allclose(e["plan"][0, 4], [15])
assert abs(e["info"].data[0][0]["EndBacklog"][0, 0] - 15) < 1e-9

# per-period wage vector + FinalInventory: demand [10], must end
# with 5 in stock, material 2/unit, worker already there, wage 0:
# produce 15, cost 30.
e = env("[plan, total] = aggplan([10], 'ProdPerWorker', 20,"
        "'InitialWorkers', 1, 'MaterialCost', 2,"
        "'FinalInventory', 5);")
assert abs(e["total"][0, 0] - 30) < 1e-6
assert np.allclose(e["plan"][0, 1] + e["plan"][0, 2], [15])
assert np.allclose(e["plan"][0, 3], [5])

# infeasible: MaxWorkers 0, no stock, FinalInventory 5 unreachable
errs = 0
for bad in ("[p, t] = aggplan([10], 'MaxWorkers', 0,"
            "'FinalInventory', 5, 'BacklogCost', 1);",
            "[p, t] = aggplan([-5 10]);",
            "[p, t] = aggplan([10 10], 'Wage', [1 2 3]);",
            "[p, t] = aggplan([10], 'ProdPerWorker', 0);",
            "[p, t] = aggplan([10], 'Bogus', 1);"):
    try:
        run_source(bad)
    except EvalError:
        errs += 1
assert errs == 5, errs

print("phase195 aggplan: all tests passed")
