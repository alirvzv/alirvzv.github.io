#!/usr/bin/env python3
"""Phase 360 tests: fitnet (MLP, backprop, early stopping)."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Quadratic y = x^2 on a grid: MLP must fit well inside the range.
rng = np.random.default_rng(5)
x = np.linspace(-2, 2, 60)
y = x ** 2 + rng.normal(0, 0.01, 60)
rows = "; ".join(f"{v:.4f}" for v in x)
yrows = "; ".join(f"{v:.4f}" for v in y)
src = (f"net = fitnet([{rows}], [{yrows}], [12], 'Epochs', 600, "
       "'Seed', 2); ")
pred = val(src + "x = predictNet(net, [-1;0;1;1.5]);", "x").ravel()
assert np.allclose(pred, [1, 0, 1, 2.25], atol=0.15), pred
assert num(src + "x = net.TrainingMSE;") < 0.05
assert num(src + "x = net.BestEpoch;") <= \
    num(src + "x = net.EpochsRun;")
assert np.isfinite(num(src + "x = net.ValidationMSE;"))
loss = val(src + "x = net.LossHistory;", "x").ravel()
assert loss[-1] < loss[0]
# Seed reproducibility: identical predictions.
pred2 = val(src + "x = predictNet(net, [-1;0;1;1.5]);", "x").ravel()
assert np.array_equal(pred, pred2)
# Linear target with relu + sgd.
src2 = ("net = fitnet([0 0;1 0;0 1;1 1;2 1;1 2;2 2;3 1;1 3;3 3], "
        "[1;3;-2;0;2;-4;-2;4;-6;-4], [6], 'Activation', 'relu', "
        "'TrainFcn', 'sgd', 'Epochs', 800, 'Seed', 0, "
        "'ValidationFraction', 0); ")
# y = 2*x1 - 3*x2 + 1 exactly.
assert abs(num(src2 + "x = predictNet(net, [2 0]);") - 5) < 0.5
# Two hidden layers, sigmoid.
src3 = (f"net = fitnet([{rows}], [{yrows}], [8 4], "
        "'Activation', 'sigmoid', 'Epochs', 400, 'Seed', 1, "
        "'ValidationFraction', 0); ")
assert num(src3 + "x = net.TrainingMSE;") < 0.5
expect_error("net = fitnet([1;2;3], [1;2;3], [0]);")
expect_error("net = fitnet([1;2;3], [1;2;3], [4], "
             "'Activation', 'gelu');")
expect_error("net = fitnet([1;2;3], [1;2], [4]);")
expect_error(src + "yhat = predictNet(net, [1 2; 3 4]);")
print("phase 360 fitnet: all tests passed")
