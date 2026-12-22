#!/usr/bin/env python3
"""Phase 706 tests: pointcloud. Hand-computed voxel centroids."""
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

# 5x5 grid on z=0, spacing 0.5, voxel 1: voxel columns hold
# {0,0.5},{1,1.5},{2} with centroids 0.25, 1.25, 2, so 9 points
# remain and the centroid x is (0.25+1.25+2)/3 = 1.16666...
src = ("[X, Y] = meshgrid(0:0.5:2, 0:0.5:2); "
       "P = [X(:), Y(:), zeros(numel(X),1)]; "
       "[Q, normals, info] = pointcloud(P, 'Voxel', 1); ")
assert num(src + "x = info.inputCount;") == 25
assert num(src + "x = info.outputCount;") == 9
assert abs(num(src + "x = info.centroid(1);") - 3.5 / 3.0) < 1e-9
assert abs(num(src + "x = info.centroid(3);")) < 1e-12
# Planar cloud viewed from above: every normal is +z.
assert abs(num(src + "x = min(normals(:,3));") - 1) < 1e-6
assert num(src + "x = max(abs(normals(:,1)));") < 1e-6
# A far outlier is removed by the statistical filter.
src2 = ("[X, Y] = meshgrid(0:0.5:2, 0:0.5:2); "
        "P = [X(:), Y(:), zeros(numel(X),1); 100 100 100]; "
        "[Q, normals, info] = pointcloud(P); ")
assert num(src2 + "x = info.removedOutliers;") >= 1
assert num(src2 + "x = info.boundsMax(1);") <= 2
expect_error("pointcloud([1 2; 3 4]);")
expect_error("pointcloud([0 0 0; 1 0 0], 'Voxel', -1);")
expect_error("pointcloud([0 0 0; 1 0 0], 'Neighbors', 2);")
print("phase 706 pointcloud: all tests passed")
