#!/usr/bin/env python3
"""Phase 190 tests: delaunay, voronoi, voronoin, convhull. Hand values."""
import numpy as np

from mr import run_source, EvalError

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAILED: {name}"
    PASS += 1
    print(f"ok {PASS}: {name}")


def err(name, src):
    try:
        run_source(src)
    except EvalError:
        check(name, True)
        return
    check(name, False)


SQ = "x = [0 1 1 0 0.5]; y = [0 0 1 1 0.5];"
# square + centre: 4 triangles, each using the centre point 5
it = run_source(SQ + "tri = delaunay(x, y);")
tri = it.env["tri"]
check("delaunay square+centre count", tri.shape == (4, 3)
      and np.all(np.any(tri == 5, axis=1)))
check("delaunay indices in range", tri.min() >= 1 and tri.max() <= 5)
# triangle areas sum to the square's area 1
P = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], float)
area = 0.0
for row in tri.astype(int) - 1:
    u, v = P[row[1]] - P[row[0]], P[row[2]] - P[row[0]]
    area += abs(u[0] * v[1] - u[1] * v[0]) / 2
check("delaunay areas tile the square", np.allclose(area, 1.0))
# matrix form agrees in count
it = run_source("tri = delaunay([0 0; 1 0; 1 1; 0 1; 0.5 0.5]);")
check("delaunay matrix form", it.env["tri"].shape == (4, 3))

# voronoi of square+centre: circumcentres of the 4 triangles are
# (0.5,0),(1,0.5),(0.5,1),(0,0.5); the 4 finite edges join them
it = run_source(SQ + "[vx, vy] = voronoi(x, y);")
vx, vy = it.env["vx"], it.env["vy"]
check("voronoi finite edges", vx.shape[0] == 2 and vx.shape[1] == 4)
verts = {(round(a, 9), round(b, 9))
         for a, b in zip(vx.ravel(), vy.ravel())}
check("voronoi circumcentre vertices",
      verts == {(0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)})

# voronoin: first vertex row Inf; centre cell has 4 finite vertices
it = run_source("[V, C] = voronoin([0 0; 1 0; 1 1; 0 1; 0.5 0.5]);")
V, C = it.env["V"], it.env["C"]
check("voronoin Inf first row", np.all(np.isinf(V[0]))
      and V.shape == (5, 2))
centre = C.data[4][0].ravel()
check("voronoin centre cell", len(centre) == 4 and np.all(centre > 1))
corner = C.data[0][0].ravel()
check("voronoin corner cell unbounded", 1 in corner)

# convhull of square+centre: the 4 corners, closed, area 1
it = run_source(SQ + "[k, av] = convhull(x, y);")
k = it.env["k"].ravel()
check("convhull corners closed", len(k) == 5 and k[0] == k[-1]
      and set(k.astype(int)) == {1, 2, 3, 4})
check("convhull area", np.allclose(it.env["av"], [[1.0]]))
# right triangle legs 3,4: area 6
it = run_source("[k, av] = convhull([0 3 0], [0 0 4]);")
check("convhull triangle area", np.allclose(it.env["av"], [[6.0]]))
# 3-D: unit cube corners -> volume 1
it = run_source("X = [0 0 0; 1 0 0; 0 1 0; 0 0 1; 1 1 0; 1 0 1;"
                " 0 1 1; 1 1 1]; [k, av] = convhull(X);")
check("convhull cube volume", np.allclose(it.env["av"], [[1.0]])
      and it.env["k"].shape[1] == 3)

err("delaunay collinear", "tri = delaunay([0 1 2], [0 1 2]);")
err("delaunay duplicate point",
     "tri = delaunay([0 1 0 0], [0 0 1 0]);")
err("convhull too few points", "[k, av] = convhull([0 1], [0 1]);")
err("voronoi length mismatch", "[vx, vy] = voronoi([0 1 2], [0 1]);")

print(f"phase 190: {PASS} checks passed")
