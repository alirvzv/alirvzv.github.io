"""Phase 191 tests: polyshape area/perimeter/centroid/contains and
boolean intersect/union.  Hand-computed values throughout."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


# rectangle 2x1: area 2, perimeter 6, centroid (1, 0.5)
e = env("P = polyshape([0 2 2 0], [0 0 1 1]);"
        "a = P.Area; p = polyperimeter(P); c = polycentroid(P);"
        "n = P.NumRegions;")
assert e["a"][0, 0] == 2 and e["p"][0, 0] == 6 and e["n"][0, 0] == 1
assert np.allclose(e["c"], [[1, 0.5]])

# right triangle legs 3,4: area 6, perimeter 3+4+5=12, centroid (1, 4/3)
e = env("a = polyarea([0 3 0], [0 0 4]);"
        "P = polyshape([0 3 0], [0 0 4]); p = polyperimeter(P);"
        "c = polycentroid(P);")
assert e["a"][0, 0] == 6 and abs(e["p"][0, 0] - 12) < 1e-12
assert np.allclose(e["c"], [[1, 4 / 3]])

# clockwise input is normalised; closing vertex repeated is dropped
e = env("P = polyshape([0 0 2 2 0], [0 2 2 0 0]); a = P.Area;")
assert e["a"][0, 0] == 4

# concave L: 3x3 minus 2x2 notch = 5
e = env("P = polyshape([0 3 3 1 1 0], [0 0 1 1 3 3]); a = P.Area;"
        "tf = polycontains(P, [0.5 2 2], [2 2 0.5]);")
assert e["a"][0, 0] == 5
assert list(e["tf"][0]) == [True, False, True]

# two disjoint unit squares via NaN separator
e = env("P = polyshape([0 1 1 0 nan 3 4 4 3], [0 0 1 1 nan 0 0 1 1]);"
        "a = P.Area; n = P.NumRegions;")
assert e["a"][0, 0] == 2 and e["n"][0, 0] == 2

# intersect of [0,2]^2 and [1,3]^2 = unit square, area 1
e = env("A = polyshape([0 2 2 0],[0 0 2 2]);"
        "B = polyshape([1 3 3 1],[1 1 3 3]);"
        "I = polyintersect(A, B); a = I.Area; n = I.NumRegions;"
        "U = polyunion(A, B); ua = U.Area;")
assert abs(e["a"][0, 0] - 1) < 1e-9 and e["n"][0, 0] == 1
assert abs(e["ua"][0, 0] - 7) < 1e-9          # 4 + 4 - 1

# union sharing a full edge: [0,2]x[0,2] U [1,3]x[0,2] = 3x2 = 6
e = env("U = polyunion(polyshape([0 2 2 0],[0 0 2 2]),"
        "polyshape([1 3 3 1],[0 0 2 2])); a = U.Area; n = U.NumRegions;")
assert abs(e["a"][0, 0] - 6) < 1e-9 and e["n"][0, 0] == 1

# disjoint: intersect empty (area 0), union two regions
e = env("A = polyshape([0 1 1 0],[0 0 1 1]);"
        "B = polyshape([3 4 4 3],[0 0 1 1]);"
        "I = polyintersect(A, B); ia = I.Area;"
        "U = polyunion(A, B); ua = U.Area; un = U.NumRegions;")
assert e["ia"][0, 0] == 0 and abs(e["ua"][0, 0] - 2) < 1e-9
assert e["un"][0, 0] == 2

# containment: small inside big -> intersect = small, union = big
e = env("A = polyshape([0 4 4 0],[0 0 4 4]);"
        "B = polyshape([1 2 2 1],[1 1 2 2]);"
        "ia = polyintersect(A, B).Area; ua = polyunion(A, B).Area;")
assert abs(e["ia"][0, 0] - 1) < 1e-9 and abs(e["ua"][0, 0] - 16) < 1e-9

# frame with hole: big square minus inner square via intersect of the
# frame built as union of 4 bars is overkill; instead union of a ring
# of 4 rectangles leaves a 2x2 hole: area = 16 - 4 = 12, contains
# centre is false
e = env("B1 = polyshape([0 4 4 0],[0 0 1 1]);"
        "B2 = polyshape([0 4 4 0],[3 3 4 4]);"
        "B3 = polyshape([0 1 1 0],[1 1 3 3]);"
        "B4 = polyshape([3 4 4 3],[1 1 3 3]);"
        "U = polyunion(polyunion(B1, B2), polyunion(B3, B4));"
        "a = U.Area; tf = polycontains(U, [2 0.5], [2 2]);")
assert abs(e["a"][0, 0] - 12) < 1e-9
assert list(e["tf"][0]) == [False, True]

# triangle-triangle intersect: (0,0)(4,0)(0,4) & (0,0)(4,0)(4,4)
# overlap is polygon (0,0)(4,0)(2,2) area 4
e = env("I = polyintersect(polyshape([0 4 0],[0 0 4]),"
        "polyshape([0 4 4],[0 0 4])); a = I.Area;")
assert abs(e["a"][0, 0] - 4) < 1e-9

# errors: self-intersecting bowtie, too few vertices, wrong operand
errs = 0
for bad in ("P = polyshape([0 2 0 2], [0 0 2 2]);",
            "P = polyshape([0 1], [0 1]);",
            "P = polyunion(polyshape([0 1 0],[0 0 1]), [1 2 3]);",
            "a = polyarea([0 1 2], [0 1]);"):
    try:
        run_source(bad)
    except EvalError:
        errs += 1
assert errs == 4, errs

print("phase191 polyshape: all tests passed")
