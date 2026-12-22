"""Phase 192 tests: centrality + conncomp, hand-computed values."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


# path 1-2-3: degree [1 2 1]; betweenness middle = 1, ends 0;
# closeness middle: reach 2, dist sum 2 -> 1; end: 2/(1+2)=2/3
e = env("A = [0 1 0; 1 0 1; 0 1 0];"
        "d = centrality(A, 'degree');"
        "b = centrality(A, 'betweenness');"
        "c = centrality(A, 'closeness');")
assert np.allclose(e["d"].ravel(), [1, 2, 1])
assert np.allclose(e["b"].ravel(), [0, 1, 0])
assert np.allclose(e["c"].ravel(), [2 / 3, 1, 2 / 3])

# star with centre 1, leaves 2..5: centre betweenness 1, closeness 1;
# leaf closeness = 4/(1+2+2+2) = 4/7
e = env("A = [0 1 1 1 1; 1 0 0 0 0; 1 0 0 0 0; 1 0 0 0 0; 1 0 0 0 0];"
        "b = centrality(A, 'betweenness'); c = centrality(A, 'closeness');"
        "d = centrality(A, 'degree');")
assert np.allclose(e["b"].ravel(), [1, 0, 0, 0, 0])
assert abs(e["c"][0, 0] - 1) < 1e-12
assert abs(e["c"][1, 0] - 4 / 7) < 1e-12
assert np.allclose(e["d"].ravel(), [4, 1, 1, 1, 1])

# eigenvector of path-3: proportional to [1 sqrt2 1] -> /2
e = env("v = centrality([0 1 0; 1 0 1; 0 1 0], 'eigenvector');")
assert np.allclose(e["v"].ravel(), [0.5, np.sqrt(2) / 2, 0.5],
                   atol=1e-9)

# pagerank sums to 1; symmetric path ends equal, middle largest;
# two-node mutual link: 0.5 each
e = env("p = centrality([0 1 0; 1 0 1; 0 1 0], 'pagerank');"
        "q = centrality([0 1; 1 0], 'pagerank');")
assert abs(e["p"].sum() - 1) < 1e-12
assert abs(e["p"][0, 0] - e["p"][2, 0]) < 1e-12
assert e["p"][1, 0] > e["p"][0, 0]
assert np.allclose(e["q"].ravel(), [0.5, 0.5], atol=1e-12)

# directed 1->2->3: degree in+out [1 2 1]; outcloseness of 1:
# reach 2 dist 1+2 -> (2/2)*(2/3)=2/3; node 3 reaches none -> 0;
# incloseness reversed
e = env("A = [0 1 0; 0 0 1; 0 0 0];"
        "d = centrality(A, 'degree', 'Directed', true);"
        "co = centrality(A, 'outcloseness', 'Directed', true);"
        "ci = centrality(A, 'incloseness', 'Directed', true);"
        "b = centrality(A, 'betweenness', 'Directed', true);")
assert np.allclose(e["d"].ravel(), [1, 2, 1])
assert np.allclose(e["co"].ravel(), [2 / 3, 0.5, 0])
assert np.allclose(e["ci"].ravel(), [0, 0.5, 2 / 3])
assert np.allclose(e["b"].ravel(), [0, 0.5, 0])

# weighted closeness: triangle weights 1,1,10: direct 1-3 edge is
# longer than via 2, so distances from 1 are 1 and 2 -> closeness 2/3
e = env("A = [0 1 10; 1 0 1; 10 1 0];"
        "c = centrality(A, 'closeness');"
        "u = centrality(A, 'closeness', 'Weights', false);")
assert abs(e["c"][0, 0] - 2 / 3) < 1e-12
assert abs(e["u"][0, 0] - 1) < 1e-12

# disconnected closeness (Wasserman-Faust): node1 reaches 1 of 3
# others at distance 1 -> (1/3)*(1/1) = 1/3; isolated node 4 -> 0
e = env("A = [0 1 0 0; 1 0 0 0; 0 0 0 0; 0 0 0 0];"
        "c = centrality(A, 'closeness');")
assert np.allclose(e["c"].ravel(), [1 / 3, 1 / 3, 0, 0])

# conncomp weak: {1,2} {3,4} {5}
e = env("A = [0 1 0 0 0; 0 0 0 0 0; 0 0 0 1 0; 0 0 0 0 0;"
        "     0 0 0 0 0];"
        "[bins, sizes] = conncomp(A);")
assert list(e["bins"][0]) == [1, 1, 2, 2, 3]
assert list(e["sizes"][0]) == [2, 2, 1]

# strong: 1->2->3->1 cycle, 3->4: {1,2,3} {4}; weak: one component
e = env("A = [0 1 0 0; 0 0 1 0; 1 0 0 1; 0 0 0 0];"
        "[bs, ss] = conncomp(A, 'Type', 'strong');"
        "[bw, sw] = conncomp(A);")
assert list(e["bs"][0]) == [1, 1, 1, 2] and list(e["ss"][0]) == [3, 1]
assert list(e["bw"][0]) == [1, 1, 1, 1] and list(e["sw"][0]) == [4]

# single node
e = env("[bins, sizes] = conncomp(0); d = centrality(0, 'degree');")
assert list(e["bins"][0]) == [1] and e["d"][0, 0] == 0

errs = 0
for bad in ("c = centrality([0 1; 1 0], 'bogus');",
            "c = centrality([0 1 0; 1 0 1], 'degree');",
            "c = centrality([0 -1; -1 0], 'degree');",
            "[b, s] = conncomp([0 1; 0 0], 'Type', 'sideways');",
            "c = centrality(zeros(3), 'eigenvector');"):
    try:
        run_source(bad)
    except EvalError:
        errs += 1
assert errs == 5, errs

print("phase192 centrality/conncomp: all tests passed")
