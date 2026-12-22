#!/usr/bin/env python3
"""Phase 187 tests: hmmviterbi, hmmdecode, hmmtrain. Hand values."""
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


MODEL = "trans = [0.9 0.1; 0.1 0.9]; emis = [0.9 0.1; 0.1 0.9];"
it = run_source(MODEL + "states = hmmviterbi([1 1 2 2], trans, emis);")
check("viterbi path", np.allclose(it.env["states"], [[1, 1, 2, 2]]))
# single blip is smoothed over: [1 1 2 1 1] stays in state 1
it = run_source(MODEL + "states = hmmviterbi([1 1 2 1 1], trans, emis);")
check("viterbi smooths blip", np.allclose(it.env["states"], [[1, 1, 1, 1, 1]]))

it = run_source(MODEL + "[ps, ll] = hmmdecode([1 1 2 2], trans, emis);")
ps = it.env["ps"]
check("decode shape and column sums", ps.shape == (2, 4)
      and np.allclose(ps.sum(axis=0), 1))
check("decode argmax matches viterbi",
      list(np.argmax(ps, axis=0) + 1) == [1, 1, 2, 2])
# loglik by brute force over all 16 paths (uniform pi)
trans = np.array([[0.9, 0.1], [0.1, 0.9]])
emis = trans.copy()
seq = [0, 0, 1, 1]
total = 0.0
for mask in range(16):
    path = [(mask >> t) & 1 for t in range(4)]
    pr = 0.5 * emis[path[0], seq[0]]
    for t in range(1, 4):
        pr *= trans[path[t - 1], path[t]] * emis[path[t], seq[t]]
    total += pr
check("decode loglik brute force",
      np.allclose(it.env["ll"], [[np.log(total)]]))

# Baum-Welch on a simulated sequence from a sticky 2-state model
rng = np.random.default_rng(3)
T = 600
state = 0
seq = []
for _ in range(T):
    seq.append(1 + (rng.random() > (0.95 if state == 0 else 0.05)))
    if rng.random() < 0.05:
        state = 1 - state
lit = "[" + " ".join(map(str, seq)) + "]"
it = run_source(
    f"seq = {lit};"
    "[ps, ll0] = hmmdecode(seq, [0.8 0.2; 0.2 0.8], [0.7 0.3; 0.3 0.7]);"
    "[trans, emis, ll] = hmmtrain(seq, [0.8 0.2; 0.2 0.8],"
    " [0.7 0.3; 0.3 0.7]);")
check("baum-welch improves loglik", it.env["ll"][0, 0] > it.env["ll0"][0, 0])
tr, em = it.env["trans"], it.env["emis"]
check("baum-welch rows stochastic",
      np.allclose(tr.sum(axis=1), 1) and np.allclose(em.sum(axis=1), 1))
check("baum-welch recovers stickiness",
      tr[0, 0] > 0.85 and tr[1, 1] > 0.85
      and em[0, 0] > 0.8 and em[1, 1] > 0.8)

# cell of sequences
it = run_source("[trans, emis, ll] = hmmtrain({[1 1 1 2 2], [2 2 1 1 1]},"
                " [0.8 0.2; 0.2 0.8], [0.7 0.3; 0.3 0.7]);")
check("baum-welch cell input", np.allclose(it.env["trans"].sum(axis=1), 1))

err("viterbi symbol out of range",
    "s = hmmviterbi([1 3], [0.9 0.1; 0.1 0.9], [0.9 0.1; 0.1 0.9]);")
err("decode non-stochastic trans",
    "[ps, ll] = hmmdecode([1 2], [0.9 0.2; 0.1 0.9], [0.9 0.1; 0.1 0.9]);")
err("train zero-probability start",
    "[t, e, ll] = hmmtrain([1 2], [1 0; 0 1], [1 0; 1 0]);")
err("viterbi impossible sequence",
    "s = hmmviterbi([2], [0.9 0.1; 0.1 0.9], [1 0; 1 0]);")

print(f"phase 187: {PASS} checks passed")
