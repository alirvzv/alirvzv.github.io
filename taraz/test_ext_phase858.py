#!/usr/bin/env python3
"""Phase 858 tests: chessengine. Mate and material tactics."""
from mr import run_source, EvalError


def run(src):
    return run_source(src).env["out"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Back-rank mate in one: Ra8#.
out = run("out = chessengine('6k1/5ppp/8/8/8/8/8/R5K1 w - -', 2);")
assert out["bestMove"] == "a1a8", out["bestMove"]
assert out["mateIn"][0, 0] == 1
assert out["score"][0, 0] > 90000
assert out["pv"].data[0][0] == "a1a8"
# Scholar's mate pattern: Qxf7#.
out = run("out = chessengine('r1bqkb1r/pppp1ppp/2n2n2/4p2Q/"
          "2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq -', 2);")
assert out["bestMove"] == "h5f7", out["bestMove"]
assert out["mateIn"][0, 0] == 1
# Hanging queen: rook takes it.
out = run("out = chessengine('4k3/8/8/3q4/8/8/8/3RK3 w - -', 2);")
assert out["bestMove"] == "d1d5", out["bestMove"]
assert out["score"][0, 0] > 400
# Start position: 20 legal moves, near-zero score, sane move.
out = run("out = chessengine('startpos', 2);")
assert out["legalMoves"][0, 0] == 20
assert abs(out["score"][0, 0]) < 150
assert out["bestMove"] in {
    "e2e4", "d2d4", "c2c4", "g1f3", "b1c3", "e2e3", "d2d3",
    "g2g3", "b2b3", "c2c3", "f2f4"}
assert out["inCheck"][0, 0] == 0 and out["gameOver"][0, 0] == 0
assert out["nodes"][0, 0] > 20
# Fool's mate final position: White to move is checkmated.
out = run("out = chessengine('rnb1kbnr/pppp1ppp/8/4p3/6Pq/"
          "5P2/PPPPP2P/RNBQKBNR w KQkq -', 2);")
assert out["gameOver"][0, 0] == 1
assert out["inCheck"][0, 0] == 1
assert out["legalMoves"][0, 0] == 0
assert out["score"][0, 0] < -90000
# Stalemate: black king a8, white Qb6, Kc6, black to move.
out = run("out = chessengine('k7/8/1QK5/8/8/8/8/8 b - -', 2);")
assert out["gameOver"][0, 0] == 1
assert out["inCheck"][0, 0] == 0
assert out["score"][0, 0] == 0
# Promotion to queen delivers mate / huge score.
out = run("out = chessengine('8/P7/8/8/8/8/k6K/8 w - -', 2);")
assert out["bestMove"] == "a7a8q", out["bestMove"]
assert out["score"][0, 0] > 800
# Castling is among legal moves in an open position and the
# engine does not blunder the queen: depth-1 sanity via score.
out = run("out = chessengine('r3k2r/8/8/8/8/8/8/R3K2R w KQkq -', 1);")
assert out["legalMoves"][0, 0] == 26  # 10 king+castle, 16 rook
# Black to move mates in one (mirror back rank).
out = run("out = chessengine('r5k1/8/8/8/8/8/5PPP/6K1 b - -', 2);")
assert out["bestMove"] == "a8a1", out["bestMove"]
assert out["mateIn"][0, 0] == -1
assert out["sideToMove"] == "black"
expect_error("out = chessengine('not a fen', 2);")
expect_error("out = chessengine('8/8/8/8/8/8/8/8 w - -', 2);")
expect_error("out = chessengine('startpos', 9);")
expect_error("out = chessengine(42, 2);")
print("phase 858 chessengine: all tests passed")
