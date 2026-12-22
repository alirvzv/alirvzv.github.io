"""Phase 858: chessengine -- alpha-beta chess search from FEN.

Full legal move generation (castling with transit checks, en
passant, promotions, check evasion) over an 8x8 board, negamax
search with alpha-beta pruning, capture quiescence, MVV-LVA
ordering and a material + piece-square-table evaluation.
out.bestMove is UCI text (e2e4, e7e8q), out.score is centipawns
from White's perspective, out.pv the principal variation and
out.mateIn the signed mate distance in moves when forced mate
is found (positive: White mates).  Depth is capped at 4 and the
node count at two million so a call always terminates.
"""
import math

_VALUES = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}
_PST = {
    1: [0, 0, 0, 0, 0, 0, 0, 0, 50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10, 5, 5, 10, 25, 25, 10, 5, 5,
        0, 0, 0, 20, 20, 0, 0, 0, 5, -5, -10, 0, 0, -10, -5, 5,
        5, 10, 10, -20, -20, 10, 10, 5, 0, 0, 0, 0, 0, 0, 0, 0],
    2: [-50, -40, -30, -30, -30, -30, -40, -50,
        -40, -20, 0, 0, 0, 0, -20, -40,
        -30, 0, 10, 15, 15, 10, 0, -30,
        -30, 5, 15, 20, 20, 15, 5, -30,
        -30, 0, 15, 20, 20, 15, 0, -30,
        -30, 5, 10, 15, 15, 10, 5, -30,
        -40, -20, 0, 5, 5, 0, -20, -40,
        -50, -40, -30, -30, -30, -30, -40, -50],
    3: [-20, -10, -10, -10, -10, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10, -10, 0, 5, 10, 10, 5, 0, -10,
        -10, 5, 5, 10, 10, 5, 5, -10, -10, 0, 10, 10, 10, 10, 0, -10,
        -10, 10, 10, 10, 10, 10, 10, -10, -10, 5, 0, 0, 0, 0, 5, -10,
        -20, -10, -10, -10, -10, -10, -10, -20],
    4: [0, 0, 0, 0, 0, 0, 0, 0, 5, 10, 10, 10, 10, 10, 10, 5,
        -5, 0, 0, 0, 0, 0, 0, -5, -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5, -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5, 0, 0, 0, 5, 5, 0, 0, 0],
    5: [-20, -10, -10, -5, -5, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10, -10, 0, 5, 5, 5, 5, 0, -10,
        -5, 0, 5, 5, 5, 5, 0, -5, 0, 0, 5, 5, 5, 5, 0, -5,
        -10, 5, 5, 5, 5, 5, 0, -10, -10, 0, 5, 0, 0, 0, 0, -10,
        -20, -10, -10, -5, -5, -10, -10, -20],
    6: [-30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -20, -30, -30, -40, -40, -30, -30, -20,
        -10, -20, -20, -20, -20, -20, -20, -10,
        20, 20, 0, 0, 0, 0, 20, 20,
        20, 30, 10, 0, 0, 10, 30, 20],
}
_MATE = 100000
_START = ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR "
          "w KQkq - 0 1")


def _sq_name(sq):
    return "abcdefgh"[sq % 8] + str(8 - sq // 8)


def _attacked(board, sq, by):
    r, f = divmod(sq, 8)
    # Pawns: a white pawn attacks from one rank below (r+1).
    pr = r + 1 if by > 0 else r - 1
    if 0 <= pr < 8:
        for pf in (f - 1, f + 1):
            if 0 <= pf < 8 and board[pr * 8 + pf] == by * 1:
                return True
    for dr, df in ((-2, -1), (-2, 1), (-1, -2), (-1, 2),
                   (1, -2), (1, 2), (2, -1), (2, 1)):
        rr, ff = r + dr, f + df
        if 0 <= rr < 8 and 0 <= ff < 8 \
                and board[rr * 8 + ff] == by * 2:
            return True
    for dr in (-1, 0, 1):
        for df in (-1, 0, 1):
            if dr == df == 0:
                continue
            rr, ff = r + dr, f + df
            if 0 <= rr < 8 and 0 <= ff < 8 \
                    and board[rr * 8 + ff] == by * 6:
                return True
    for dirs, kinds in (((( -1, 0), (1, 0), (0, -1), (0, 1)), (4, 5)),
                        (((-1, -1), (-1, 1), (1, -1), (1, 1)),
                         (3, 5))):
        for dr, df in dirs:
            rr, ff = r + dr, f + df
            while 0 <= rr < 8 and 0 <= ff < 8:
                piece = board[rr * 8 + ff]
                if piece:
                    if piece * by > 0 and abs(piece) in kinds:
                        return True
                    break
                rr += dr
                ff += df
    return False


def _pseudo_moves(state):
    board, turn, castling, ep = state
    moves = []
    for sq, piece in enumerate(board):
        if not piece or piece * turn <= 0:
            continue
        kind = abs(piece)
        r, f = divmod(sq, 8)
        if kind == 1:
            step = -8 if turn > 0 else 8
            start_rank = 6 if turn > 0 else 1
            promo_rank = 0 if turn > 0 else 7
            one = sq + step
            if 0 <= one < 64 and board[one] == 0:
                if one // 8 == promo_rank:
                    for promo in (5, 4, 3, 2):
                        moves.append((sq, one, promo))
                else:
                    moves.append((sq, one, 0))
                    two = sq + 2 * step
                    if r == start_rank and board[two] == 0:
                        moves.append((sq, two, 0))
            for df in (-1, 1):
                if not 0 <= f + df < 8:
                    continue
                to = sq + step + df
                if not 0 <= to < 64:
                    continue
                target = board[to]
                if (target and target * turn < 0) or to == ep:
                    if to // 8 == promo_rank:
                        for promo in (5, 4, 3, 2):
                            moves.append((sq, to, promo))
                    else:
                        moves.append((sq, to, 0))
        elif kind in (2, 6):
            deltas = ((-2, -1), (-2, 1), (-1, -2), (-1, 2),
                      (1, -2), (1, 2), (2, -1), (2, 1)) if kind == 2 \
                else tuple((dr, df) for dr in (-1, 0, 1)
                           for df in (-1, 0, 1) if dr or df)
            for dr, df in deltas:
                rr, ff = r + dr, f + df
                if 0 <= rr < 8 and 0 <= ff < 8:
                    target = board[rr * 8 + ff]
                    if not target or target * turn < 0:
                        moves.append((sq, rr * 8 + ff, 0))
            if kind == 6:
                home = 60 if turn > 0 else 4
                if sq == home and not _attacked(board, sq, -turn):
                    rights = ("K", "Q") if turn > 0 else ("k", "q")
                    specs = ((rights[0], home + 3, (home + 1,
                              home + 2), (home + 1, home + 2)),
                             (rights[1], home - 4, (home - 1,
                              home - 2, home - 3),
                              (home - 1, home - 2)))
                    for right, rook_sq, empty, transit in specs:
                        if right not in castling:
                            continue
                        if board[rook_sq] != turn * 4:
                            continue
                        if any(board[s] for s in empty):
                            continue
                        if any(_attacked(board, s, -turn)
                               for s in transit):
                            continue
                        dest = home + 2 if rook_sq > home \
                            else home - 2
                        moves.append((sq, dest, 0))
        else:
            dirs = []
            if kind in (3, 5):
                dirs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
            if kind in (4, 5):
                dirs += [(-1, 0), (1, 0), (0, -1), (0, 1)]
            for dr, df in dirs:
                rr, ff = r + dr, f + df
                while 0 <= rr < 8 and 0 <= ff < 8:
                    target = board[rr * 8 + ff]
                    if not target:
                        moves.append((sq, rr * 8 + ff, 0))
                    else:
                        if target * turn < 0:
                            moves.append((sq, rr * 8 + ff, 0))
                        break
                    rr += dr
                    ff += df
    return moves


def _make(state, move):
    board, turn, castling, ep = state
    board = list(board)
    frm, to, promo = move
    piece = board[frm]
    captured = board[to]
    board[frm] = 0
    if abs(piece) == 1 and to == ep and captured == 0:
        board[to + (8 if turn > 0 else -8)] = 0
    board[to] = turn * promo if promo else piece
    if abs(piece) == 6 and abs(to - frm) == 2:
        if to > frm:
            board[frm + 1] = board[frm + 3]
            board[frm + 3] = 0
        else:
            board[frm - 1] = board[frm - 4]
            board[frm - 4] = 0
    rights = set(castling)
    if piece == 6:
        rights -= {"K", "Q"}
    if piece == -6:
        rights -= {"k", "q"}
    for sq, right in ((63, "K"), (56, "Q"), (7, "k"), (0, "q")):
        if frm == sq or to == sq:
            rights.discard(right)
    new_ep = None
    if abs(piece) == 1 and abs(to - frm) == 16:
        new_ep = (to + frm) // 2
    return (tuple(board), -turn, frozenset(rights), new_ep)


def _legal_moves(state):
    board, turn, _, _ = state
    out = []
    for move in _pseudo_moves(state):
        nxt = _make(state, move)
        king = nxt[0].index(turn * 6)
        if not _attacked(nxt[0], king, -turn):
            out.append(move)
    return out


def _evaluate(board):
    total = 0
    for sq, piece in enumerate(board):
        if not piece:
            continue
        kind = abs(piece)
        pst_sq = sq if piece > 0 else (7 - sq // 8) * 8 + sq % 8
        val = _VALUES[kind] + _PST[kind][pst_sq]
        total += val if piece > 0 else -val
    return total


def _uci(move):
    frm, to, promo = move
    text = _sq_name(frm) + _sq_name(to)
    if promo:
        text += "nbrq"[promo - 2]
    return text


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def parse_fen(text):
        if text.strip().lower() == "startpos":
            text = _START
        parts = text.strip().split()
        if len(parts) < 2:
            raise EvalError("chessengine: FEN دست‌کم بخش مهره‌ها و "
                            "نوبت را می‌خواهد")
        ranks = parts[0].split("/")
        if len(ranks) != 8:
            raise EvalError("chessengine: FEN هشت ردیف می‌خواهد")
        board = [0] * 64
        kinds = {"p": 1, "n": 2, "b": 3, "r": 4, "q": 5, "k": 6}
        for r, row in enumerate(ranks):
            f = 0
            for ch in row:
                if ch.isdigit():
                    f += int(ch)
                elif ch.lower() in kinds:
                    if f > 7:
                        raise EvalError("chessengine: ردیف FEN "
                                        "بیش از هشت خانه است")
                    sign = 1 if ch.isupper() else -1
                    board[r * 8 + f] = sign * kinds[ch.lower()]
                    f += 1
                else:
                    raise EvalError(f"chessengine: نویسهٔ ناشناخته "
                                    f"در FEN: {ch}")
            if f != 8:
                raise EvalError("chessengine: هر ردیف FEN دقیقاً "
                                "هشت خانه است")
        if board.count(6) != 1 or board.count(-6) != 1:
            raise EvalError("chessengine: هر طرف دقیقاً یک شاه "
                            "می‌خواهد")
        if any(abs(board[sq]) == 1 for sq in range(8)) \
                or any(abs(board[sq]) == 1 for sq in range(56, 64)):
            raise EvalError("chessengine: پیاده روی ردیف نخست یا "
                            "هشتم نمی‌نشیند")
        if parts[1] not in ("w", "b"):
            raise EvalError("chessengine: نوبت در FEN یا w است یا b")
        turn = 1 if parts[1] == "w" else -1
        castling = frozenset()
        if len(parts) > 2 and parts[2] != "-":
            if any(c not in "KQkq" for c in parts[2]):
                raise EvalError("chessengine: بخش قلعهٔ FEN نامعتبر "
                                "است")
            castling = frozenset(parts[2])
        ep = None
        if len(parts) > 3 and parts[3] != "-":
            sq = parts[3].lower()
            if len(sq) != 2 or sq[0] not in "abcdefgh" \
                    or sq[1] not in "36":
                raise EvalError("chessengine: خانهٔ آن‌پاسان FEN "
                                "نامعتبر است")
            ep = (8 - int(sq[1])) * 8 + "abcdefgh".index(sq[0])
        return (tuple(board), turn, castling, ep)

    def chessengine(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "chessengine یک یا دو ورودی می‌خواهد: "
                "out = chessengine(fen, depth)")
        fen = H["text_of"](a[0])
        if fen is None:
            raise EvalError("chessengine: fen رشتهٔ متنی است")
        depth = 3
        if len(a) == 2:
            try:
                depth = float(H["scalar"](a[1]))
            except Exception:
                raise EvalError("chessengine: depth عدد صحیح است") \
                    from None
            if depth != int(depth) or not 1 <= depth <= 4:
                raise EvalError("chessengine: depth عدد صحیح میان ۱ "
                                "و ۴ است")
            depth = int(depth)
        state = parse_fen(fen)
        board, turn, _, _ = state
        king = board.index(turn * 6)
        in_check = _attacked(board, king, -turn)
        legal = _legal_moves(state)
        nodes = [0]

        def order_moves(st, moves):
            def key(move):
                target = st[0][move[1]]
                score = 0
                if target:
                    score = 10 * _VALUES[abs(target)] \
                        - _VALUES[abs(st[0][move[0]])] // 10
                if move[2]:
                    score += _VALUES[move[2]]
                return -score
            return sorted(moves, key=key)

        def quiesce(st, alpha, beta, ply):
            nodes[0] += 1
            stand = st[1] * _evaluate(st[0])
            if ply > 16 or nodes[0] > 2000000:
                return stand
            if stand >= beta:
                return stand
            if stand > alpha:
                alpha = stand
            captures = [mv for mv in _legal_moves(st)
                        if st[0][mv[1]] or mv[2]]
            for move in order_moves(st, captures):
                score = -quiesce(_make(st, move), -beta, -alpha,
                                 ply + 1)
                if score >= beta:
                    return score
                if score > alpha:
                    alpha = score
            return alpha

        def search(st, d, alpha, beta, ply):
            nodes[0] += 1
            if d == 0 or nodes[0] > 2000000:
                return quiesce(st, alpha, beta, ply), []
            moves = order_moves(st, _legal_moves(st))
            if not moves:
                king_sq = st[0].index(st[1] * 6)
                if _attacked(st[0], king_sq, -st[1]):
                    return -_MATE + ply, []
                return 0, []
            best_pv = []
            for move in moves:
                score, pv = search(_make(st, move), d - 1,
                                   -beta, -alpha, ply + 1)
                score = -score
                if score >= beta:
                    return score, [move] + pv
                if score > alpha:
                    alpha = score
                    best_pv = [move] + pv
            return alpha, best_pv

        if not legal:
            score = -_MATE * turn if in_check else 0
            best_move, pv = "", []
        else:
            raw, pv_moves = search(state, depth, -_MATE - 1000,
                                   _MATE + 1000, 0)
            score = turn * raw
            pv = [_uci(mv) for mv in pv_moves]
            best_move = pv[0] if pv else ""
        mate_in = 0
        if abs(score) > _MATE - 1000:
            plies = _MATE - abs(score)
            mate_in = int(math.ceil(plies / 2)) \
                * (1 if score > 0 else -1)
            if not legal and in_check:
                mate_in = 0
        fields = ["bestMove", "score", "pv", "nodes", "depth",
                  "mateIn", "legalMoves", "inCheck", "gameOver",
                  "sideToMove"]
        return StructArray(fields, [[{
            "bestMove": best_move,
            "score": num(score),
            "pv": CellArray([pv]) if pv else CellArray([[]]),
            "nodes": num(nodes[0]),
            "depth": num(depth),
            "mateIn": num(mate_in),
            "legalMoves": num(len(legal)),
            "inCheck": num(1 if in_check else 0),
            "gameOver": num(1 if not legal else 0),
            "sideToMove": "white" if turn > 0 else "black",
        }]])

    return {"chessengine": (
        chessengine,
        "out = chessengine(fen, depth)\n"
        "موتور شطرنج مینیمکس با هرس آلفا-بتا از وضعیت FEN (یا "
        "'startpos'): تولید حرکت کاملاً قانونی است، قلعه با "
        "وارسی خانه‌های گذر، آن‌پاسان، ترفیع و گریز از کیش "
        "همه هست؛ جست‌وجو نگامکس با سکون‌گیری اسارت‌ها و ترتیب "
        "MVV-LVA و ارزیابی ماده به‌علاوهٔ جدول خانه-مهره است. "
        "depth میان ۱ و ۴ (پیش‌فرض ۳) و شمار گره سقف دارد تا "
        "فراخوانی همیشه پایان یابد. out.bestMove حرکت برتر به "
        "صورت UCI، out.score امتیاز سانتی‌پیاده از دید سفید، "
        "out.pv خط اصلی، out.mateIn فاصلهٔ مات اجباری با علامت "
        "(مثبت یعنی سفید مات می‌کند) و شمار حرکت‌های قانونی و "
        "وضعیت کیش و پایان بازی را می‌دهد.\n"
        "مثال: out = chessengine('6k1/5ppp/8/8/8/8/8/R5K1 w - -', 2)",
        (-1, 1), "ورزش و بازی")}
