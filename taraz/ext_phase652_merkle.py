"""Phase 652: Merkle trees (merkle), RFC 6962 style.

Leaves are hashed with a 0x00 domain prefix and interior nodes with
0x01 (second-preimage guard); the tree hash splits at the largest
power of two below the leaf count, exactly as in Certificate
Transparency, so odd leaf counts need no duplication hack.  Actions:
'root' over a cell array of leaf texts, 'proof' for a 1-based leaf
index returning sibling hashes and their sides, and 'verify'
recomputing the root from a leaf plus proof.  Empty tree root is
SHA256 of the empty string, per RFC 6962.
"""
import hashlib


def _leaf_hash(data):
    return hashlib.sha256(b"\x00" + data).digest()


def _node_hash(left, right):
    return hashlib.sha256(b"\x01" + left + right).digest()


def _split(n):
    k = 1
    while k * 2 < n:
        k *= 2
    return k


def _mth(leaf_hashes):
    n = len(leaf_hashes)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return leaf_hashes[0]
    k = _split(n)
    return _node_hash(_mth(leaf_hashes[:k]), _mth(leaf_hashes[k:]))


def _audit_path(m, leaf_hashes):
    n = len(leaf_hashes)
    if n == 1:
        return []
    k = _split(n)
    if m < k:
        return _audit_path(m, leaf_hashes[:k]) + [
            (_mth(leaf_hashes[k:]), "right")]
    return _audit_path(m - k, leaf_hashes[k:]) + [
        (_mth(leaf_hashes[:k]), "left")]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"merkle: {what} باید رشته باشد")
        return t

    def leaves(v):
        if isinstance(v, CellArray):
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))] if v.data else []
            out = []
            for item in items:
                t = H["text_of"](item)
                if t is None:
                    raise EvalError("merkle: هر برگ باید رشته باشد")
                out.append(t.encode("utf-8"))
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t.encode("utf-8")]
        raise EvalError("merkle: برگ‌ها آرایهٔ سلولی رشته‌ها هستند: "
                        "{'a', 'b', 'c'}")

    def hexval(v, what):
        t = text(v, what).strip().lower()
        if len(t) != 64 or any(c not in "0123456789abcdef" for c in t):
            raise EvalError(f"merkle: {what} باید چکیدهٔ SHA-256 "
                            "هگزادسیمال (64 نویسه) باشد")
        return bytes.fromhex(t)

    def merkle(it, a):
        if not a:
            raise EvalError("merkle عمل می‌خواهد: root = merkle("
                            "'root', {'a', 'b', 'c'})")
        action = text(a[0], "عمل").strip().lower()
        if action == "root":
            if len(a) != 2:
                raise EvalError("merkle: root برگ‌ها را می‌خواهد: "
                                "root = merkle('root', {'a', 'b'})")
            data = leaves(a[1])
            hashes = [_leaf_hash(d) for d in data]
            fields = ["root", "leafCount", "algorithm"]
            row = {"root": _mth(hashes).hex(),
                   "leafCount": num(len(data)),
                   "algorithm": "SHA-256 RFC 6962"}
            return StructArray(fields, [[row]])
        if action == "proof":
            if len(a) != 3:
                raise EvalError("merkle: proof برگ‌ها و نمایهٔ برگ "
                                "(از 1) را می‌خواهد: pr = merkle("
                                "'proof', {'a', 'b', 'c'}, 2)")
            data = leaves(a[1])
            try:
                idx = float(H["scalar"](a[2]))
            except EvalError:
                raise EvalError("merkle: نمایهٔ برگ عدد صحیح است") \
                    from None
            if idx != int(idx) or not 1 <= idx <= len(data):
                raise EvalError("merkle: نمایهٔ برگ میان 1 و شمار "
                                "برگ‌هاست")
            hashes = [_leaf_hash(d) for d in data]
            path = _audit_path(int(idx) - 1, hashes)
            fields = ["root", "leafIndex", "leafCount", "siblings",
                      "sides"]
            row = {"root": _mth(hashes).hex(),
                   "leafIndex": num(idx),
                   "leafCount": num(len(data)),
                   "siblings": CellArray(
                       [[h.hex() for h, _ in path]]),
                   "sides": CellArray([[s for _, s in path]])}
            return StructArray(fields, [[row]])
        if action == "verify":
            if len(a) != 5:
                raise EvalError("merkle: verify برگ، ریشه، خواهرها و "
                                "سمت‌ها را می‌خواهد: ok = merkle("
                                "'verify', leaf, rootHex, "
                                "pr.siblings, pr.sides)")
            leaf = text(a[1], "برگ").encode("utf-8")
            root = hexval(a[2], "ریشه")
            sib_items = leaves(a[3]) if not (
                isinstance(a[3], CellArray) and not a[3].data) else []
            side_items = leaves(a[4]) if not (
                isinstance(a[4], CellArray) and not a[4].data) else []
            # leaves() UTF-8 encodes; decode back for hex parsing.
            siblings = []
            for raw in sib_items:
                t = raw.decode("utf-8").strip().lower()
                if len(t) != 64 or any(
                        c not in "0123456789abcdef" for c in t):
                    raise EvalError("merkle: هر خواهر چکیدهٔ "
                                    "هگزادسیمال 64 نویسه‌ای است")
                siblings.append(bytes.fromhex(t))
            sides = [raw.decode("utf-8").strip().lower()
                     for raw in side_items]
            if len(siblings) != len(sides) or any(
                    s not in ("left", "right") for s in sides):
                raise EvalError("merkle: خواهرها و سمت‌ها هم‌اندازه "
                                "اند و سمت 'left' یا 'right' است")
            cur = _leaf_hash(leaf)
            for sib, side in zip(siblings, sides):
                cur = _node_hash(sib, cur) if side == "left" \
                    else _node_hash(cur, sib)
            return H["logical_scalar"](cur == root)
        raise EvalError("merkle: عمل یکی از 'root' و 'proof' و "
                        "'verify' است")

    return {"merkle": (
        merkle,
        "info = merkle('root', leaves) / pr = merkle('proof', "
        "leaves, index) / ok = merkle('verify', leaf, info.root, "
        "pr.siblings, pr.sides)\n"
        "درخت مرکل به سبک RFC 6962: برگ با پیشوند دامنهٔ 0x00 و گرهٔ "
        "درونی با 0x01 هش می‌شود و تقسیم در بزرگ‌ترین توان دوی "
        "کوچک‌تر از شمار برگ‌هاست؛ اثبات عضویت نمایهٔ برگ از 1 "
        "می‌گیرد و خواهرها و سمت هر یک را برمی‌گرداند تا ریشه با "
        "هزینهٔ لگاریتمی بازسازی شود.\n"
        "مثال: leaves = {'a', 'b', 'c', 'd'}; "
        "info = merkle('root', leaves); "
        "pr = merkle('proof', leaves, 3); "
        "ok = merkle('verify', 'c', info.root, pr.siblings, "
        "pr.sides);",
        (-1, 1), "رمزنگاری و امنیت داده")}
