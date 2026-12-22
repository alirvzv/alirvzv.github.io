"""Phase 753: consistent hashing ring (consistenthash).

Each node owns `vnodes` virtual points on a SHA-256 ring; a key
belongs to the first point clockwise from the key's hash.  With a
fourth argument (a new node name) the ring is rebuilt with that
node added and the keys that move are reported: by construction
every moved key moves TO the new node and no key moves between old
nodes, which is the defining property of consistent hashing and
the reason it beats hash-mod-N (whose moved fraction is also
reported for contrast).
"""
import bisect
import hashlib


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def rowvec(xs):
        return np.array([list(xs)], dtype=float) if xs else \
            np.empty((1, 0))

    def texts_of(v, what):
        if isinstance(v, CellArray):
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))] if v.data else []
            out = []
            for it in items:
                t = H["text_of"](it)
                if t is None:
                    raise EvalError(f"consistenthash: هر {what} باید "
                                    "رشته باشد")
                out.append(t)
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t]
        raise EvalError(f"consistenthash: {what}ها آرایهٔ سلولی "
                        "رشته‌ها هستند")

    def ring_point(text):
        return int.from_bytes(
            hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")

    def build_ring(nodes, vnodes):
        points = []
        for node in nodes:
            for i in range(vnodes):
                points.append((ring_point(f"{node}#{i}"), node))
        points.sort()
        return [p for p, _ in points], [n for _, n in points]

    def assign(positions, owners, keys):
        out = []
        for key in keys:
            h = ring_point(key)
            i = bisect.bisect_left(positions, h)
            out.append(owners[i % len(owners)])
        return out

    def consistenthash(it, a):
        if len(a) not in (2, 3, 4):
            raise EvalError("consistenthash گره‌ها، کلیدها، شمار "
                            "گره مجازی و گرهٔ تازه می‌خواهد: out = "
                            "consistenthash({'n1', 'n2'}, {'k1', "
                            "'k2'}, 100, 'n3')")
        nodes = texts_of(a[0], "گره")
        keys = texts_of(a[1], "کلید")
        if not nodes or len(set(nodes)) != len(nodes):
            raise EvalError("consistenthash: گره‌ها ناتهی و متمایزند")
        if not keys:
            raise EvalError("consistenthash: دست‌کم یک کلید لازم است")
        if len(nodes) > 1000 or len(keys) > 100000:
            raise EvalError("consistenthash: گره بیش از 1000 یا کلید "
                            "بیش از 100000 پذیرفته نمی‌شود")
        vnodes = 100
        if len(a) >= 3:
            try:
                vv = float(H["scalar"](a[2]))
            except EvalError:
                raise EvalError("consistenthash: شمار گره مجازی عدد "
                                "صحیح مثبت است") from None
            if vv != int(vv) or not 1 <= vv <= 10000:
                raise EvalError("consistenthash: شمار گره مجازی میان "
                                "1 و 10000 است")
            vnodes = int(vv)
        new_node = None
        if len(a) == 4:
            new_node = H["text_of"](a[3])
            if new_node is None or new_node in nodes:
                raise EvalError("consistenthash: گرهٔ تازه رشته‌ای "
                                "بیرون از گره‌های کنونی است")

        positions, owners = build_ring(nodes, vnodes)
        assignment = assign(positions, owners, keys)
        counts = [assignment.count(n) for n in nodes]
        moved_keys = []
        moved_fraction = 0.0
        modn_moved = 0.0
        new_assignment = assignment
        if new_node is not None:
            pos2, own2 = build_ring(nodes + [new_node], vnodes)
            new_assignment = assign(pos2, own2, keys)
            moved_keys = [k for k, old, new in
                          zip(keys, assignment, new_assignment)
                          if old != new]
            moved_fraction = len(moved_keys) / len(keys)
            # Contrast: hash mod N -> mod (N+1) reshuffles most keys.
            modn_moved = sum(
                1 for k in keys
                if ring_point(k) % len(nodes)
                != ring_point(k) % (len(nodes) + 1)) / len(keys)

        fields = ["keys", "assignment", "nodes", "counts", "vnodes",
                  "ringPoints", "loadImbalance", "newAssignment",
                  "movedKeys", "movedCount", "movedFraction",
                  "modNMovedFraction"]
        mean_load = len(keys) / len(nodes)
        row = {
            "keys": CellArray([[k for k in keys]]),
            "assignment": CellArray([[n for n in assignment]]),
            "nodes": CellArray([[n for n in nodes]]),
            "counts": rowvec(counts),
            "vnodes": num(vnodes),
            "ringPoints": num(len(positions)),
            "loadImbalance": num(max(counts) / mean_load
                                 if mean_load else 0),
            "newAssignment": CellArray(
                [[n for n in new_assignment]]),
            "movedKeys": CellArray([[k for k in moved_keys]])
            if moved_keys else CellArray([[]]),
            "movedCount": num(len(moved_keys)),
            "movedFraction": num(moved_fraction),
            "modNMovedFraction": num(modn_moved),
        }
        return StructArray(fields, [[row]])

    return {"consistenthash": (
        consistenthash,
        "out = consistenthash(nodes, keys, vnodes, newNode)\n"
        "هش سازگار روی حلقهٔ SHA-256: هر گره vnodes نقطهٔ مجازی روی "
        "حلقه دارد و هر کلید از آنِ نخستین نقطه در جهت ساعت‌گرد پس "
        "از هش کلید است. با دادن گرهٔ تازه، حلقه بازسازی و کلیدهای "
        "جابه‌جاشده گزارش می‌شوند؛ بنا به ساختار، هر کلید جابه‌جاشده "
        "به سوی گرهٔ تازه می‌رود و هیچ کلیدی میان گره‌های کهنه "
        "جابه‌جا نمی‌شود، و سهم جابه‌جایی روش hash mod N برای "
        "مقایسه کنارش می‌آید.\n"
        "مثال: out = consistenthash({'n1', 'n2', 'n3'}, {'user1', "
        "'user2', 'user3', 'user4'}, 100, 'n4');",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
