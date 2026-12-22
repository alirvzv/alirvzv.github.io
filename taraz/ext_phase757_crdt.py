"""Phase 757: conflict-free replicated data types (crdt).

State-based CRDTs whose merge is commutative, associative and
idempotent, so replicas converge under any delivery order:
  'gcounter'  two replica vectors; merge is componentwise max,
              value is the sum.
  'pncounter' two 2-row matrices [increments; decrements];
              value = sum(P) - sum(N) after componentwise max.
  'orset'     observed-remove set: states are cell arrays of
              'element@tag' adds and tombstoned tags per replica;
              merge unions adds and tombstones, an element is
              present iff some add tag is not tombstoned, so a
              concurrent re-add survives a remove (add-wins).
  'lww'       last-writer-wins register from (value, timestamp,
              node) triples; ties break by node id so every
              replica picks the same winner.
"""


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

    def matrix(v, what):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"crdt: {what} ماتریس عددی است") from None
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise EvalError(f"crdt: {what} ناتهی و متناهی است")
        return arr

    def texts_of(v, what):
        if isinstance(v, CellArray):
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))] if v.data else []
            out = []
            for it in items:
                t = H["text_of"](it)
                if t is None:
                    raise EvalError(f"crdt: هر {what} رشته است")
                out.append(t)
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t]
        raise EvalError(f"crdt: {what}ها آرایهٔ سلولی رشته‌ها هستند")

    def crdt(it, a):
        if not a:
            raise EvalError("crdt نوع می‌خواهد: out = crdt("
                            "'gcounter', [3 1], [2 4])")
        t = H["text_of"](a[0])
        if t is None:
            raise EvalError("crdt: نوع رشته است: 'gcounter' یا "
                            "'pncounter' یا 'orset' یا 'lww'")
        kind = t.strip().lower()

        if kind == "gcounter":
            if len(a) != 3:
                raise EvalError("crdt: gcounter دو بردار حالت "
                                "می‌خواهد")
            x = matrix(a[1], "حالت نخست").ravel(order="F")
            y = matrix(a[2], "حالت دوم").ravel(order="F")
            if x.shape != y.shape or np.any(x < 0) or np.any(y < 0):
                raise EvalError("crdt: حالت‌های gcounter هم‌اندازه "
                                "و نامنفی‌اند")
            merged = np.maximum(x, y)
            fields = ["merged", "value", "kind"]
            row = {"merged": np.array([merged]),
                   "value": num(merged.sum()), "kind": kind}
            return StructArray(fields, [[row]])

        if kind == "pncounter":
            if len(a) != 3:
                raise EvalError("crdt: pncounter دو ماتریس دوسطری "
                                "[افزایش؛ کاهش] می‌خواهد")
            x = matrix(a[1], "حالت نخست")
            y = matrix(a[2], "حالت دوم")
            if x.shape != y.shape or x.shape[0] != 2 \
                    or np.any(x < 0) or np.any(y < 0):
                raise EvalError("crdt: حالت‌های pncounter ماتریس "
                                "دوسطری هم‌اندازه و نامنفی‌اند")
            merged = np.maximum(x, y)
            fields = ["merged", "value", "kind"]
            row = {"merged": merged,
                   "value": num(merged[0].sum() - merged[1].sum()),
                   "kind": kind}
            return StructArray(fields, [[row]])

        if kind == "orset":
            if len(a) != 5:
                raise EvalError("crdt: orset افزوده‌ها و سنگ‌قبرهای "
                                "دو نسخه را می‌خواهد: out = crdt("
                                "'orset', {'a@r1:1'}, {}, "
                                "{'a@r2:1'}, {'r1:1'})")
            adds = texts_of(a[1], "افزوده") + texts_of(a[3], "افزوده")
            tombs = set(texts_of(a[2], "سنگ‌قبر")) \
                | set(texts_of(a[4], "سنگ‌قبر"))
            present = {}
            all_adds = set()
            for entry in adds:
                if "@" not in entry:
                    raise EvalError("crdt: هر افزوده صورت "
                                    "'element@tag' دارد")
                elem, tag = entry.rsplit("@", 1)
                if not elem or not tag:
                    raise EvalError("crdt: هر افزوده صورت "
                                    "'element@tag' دارد")
                all_adds.add(entry)
                if tag not in tombs:
                    present.setdefault(elem, []).append(tag)
            elements = sorted(present)
            fields = ["elements", "adds", "tombstones", "kind",
                      "size"]
            row = {
                "elements": CellArray([[e for e in elements]])
                if elements else CellArray([[]]),
                "adds": CellArray([[e for e in sorted(all_adds)]])
                if all_adds else CellArray([[]]),
                "tombstones": CellArray([[e for e in sorted(tombs)]])
                if tombs else CellArray([[]]),
                "kind": kind,
                "size": num(len(elements)),
            }
            return StructArray(fields, [[row]])

        if kind == "lww":
            if len(a) != 7:
                raise EvalError("crdt: lww دو سه‌تایی (مقدار، مهر "
                                "زمان، گره) می‌خواهد")
            vals = []
            for base in (1, 4):
                v = H["text_of"](a[base])
                if v is None:
                    raise EvalError("crdt: مقدار lww رشته است")
                try:
                    ts = float(H["scalar"](a[base + 1]))
                    node = float(H["scalar"](a[base + 2]))
                except EvalError:
                    raise EvalError("crdt: مهر زمان و گرهٔ lww عدد "
                                    "اسکالرند") from None
                vals.append((ts, node, v))
            winner = max(vals)
            fields = ["value", "timestamp", "node", "kind"]
            row = {"value": winner[2], "timestamp": num(winner[0]),
                   "node": num(winner[1]), "kind": kind}
            return StructArray(fields, [[row]])

        raise EvalError("crdt: نوع یکی از 'gcounter' و 'pncounter' "
                        "و 'orset' و 'lww' است")

    return {"crdt": (
        crdt,
        "out = crdt(kind, stateA, stateB)\n"
        "نوع دادهٔ همگرای بی‌تعارض حالت‌محور: ادغام آن جابه‌جایی‌پذیر "
        "و شرکت‌پذیر و خودتوان است، پس نسخه‌ها با هر ترتیب تحویلی "
        "همگرا می‌شوند. 'gcounter' بیشینهٔ مؤلفه‌ای دو بردار و "
        "مجموع آن، 'pncounter' همان روی ماتریس‌های [افزایش؛ کاهش]، "
        "'orset' مجموعهٔ حذفِ مشاهده‌شده با افزوده‌های "
        "'element@tag' و سنگ‌قبرها که در آن افزودن هم‌رو بر حذف "
        "می‌چربد، و 'lww' ثبات آخرین‌نویسنده با شکست تساوی به "
        "شمارهٔ گره است.\n"
        "مثال: out = crdt('gcounter', [3 1 0], [2 4 5]);",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
