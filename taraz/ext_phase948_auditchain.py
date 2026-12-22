"""Phase 948: tamper-evident audit log (auditchain).

Each entry is chained to its predecessor:
h_i = SHA256(h_{i-1} || len64(entry_i) || entry_i), seeded by a
domain-separated genesis hash, so editing, deleting, inserting
or reordering any entry changes every later hash.  'verify'
recomputes the chain and localises the first bad entry (the
point from which nothing can be trusted), instead of a bare
yes/no.  A checkpoint is HMAC-SHA256 over (head, count) under
an auditor key: publishing checkpoints pins the log length, so
truncating the tail -- which a bare hash chain cannot detect --
is caught by 'verifycheckpoint'.  Entries are text (UTF-8).
"""
import hashlib
import hmac as _hmac

_GENESIS = hashlib.sha256(b"taraz-auditchain-genesis-v1").digest()


def _chain(entries):
    prev = _GENESIS
    hashes = []
    for entry in entries:
        data = entry.encode("utf-8")
        prev = hashlib.sha256(
            prev + len(data).to_bytes(8, "big") + data).digest()
        hashes.append(prev)
    return hashes


def _checkpoint(head_hex, count, key):
    msg = (b"taraz-auditchain-checkpoint-v1"
           + bytes.fromhex(head_hex)
           + int(count).to_bytes(8, "big"))
    return _hmac.new(key.encode("utf-8"), msg,
                     hashlib.sha256).hexdigest()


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
            raise EvalError(f"auditchain: {what} باید رشته باشد")
        return t

    def texts(v, what):
        if isinstance(v, CellArray):
            if not v.data:
                return []
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))]
            out = []
            for item in items:
                t = H["text_of"](item)
                if t is None:
                    raise EvalError(
                        f"auditchain: هر عضو {what} رشته است")
                out.append(t)
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t]
        raise EvalError(
            f"auditchain: {what} آرایهٔ سلولی رشته‌هاست")

    def hexhead(v, what):
        t = text(v, what).strip().lower()
        if len(t) != 64 or any(c not in "0123456789abcdef"
                               for c in t):
            raise EvalError(
                f"auditchain: {what} چکیدهٔ SHA-256 هگزادسیمال "
                "64 نویسه‌ای است")
        return t

    def count_of(v):
        try:
            c = float(H["scalar"](v))
        except EvalError:
            raise EvalError(
                "auditchain: شمار عدد صحیح نامنفی است") from None
        if c != int(c) or c < 0 or c > 10 ** 15:
            raise EvalError(
                "auditchain: شمار عدد صحیح نامنفی است")
        return int(c)

    def auditchain(it, a):
        if not a:
            raise EvalError(
                "auditchain عمل می‌خواهد: info = "
                "auditchain('build', entries)")
        action = text(a[0], "عمل").strip().lower()
        if action == "build":
            if not 2 <= len(a) <= 3:
                raise EvalError(
                    "auditchain: build مدخل‌ها و کلید اختیاری "
                    "نقطهٔ بازرسی می‌خواهد")
            entries = texts(a[1], "entries")
            if len(entries) > 1000000:
                raise EvalError(
                    "auditchain: مدخل‌ها بیش از اندازه‌اند")
            hashes = _chain(entries)
            head = hashes[-1].hex() if hashes else _GENESIS.hex()
            checkpoint = ""
            if len(a) == 3:
                checkpoint = _checkpoint(
                    head, len(entries), text(a[2], "key"))
            fields = ["hashes", "head", "count", "checkpoint",
                      "genesis"]
            row = {"hashes": CellArray(
                       [[h.hex() for h in hashes]])
                   if hashes else CellArray([]),
                   "head": head, "count": num(len(entries)),
                   "checkpoint": checkpoint,
                   "genesis": _GENESIS.hex()}
            return StructArray(fields, [[row]])
        if action == "verify":
            if len(a) != 3:
                raise EvalError(
                    "auditchain: verify مدخل‌ها و هش‌های ثبت‌شده "
                    "می‌خواهد")
            entries = texts(a[1], "entries")
            recorded = [hexhead_text(t) for t in
                        texts(a[2], "hashes")] \
                if not (isinstance(a[2], CellArray)
                        and not a[2].data) else []
            hashes = _chain(entries)
            first_bad = 0
            for i, h in enumerate(hashes):
                if i >= len(recorded) or recorded[i] != h.hex():
                    first_bad = i + 1
                    break
            if first_bad == 0 and len(recorded) != len(hashes):
                first_bad = len(hashes) + 1
            head = hashes[-1].hex() if hashes else _GENESIS.hex()
            fields = ["ok", "firstBad", "head", "count"]
            row = {"ok": num(1 if first_bad == 0 else 0),
                   "firstBad": num(first_bad), "head": head,
                   "count": num(len(entries))}
            return StructArray(fields, [[row]])
        if action == "checkpoint":
            if len(a) != 4:
                raise EvalError(
                    "auditchain: checkpoint سر زنجیره و شمار و "
                    "کلید می‌خواهد")
            return _checkpoint(hexhead(a[1], "head"),
                               count_of(a[2]),
                               text(a[3], "key"))
        if action == "verifycheckpoint":
            if len(a) != 5:
                raise EvalError(
                    "auditchain: verifycheckpoint سر و شمار و "
                    "کلید و نقطهٔ بازرسی می‌خواهد")
            expected = _checkpoint(hexhead(a[1], "head"),
                                   count_of(a[2]),
                                   text(a[3], "key"))
            given = text(a[4], "checkpoint").strip().lower()
            return H["logical_scalar"](
                _hmac.compare_digest(expected, given))
        raise EvalError(
            "auditchain: عمل یکی از 'build' و 'verify' و "
            "'checkpoint' و 'verifycheckpoint' است")

    def hexhead_text(t):
        t = t.strip().lower()
        if len(t) != 64 or any(c not in "0123456789abcdef"
                               for c in t):
            raise EvalError(
                "auditchain: هر هش ثبت‌شده چکیدهٔ هگزادسیمال "
                "64 نویسه‌ای است")
        return t

    return {"auditchain": (
        auditchain,
        "info = auditchain('build', entries, key) / info = "
        "auditchain('verify', entries, info.hashes) / ok = "
        "auditchain('verifycheckpoint', info.head, info.count, "
        "key, info.checkpoint)\n"
        "دفتر ممیزی دست‌کاری‌ناپذیر با زنجیرهٔ درهم: هر مدخل به "
        "هش پیشین گره می‌خورد، پس ویرایش و حذف و درج و جابه‌جایی "
        "هر مدخل همهٔ هش‌های بعدی را عوض می‌کند و verify نخستین "
        "مدخل خراب را نشان می‌دهد. نقطهٔ بازرسی HMAC روی سر "
        "زنجیره و شمار مدخل‌هاست تا بریدن دم دفتر هم، که زنجیرهٔ "
        "خالی نمی‌بیند، آشکار شود.\n"
        "مثال: entries = {'login u1', 'approve 42', 'logout u1'}; "
        "info = auditchain('build', entries, 'auditor-key'); "
        "chk = auditchain('verify', entries, info.hashes); "
        "ok = auditchain('verifycheckpoint', info.head, "
        "info.count, 'auditor-key', info.checkpoint);",
        (-1, 1), "رمزنگاری و امنیت داده")}
