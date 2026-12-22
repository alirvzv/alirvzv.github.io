"""Phase 651: hash chains (hashchain), Lamport one-time passwords.

A chain is built by iterating SHA-256 n times from a secret seed:
h0 = SHA256(seed), h(i+1) = SHA256(h(i)).  The tip h(n) is published;
revealing h(n-1), h(n-2), ... authenticates successive messages
because each reveal hashes to the previously accepted value, while
nobody can run the chain backwards.  'create' returns the tip and
the full reveal order as a cell array; 'verify' checks that hashing
a revealed value `steps` times reaches the tip (or that one hash of
the reveal equals the last accepted value).  Seeds are text (UTF-8)
or hex with the 'hex:' prefix for raw bytes.
"""
import hashlib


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
            raise EvalError(f"hashchain: {what} باید رشته باشد")
        return t

    def seed_bytes(v):
        t = text(v, "بذر")
        if t.startswith("hex:"):
            s = t[4:].strip().lower()
            if len(s) % 2 or not s or any(
                    c not in "0123456789abcdef" for c in s):
                raise EvalError("hashchain: بذر hex: باید هگزادسیمال "
                                "زوج‌طول باشد")
            return bytes.fromhex(s)
        if not t:
            raise EvalError("hashchain: بذر تهی نیست")
        return t.encode("utf-8")

    def hexval(v, what):
        t = text(v, what).strip().lower()
        if len(t) != 64 or any(c not in "0123456789abcdef" for c in t):
            raise EvalError(f"hashchain: {what} باید چکیدهٔ SHA-256 "
                            "هگزادسیمال (64 نویسه) باشد")
        return bytes.fromhex(t)

    def count(v, what, lo, hi):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"hashchain: {what} باید عدد صحیح باشد") \
                from None
        if x != int(x) or not lo <= x <= hi:
            raise EvalError(f"hashchain: {what} عدد صحیح میان {lo} و "
                            f"{hi} است")
        return int(x)

    def hashchain(it, a):
        if not a:
            raise EvalError("hashchain عمل می‌خواهد: chain = "
                            "hashchain('create', 'secret-seed', 100)")
        action = text(a[0], "عمل").strip().lower()
        if action == "create":
            if len(a) != 3:
                raise EvalError("hashchain: create بذر و طول زنجیره "
                                "می‌خواهد: chain = hashchain("
                                "'create', seed, n)")
            seed = seed_bytes(a[1])
            n = count(a[2], "طول زنجیره", 1, 100000)
            values = [hashlib.sha256(seed).digest()]
            for _ in range(n):
                values.append(hashlib.sha256(values[-1]).digest())
            # Reveal order: h(n-1) first ... h(0) last.  The seed
            # itself is the final reveal; publish only the tip.
            reveals = [values[i].hex() for i in range(n - 1, -1, -1)]
            fields = ["tip", "reveals", "length", "algorithm"]
            row = {"tip": values[n].hex(),
                   "reveals": CellArray([reveals]),
                   "length": num(n), "algorithm": "SHA-256"}
            return StructArray(fields, [[row]])
        if action == "verify":
            if len(a) != 4:
                raise EvalError("hashchain: verify مقدار آشکارشده، "
                                "نوک زنجیره و شمار گام می‌خواهد: ok "
                                "= hashchain('verify', revealHex, "
                                "tipHex, steps)")
            value = hexval(a[1], "مقدار آشکارشده")
            tip = hexval(a[2], "نوک زنجیره")
            steps = count(a[3], "شمار گام", 1, 100000)
            cur = value
            for _ in range(steps):
                cur = hashlib.sha256(cur).digest()
            return H["logical_scalar"](cur == tip)
        if action == "next":
            if len(a) != 3:
                raise EvalError("hashchain: next مقدار آشکارشده و "
                                "مقدار پذیرفتهٔ پیشین می‌خواهد: ok = "
                                "hashchain('next', revealHex, "
                                "acceptedHex)")
            value = hexval(a[1], "مقدار آشکارشده")
            accepted = hexval(a[2], "مقدار پذیرفتهٔ پیشین")
            return H["logical_scalar"](
                hashlib.sha256(value).digest() == accepted)
        raise EvalError("hashchain: عمل یکی از 'create' و 'verify' و "
                        "'next' است")

    return {"hashchain": (
        hashchain,
        "chain = hashchain('create', seed, n) / ok = hashchain("
        "'verify', revealHex, chain.tip, steps)\n"
        "زنجیرهٔ هش لامپورت با SHA-256: نوک زنجیره (هش nاُم بذر) "
        "منتشر می‌شود و آشکارسازی‌ها به ترتیب وارونه در chain.reveals "
        "اند؛ هر آشکارسازی با یک هش به مقدار پذیرفتهٔ پیشین می‌رسد و "
        "برگشت‌پذیر نیست، پس هر یک رمز یک‌بارمصرف است. عمل 'next' یک "
        "گام را وارسی می‌کند. بذر خام با پیشوند 'hex:' داده می‌شود.\n"
        "مثال: chain = hashchain('create', 'my-secret-seed', 100); "
        "ok = hashchain('next', chain.reveals{1}, chain.tip);",
        (-1, 1), "رمزنگاری و امنیت داده")}
