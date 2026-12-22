"""Phase 953: zero-knowledge OR proof (zkor), Schnorr/CDS.

The existing zeroknowledge builtin proves knowledge of one
discrete logarithm.  This is the Cramer-Damgard-Schoenmakers
composition: prove knowledge of x with y1 = g^x OR y2 = g^x
without revealing which branch is real -- the ring-signature /
anonymous-credential primitive.  The prover simulates the
false branch (chooses c_j, s_j first, derives t_j), commits
honestly on the true branch, takes the Fiat-Shamir challenge
c = H(params, y1, y2, t1, t2, msg) mod q, splits it as
c = c1 + c2, and answers s_i = r - c_i*x on the true branch.
Verification checks both Schnorr equations
g^{s_i} y_i^{c_i} = t_i and that the challenges sum to c; the
transcript is simulatable, hence zero-knowledge, and a prover
knowing neither secret cannot satisfy both branches.
"""
import hashlib
import random
import secrets


def _challenge(p, q, g, y1, y2, t1, t2, msg):
    h = hashlib.sha256()
    h.update(b"taraz-zkor-v1")
    for v in (p, q, g, y1, y2, t1, t2):
        raw = v.to_bytes(max(1, (v.bit_length() + 7) // 8), "big")
        h.update(len(raw).to_bytes(4, "big") + raw)
    data = msg.encode("utf-8")
    h.update(len(data).to_bytes(4, "big") + data)
    return int.from_bytes(h.digest(), "big") % q


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"zkor: {what} باید رشته باشد")
        return t

    def bigint(v, what):
        t = H["text_of"](v)
        if t is not None:
            t = t.strip().lower()
            if t.startswith("0x"):
                t = t[2:]
            if not t or any(c not in "0123456789abcdef"
                            for c in t):
                raise EvalError(
                    f"zkor: {what} عدد یا رشتهٔ هگزادسیمال است")
            return int(t, 16)
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(
                f"zkor: {what} عدد یا رشتهٔ هگزادسیمال است") \
                from None
        if x != int(x) or abs(x) >= 2 ** 53:
            raise EvalError(f"zkor: {what} عدد صحیح دقیق است")
        return int(x)

    def check_group(p, q, g, ys):
        if p <= 3 or q <= 2 or p != 2 * q + 1:
            raise EvalError("zkor: p = 2q+1 لازم است")
        if not 1 < g < p or pow(g, q, p) != 1:
            raise EvalError("zkor: g مرتبهٔ q دارد")
        for y in ys:
            if not 1 <= y < p or pow(y, q, p) != 1:
                raise EvalError(
                    "zkor: هر y در زیرگروه مرتبهٔ q است")

    def keypair(a):
        if len(a) != 5:
            raise EvalError(
                "zkor: keypair راز x و p و q و g می‌خواهد")
        x, p, q, g = (bigint(a[i], "arg") for i in range(1, 5))
        check_group(p, q, g, [])
        if not 0 <= x < q:
            raise EvalError("zkor: x در بازهٔ [0, q) است")
        fields = ["y", "p", "q", "g"]
        row = {"y": format(pow(g, x, p), "x"),
               "p": format(p, "x"), "q": format(q, "x"),
               "g": format(g, "x")}
        return StructArray(fields, [[row]])

    def prove(a):
        if not 8 <= len(a) <= 10:
            raise EvalError(
                "zkor: prove راز و شاخه و y1 و y2 و p و q و g "
                "و پیام و بذر اختیاری می‌خواهد")
        x = bigint(a[1], "x")
        which = bigint(a[2], "which")
        y1, y2, p, q, g = (bigint(a[i], "arg")
                           for i in range(3, 8))
        msg = ""
        seed = None
        for extra in a[8:]:
            if H["text_of"](extra) is not None:
                msg = text(extra, "msg")
            else:
                seed = bigint(extra, "seed")
        check_group(p, q, g, [y1, y2])
        if which not in (1, 2):
            raise EvalError("zkor: شاخه 1 یا 2 است")
        if not 0 <= x < q:
            raise EvalError("zkor: x در بازهٔ [0, q) است")
        ys = [y1, y2]
        if pow(g, x, p) != ys[which - 1]:
            raise EvalError(
                "zkor: راز با y شاخهٔ برگزیده نمی‌خواند")
        rng = random.Random(seed) if seed is not None else \
            random.Random(secrets.randbits(256))
        i = which - 1
        j = 1 - i
        r = rng.randrange(q)
        c = [0, 0]
        s = [0, 0]
        t = [0, 0]
        # Simulate the false branch.
        c[j] = rng.randrange(q)
        s[j] = rng.randrange(q)
        t[j] = pow(g, s[j], p) * pow(ys[j], c[j], p) % p
        # Honest commitment on the true branch.
        t[i] = pow(g, r, p)
        challenge = _challenge(p, q, g, y1, y2, t[0], t[1], msg)
        c[i] = (challenge - c[j]) % q
        s[i] = (r - c[i] * x) % q
        fields = ["t1", "t2", "c1", "c2", "s1", "s2"]
        row = {"t1": format(t[0], "x"), "t2": format(t[1], "x"),
               "c1": format(c[0], "x"), "c2": format(c[1], "x"),
               "s1": format(s[0], "x"), "s2": format(s[1], "x")}
        return StructArray(fields, [[row]])

    def verify(a):
        if not 12 <= len(a) <= 13:
            raise EvalError(
                "zkor: verify مقادیر y1 و y2 و t1 و t2 و c1 و "
                "c2 و s1 و s2 و p و q و g و پیام اختیاری "
                "می‌خواهد")
        vals = [bigint(a[i], "arg") for i in range(1, 12)]
        y1, y2, t1, t2, c1, c2, s1, s2, p, q, g = vals
        msg = text(a[12], "msg") if len(a) == 13 else ""
        check_group(p, q, g, [y1, y2])
        if any(not 0 <= v < q for v in (c1, c2, s1, s2)) or \
                not 1 <= t1 < p or not 1 <= t2 < p:
            return H["logical_scalar"](False)
        challenge = _challenge(p, q, g, y1, y2, t1, t2, msg)
        ok = (c1 + c2) % q == challenge and \
            pow(g, s1, p) * pow(y1, c1, p) % p == t1 and \
            pow(g, s2, p) * pow(y2, c2, p) % p == t2
        return H["logical_scalar"](bool(ok))

    def zkor(it, a):
        if not a:
            raise EvalError(
                "zkor عمل می‌خواهد: kp = zkor('keypair', x, "
                "p, q, g)")
        action = text(a[0], "عمل").strip().lower()
        if action == "keypair":
            return keypair(a)
        if action == "prove":
            return prove(a)
        if action == "verify":
            return verify(a)
        raise EvalError(
            "zkor: عمل یکی از 'keypair' و 'prove' و 'verify' "
            "است")

    return {"zkor": (
        zkor,
        "kp = zkor('keypair', x, p, q, g) / pr = zkor('prove', "
        "x, which, y1, y2, p, q, g, msg, seed) / ok = "
        "zkor('verify', y1, y2, pr.t1, pr.t2, pr.c1, pr.c2, "
        "pr.s1, pr.s2, p, q, g, msg)\n"
        "اثبات دانش صفر شنور با ترکیب OR کرامر–دامگارد–"
        "شون‌میکرز: اثبات دانستن x برای y1=g^x یا y2=g^x بی "
        "آنکه شاخهٔ راست آشکار شود؛ شاخهٔ دروغ شبیه‌سازی "
        "می‌شود و چالش فیات–شمیر میان دو شاخه شکافته می‌شود. "
        "راستی‌آزمایی هر دو معادلهٔ شنور و جمع چالش‌ها را "
        "وارسی می‌کند. بذر فقط برای تست است.\n"
        "مثال: kp = zkor('keypair', 3, 23, 11, 2); "
        "pr = zkor('prove', 3, 1, kp.y, 'd', 23, 11, 2, "
        "'vote', 42); ok = zkor('verify', kp.y, 'd', pr.t1, "
        "pr.t2, pr.c1, pr.c2, pr.s1, pr.s2, 23, 11, 2, 'vote');",
        (-1, 1), "رمزنگاری و امنیت داده")}
