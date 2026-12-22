"""Phase 951: verifiable secret sharing (vss), Feldman scheme.

The existing shamir builtin shares over GF(2^8) but a cheating
dealer (or a corrupted share) is undetectable.  Feldman VSS
shares a secret modulo a prime q inside the order-q subgroup
of Z_p^* (p = 2q+1 safe prime, g of order q) and publishes
commitments C_j = g^{a_j} mod p to the polynomial coefficients,
so anyone can check a share (x, y) against
g^y = prod_j C_j^{x^j} (mod p) without learning the secret,
and a bad share is rejected before reconstruction.  'params'
generates a safe prime of the requested size (seed optional,
tests only); small numeric p/q/g are accepted for hand
checking.  'split' takes explicit coefficients or a seed;
'combine' Lagrange-interpolates at 0 modulo q.
"""
import random
import secrets


def _is_probable_prime(n, rng, rounds=24):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(rounds):
        a = rng.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _safe_prime(bits, rng):
    while True:
        q = rng.getrandbits(bits - 1) | (1 << (bits - 2)) | 1
        if not _is_probable_prime(q, rng):
            continue
        p = 2 * q + 1
        if p.bit_length() == bits and _is_probable_prime(p, rng):
            # g = h^2 mod p has order q for h not +-1.
            for h in range(2, 100):
                g = h * h % p
                if g != 1:
                    return p, q, g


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
            raise EvalError(f"vss: {what} باید رشته باشد")
        return t

    def bigint(v, what):
        """Numeric scalar or hex string -> int."""
        t = H["text_of"](v)
        if t is not None:
            t = t.strip().lower()
            if t.startswith("0x"):
                t = t[2:]
            if not t or any(c not in "0123456789abcdef"
                            for c in t):
                raise EvalError(
                    f"vss: {what} عدد یا رشتهٔ هگزادسیمال است")
            return int(t, 16)
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(
                f"vss: {what} عدد یا رشتهٔ هگزادسیمال است") \
                from None
        if x != int(x) or abs(x) >= 2 ** 53:
            raise EvalError(f"vss: {what} عدد صحیح دقیق است")
        return int(x)

    def check_params(p, q, g):
        if p <= 3 or q <= 2 or p != 2 * q + 1:
            raise EvalError(
                "vss: p = 2q+1 با q اول لازم است (عدد اول امن)")
        if not 1 < g < p or pow(g, q, p) != 1:
            raise EvalError(
                "vss: g باید مرتبهٔ q در Z_p داشته باشد")

    def params(a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "vss: params بیت‌ها و بذر اختیاری می‌خواهد")
        try:
            bits = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError("vss: bits عدد صحیح است") from None
        if bits != int(bits) or not 16 <= bits <= 2048:
            raise EvalError(
                "vss: bits عدد صحیح میان 16 و 2048 است")
        if len(a) == 3:
            rng = random.Random(bigint(a[2], "seed"))
        else:
            rng = random.Random(secrets.randbits(256))
        p, q, g = _safe_prime(int(bits), rng)
        fields = ["p", "q", "g", "bits"]
        row = {"p": format(p, "x"), "q": format(q, "x"),
               "g": format(g, "x"), "bits": num(bits)}
        return StructArray(fields, [[row]])

    def split(a):
        if not 7 <= len(a) <= 8:
            raise EvalError(
                "vss: split راز و k و n و p و q و g و ضرایب یا "
                "بذر اختیاری می‌خواهد")
        secret = bigint(a[1], "secret")
        k = bigint(a[2], "k")
        n = bigint(a[3], "n")
        p = bigint(a[4], "p")
        q = bigint(a[5], "q")
        g = bigint(a[6], "g")
        check_params(p, q, g)
        if not 1 <= k <= n <= 1000:
            raise EvalError("vss: 1 <= k <= n <= 1000 لازم است")
        if not 0 <= secret < q:
            raise EvalError("vss: راز در بازهٔ [0, q) است")
        coeffs = [secret]
        if len(a) == 8 and H["text_of"](a[7]) is None:
            arr = np.asarray(H["as_array"](a[7]), dtype=float)
            if arr.size == 1:
                rng = random.Random(bigint(a[7], "seed"))
                coeffs += [rng.randrange(q) for _ in range(k - 1)]
            else:
                if arr.ndim != 2 or min(arr.shape) != 1 or \
                        arr.size != k - 1 or \
                        np.any(arr != np.round(arr)):
                    raise EvalError(
                        "vss: ضرایب بردار k-1 عدد صحیح است")
                coeffs += [int(x) % q for x in arr.ravel()]
        elif len(a) == 8:
            rng = random.Random(bigint(a[7], "seed"))
            coeffs += [rng.randrange(q) for _ in range(k - 1)]
        else:
            coeffs += [secrets.randbelow(q) for _ in range(k - 1)]
        xs = list(range(1, n + 1))
        ys = []
        for x in xs:
            y = 0
            for c in reversed(coeffs):
                y = (y * x + c) % q
            ys.append(y)
        commitments = [pow(g, c, p) for c in coeffs]
        fields = ["x", "y", "commitments", "k", "n", "p", "q",
                  "g"]
        row = {"x": np.array([xs], dtype=float),
               "y": CellArray([[format(y, "x") for y in ys]]),
               "commitments": CellArray(
                   [[format(c, "x") for c in commitments]]),
               "k": num(k), "n": num(n),
               "p": format(p, "x"), "q": format(q, "x"),
               "g": format(g, "x")}
        return StructArray(fields, [[row]])

    def cell_ints(v, what):
        if isinstance(v, CellArray):
            if not v.data:
                return []
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))]
            return [bigint(item, what) for item in items]
        return [bigint(v, what)]

    def verify(a):
        if len(a) != 6:
            raise EvalError(
                "vss: verify نمایهٔ x و سهم y و تعهدها و p و g "
                "می‌خواهد")
        x = bigint(a[1], "x")
        y = bigint(a[2], "y")
        commitments = cell_ints(a[3], "commitments")
        p = bigint(a[4], "p")
        g = bigint(a[5], "g")
        if x < 1 or not commitments or p <= 3:
            raise EvalError("vss: ورودی‌های verify معتبر نیستند")
        rhs = 1
        xpow = 1
        for c in commitments:
            rhs = rhs * pow(c, xpow, p) % p
            xpow *= x
        return H["logical_scalar"](pow(g, y, p) == rhs)

    def combine(a):
        if len(a) != 4:
            raise EvalError(
                "vss: combine نمایه‌ها و سهم‌ها و q می‌خواهد")
        if H["text_of"](a[1]) is not None:
            raise EvalError("vss: نمایه‌ها بردار عددی‌اند")
        xs_arr = np.asarray(H["as_array"](a[1]), dtype=float)
        if xs_arr.ndim != 2 or min(xs_arr.shape) != 1 or \
                xs_arr.size == 0 or \
                np.any(xs_arr != np.round(xs_arr)):
            raise EvalError("vss: نمایه‌ها بردار عدد صحیح‌اند")
        xs = [int(v) for v in xs_arr.ravel()]
        ys = cell_ints(a[2], "y")
        q = bigint(a[3], "q")
        if len(xs) != len(ys) or len(set(xs)) != len(xs) or \
                any(x < 1 or x >= q for x in xs) or q <= 2:
            raise EvalError(
                "vss: نمایه‌های متمایز در [1, q) و هم‌شمار "
                "سهم‌ها لازم‌اند")
        secret = 0
        for i, (xi, yi) in enumerate(zip(xs, ys)):
            num_prod = 1
            den_prod = 1
            for j, xj in enumerate(xs):
                if i == j:
                    continue
                num_prod = num_prod * (-xj) % q
                den_prod = den_prod * (xi - xj) % q
            secret = (secret + yi * num_prod
                      * pow(den_prod, -1, q)) % q
        fields = ["secret", "secretHex"]
        row = {"secret": num(secret) if secret < 2 ** 53
               else num(float("nan")),
               "secretHex": format(secret, "x")}
        return StructArray(fields, [[row]])

    def vss(it, a):
        if not a:
            raise EvalError(
                "vss عمل می‌خواهد: par = vss('params', 256)")
        action = text(a[0], "عمل").strip().lower()
        if action == "params":
            return params(a)
        if action == "split":
            return split(a)
        if action == "verify":
            return verify(a)
        if action == "combine":
            return combine(a)
        raise EvalError(
            "vss: عمل یکی از 'params' و 'split' و 'verify' و "
            "'combine' است")

    return {"vss": (
        vss,
        "par = vss('params', bits, seed) / sh = vss('split', "
        "secret, k, n, par.p, par.q, par.g, coeffs) / ok = "
        "vss('verify', x, y, sh.commitments, par.p, par.g) / "
        "out = vss('combine', xs, ys, par.q)\n"
        "اشتراک راز راستی‌آزمایی‌پذیر فلدمن: راز پیمانهٔ q در "
        "زیرگروه مرتبهٔ q از Z_p (با p=2q+1) با چندجمله‌ای "
        "درجهٔ k-1 پخش می‌شود و تعهدهای C_j=g^{a_j} منتشر "
        "می‌شوند تا هر سهم با g^y = prod C_j^{x^j} وارسی شود؛ "
        "سهم خراب یا توزیع‌کنندهٔ متقلب پیش از بازسازی آشکار "
        "می‌شود، همان چیزی که shamir خالی نمی‌بیند. ضرایب صریح "
        "یا بذر فقط برای تست است.\n"
        "مثال: sh = vss('split', 5, 2, 3, 23, 11, 2, [3]); "
        "ok = vss('verify', 1, sh.y{1}, sh.commitments, 23, 2); "
        "out = vss('combine', [1 3], {sh.y{1}, sh.y{3}}, 11);",
        (-1, 1), "رمزنگاری و امنیت داده")}
