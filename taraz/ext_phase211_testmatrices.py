"""Phase 211: gallery / hadamard / pascal / magic test matrices."""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    multi_out = H["multi_out"]

    def err(msg):
        raise EvalError(msg)

    def num(name, v):
        if text_of(v) is not None:
            err(f"{name}: ورودی عددی می‌خواهد، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2:
            err(f"{name}: ورودی باید ماتریس عددی دوبعدی باشد")
        return a

    def real(name, v):
        a = num(name, v)
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: ورودی باید حقیقی باشد")
            a = a.real
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: ورودی باید متناهی باشد (NaN و Inf نه)")
        return a

    def pos_int(name, v, what="n"):
        a = real(name, v)
        if a.size != 1:
            err(f"{name}: {what} عدد صحیح اسکالر است")
        x = float(a.ravel()[0])
        if x != int(x) or x < 1:
            err(f"{name}: {what} عدد صحیح مثبت است")
        return int(x)

    def scalar(name, v, what):
        a = real(name, v)
        if a.size != 1:
            err(f"{name}: {what} اسکالر است")
        return float(a.ravel()[0])

    def vec(name, v, what):
        a = real(name, v)
        if a.size == 0 or min(a.shape) != 1:
            err(f"{name}: {what} بردار ناتهی است")
        return a.ravel().astype(float)

    # ---------------------------------------------------------- hadamard
    def _sylvester(n):
        h = np.array([[1.0]])
        while h.shape[0] < n:
            h = np.block([[h, h], [h, -h]])
        return h

    def _paley(q):
        # q prime, q = 3 (mod 4): order q+1 Hadamard matrix.
        def legendre(x):
            x %= q
            if x == 0:
                return 0
            return 1 if pow(x, (q - 1) // 2, q) == 1 else -1
        Q = np.array([[legendre(j - i) for j in range(q)]
                      for i in range(q)], dtype=float)
        h = np.ones((q + 1, q + 1))
        h[1:, 0] = -1.0
        h[1:, 1:] = Q + np.eye(q)
        return h

    def hadamard(it, a):
        if len(a) != 1:
            err("hadamard یک ورودی می‌خواهد: H = hadamard(n)")
        n = pos_int("hadamard", a[0])
        if n == 1:
            return np.array([[1.0]])
        if n & (n - 1) == 0:
            return _sylvester(n)
        for q in (11, 19):
            if n == q + 1:
                return _paley(q)
            if n % (q + 1) == 0:
                m = n // (q + 1)
                if m & (m - 1) == 0:
                    return np.kron(_sylvester(m), _paley(q))
        err("hadamard: n باید توان 2 باشد یا 12 یا 20 یا حاصل‌ضرب "
            "آن‌ها در توان 2 (شرط لازم هادامارد)")

    # ------------------------------------------------------------ pascal
    def pascal(it, a):
        if len(a) not in (1, 2):
            err("pascal یک یا دو ورودی می‌خواهد: P = pascal(n) یا "
                "pascal(n, k) با k برابر 0 و 1 و 2")
        n = pos_int("pascal", a[0])
        if n > 200:
            err("pascal: n حداکثر 200 است (درایه‌ها از حد double "
                "می‌گذرند)")
        kind = 0
        if len(a) == 2:
            kind = pos_int("pascal", a[1], "k") if \
                scalar("pascal", a[1], "k") != 0 else 0
            if kind not in (0, 1, 2):
                err("pascal: k یکی از 0 (متقارن) و 1 (پایین‌مثلثی) "
                    "و 2 (بالامثلثی) است")
        # Pascal recurrence in float; exact while entries < 2^53.
        lower = np.zeros((n, n))
        for i in range(n):
            lower[i, 0] = 1.0
            for j in range(1, i + 1):
                lower[i, j] = lower[i - 1, j - 1] + lower[i - 1, j] \
                    if j < i else 1.0
        if kind == 1:
            return lower
        if kind == 2:
            return lower.T.copy()
        return lower @ lower.T

    # ------------------------------------------------------------- magic
    def magic(it, a):
        if len(a) != 1:
            err("magic یک ورودی می‌خواهد: M = magic(n)")
        n = pos_int("magic", a[0])
        if n == 2:
            err("magic: مربع جادویی 2 در 2 با درایه‌های 1 تا 4 "
                "وجود ندارد")
        if n == 1:
            return np.array([[1.0]])
        if n % 2 == 1:
            m = np.zeros((n, n), dtype=int)
            i, j = 0, n // 2
            for k in range(1, n * n + 1):
                m[i, j] = k
                ni, nj = (i - 1) % n, (j + 1) % n
                if m[ni, nj]:
                    i = (i + 1) % n
                else:
                    i, j = ni, nj
            return m.astype(float)
        if n % 4 == 0:
            m = np.arange(1, n * n + 1).reshape(n, n)
            mask = np.zeros((n, n), dtype=bool)
            for i in range(n):
                for j in range(n):
                    mask[i, j] = (i % 4 == j % 4) or \
                        ((i % 4) + (j % 4) == 3)
            m[mask] = n * n + 1 - m[mask]
            return m.astype(float)
        # Singly even: LUX method on odd blocks of size n/2.
        half = n // 2
        sub = magic(it, [np.array([[float(half)]])]).astype(int)
        u = half * half
        # LUX letter grid: rows of L, one row of U, rows of X.
        k = (half - 1) // 2
        letters = [["L"] * half for _ in range(k + 1)]
        letters.append(["U"] * half)
        letters += [["X"] * half for _ in range(half - k - 2)]
        # swap the middle L with the U below it
        letters[k][k], letters[k + 1][k] = "U", "L"
        # 2x2 pattern per letter (values 1..4 within the block)
        pat = {"L": [[4, 1], [2, 3]],
               "U": [[1, 4], [2, 3]],
               "X": [[1, 4], [3, 2]]}
        m = np.zeros((n, n), dtype=int)
        for bi in range(half):
            for bj in range(half):
                letter = letters[bi][bj]
                base = 4 * (sub[bi, bj] - 1)
                m[2 * bi:2 * bi + 2, 2 * bj:2 * bj + 2] = \
                    base + np.array(pat[letter])
        return m.astype(float)

    # ----------------------------------------------------------- gallery
    def _need(name, args, counts, usage):
        if len(args) not in counts:
            err(f"gallery('{name}', ...): {usage}")

    def gallery(it, a):
        if not a:
            err("gallery دست‌کم نام ماتریس می‌خواهد: "
                "A = gallery('frank', n)")
        name = text_of(a[0])
        if name is None:
            err("gallery: ورودی نخست نام ماتریس است، مانند "
                "gallery('magic', 3)؛ برای فهرست نام‌ها "
                "gallery('list') را بزن")
        name = name.strip().lower()
        args = list(a[1:])
        if name == "list":
            return ("ماتریس‌های gallery: binomial cauchy chebvand chow circul "
                    "clement compar condex cycol dorr dramadah "
                    "fiedler forsythe frank gearmat grcar hanowa "
                    "gcdmat house invhess invol ipjfact jordbloc kahan "
                    "kms krylov lauchli lehmer lesp lotkin minij "
                    "leslie moler neumann orthog parter pei poisson "
                    "prolate redheff riemann ris sampling smoke "
                    "toeppd toeppen tridiag triw wilk wilson")
        if name == "magic":
            _need(name, args, (1,), "gallery('magic', n)")
            return magic(it, args)
        if name == "cauchy":
            _need(name, args, (1, 2), "gallery('cauchy', x[, y])")
            xa = real("gallery", args[0])
            x = np.arange(1, int(xa.ravel()[0]) + 1, dtype=float) \
                if xa.size == 1 else vec("gallery", args[0], "x")
            if len(args) == 2:
                ya = real("gallery", args[1])
                y = np.arange(1, int(ya.ravel()[0]) + 1,
                              dtype=float) if ya.size == 1 else \
                    vec("gallery", args[1], "y")
            else:
                y = x
            if len(x) != len(y):
                err("gallery('cauchy'): x و y هم‌طول‌اند")
            d = x[:, None] + y[None, :]
            if np.any(d == 0):
                err("gallery('cauchy'): x(i)+y(j) نباید صفر شود")
            return 1.0 / d
        if name == "circul":
            _need(name, args, (1,), "gallery('circul', v)")
            va = real("gallery", args[0])
            v = np.arange(1, int(va.ravel()[0]) + 1, dtype=float) \
                if va.size == 1 else vec("gallery", args[0], "v")
            n = len(v)
            idx = (np.arange(n)[None, :] - np.arange(n)[:, None]) % n
            return v[idx]
        if name == "clement":
            _need(name, args, (1, 2), "gallery('clement', n[, k])")
            n = pos_int("gallery", args[0])
            k = int(scalar("gallery", args[1], "k")) \
                if len(args) == 2 else 0
            if k not in (0, 1):
                err("gallery('clement'): k برابر 0 یا 1 است")
            m = np.zeros((n, n))
            for i in range(n - 1):
                if k == 1:
                    m[i, i + 1] = m[i + 1, i] = \
                        math.sqrt((i + 1) * (n - 1 - i))
                else:
                    m[i, i + 1] = n - 1 - i
                    m[i + 1, i] = i + 1
            return m
        if name == "fiedler":
            _need(name, args, (1,), "gallery('fiedler', v)")
            va = real("gallery", args[0])
            v = np.arange(1, int(va.ravel()[0]) + 1, dtype=float) \
                if va.size == 1 else vec("gallery", args[0], "v")
            return np.abs(v[:, None] - v[None, :])
        if name == "frank":
            _need(name, args, (1, 2), "gallery('frank', n[, k])")
            n = pos_int("gallery", args[0])
            k = int(scalar("gallery", args[1], "k")) \
                if len(args) == 2 else 0
            if k not in (0, 1):
                err("gallery('frank'): k برابر 0 یا 1 است")
            m = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if j == i - 1:
                        m[i, j] = n - i
                    elif j >= i:
                        m[i, j] = n - j
            return np.flipud(m.T).copy() if k == 1 else m
        if name == "grcar":
            _need(name, args, (1, 2), "gallery('grcar', n[, k])")
            n = pos_int("gallery", args[0])
            kk = int(scalar("gallery", args[1], "k")) \
                if len(args) == 2 else 3
            if kk < 0:
                err("gallery('grcar'): k نامنفی است")
            m = np.eye(n)
            for k in range(1, kk + 1):
                m += np.diag(np.ones(n - k), k) if n > k else 0
            if n > 1:
                m += np.diag(-np.ones(n - 1), -1)
            return m
        if name == "hanowa":
            _need(name, args, (1, 2), "gallery('hanowa', n[, d])")
            n = pos_int("gallery", args[0])
            d = scalar("gallery", args[1], "d") if len(args) == 2 \
                else -1.0
            if n % 2:
                err("gallery('hanowa'): n باید زوج باشد")
            half = n // 2
            m = np.zeros((n, n))
            m[:half, :half] = d * np.eye(half)
            m[half:, half:] = d * np.eye(half)
            m[:half, half:] = -np.diag(
                np.arange(1, half + 1, dtype=float))
            m[half:, :half] = np.diag(
                np.arange(1, half + 1, dtype=float))
            return m
        if name == "invol":
            _need(name, args, (1,), "gallery('invol', n)")
            n = pos_int("gallery", args[0])
            i = np.arange(1, n + 1)
            m = 1.0 / (i[:, None] + i[None, :] - 1)
            d = -float(n)
            m[:, 0] = d * m[:, 0]
            for r in range(1, n):
                d = -(n + r) * (n - r) * d / (r * r)
                m[r, :] = d * m[r, :]
            return m
        if name == "kms":
            _need(name, args, (1, 2), "gallery('kms', n[, rho])")
            n = pos_int("gallery", args[0])
            rho = scalar("gallery", args[1], "rho") \
                if len(args) == 2 else 0.5
            idx = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
            return rho ** idx
        if name == "lehmer":
            _need(name, args, (1,), "gallery('lehmer', n)")
            n = pos_int("gallery", args[0])
            i = np.arange(1, n + 1)
            return np.minimum(i[:, None], i[None, :]) / \
                np.maximum(i[:, None], i[None, :])
        if name == "lotkin":
            _need(name, args, (1,), "gallery('lotkin', n)")
            n = pos_int("gallery", args[0])
            i = np.arange(1, n + 1)
            m = 1.0 / (i[:, None] + np.arange(n)[None, :])
            m[0, :] = 1.0
            return m
        if name == "minij":
            _need(name, args, (1,), "gallery('minij', n)")
            n = pos_int("gallery", args[0])
            i = np.arange(1, n + 1)
            return np.minimum(i[:, None], i[None, :]).astype(float)
        if name == "moler":
            _need(name, args, (1, 2), "gallery('moler', n[, alpha])")
            n = pos_int("gallery", args[0])
            alpha = scalar("gallery", args[1], "alpha") \
                if len(args) == 2 else -1.0
            u = np.eye(n) + alpha * np.triu(np.ones((n, n)), 1)
            return u.T @ u
        if name == "orthog":
            _need(name, args, (1, 2), "gallery('orthog', n[, k])")
            n = pos_int("gallery", args[0])
            k = int(scalar("gallery", args[1], "k")) \
                if len(args) == 2 else 1
            i, j = np.meshgrid(np.arange(1, n + 1),
                               np.arange(1, n + 1), indexing="ij")
            if k == 1:
                return np.sqrt(2.0 / (n + 1)) * np.sin(
                    i * j * np.pi / (n + 1))
            if k == 2:
                return 2.0 / math.sqrt(2 * n + 1) * np.sin(
                    2 * i * j * np.pi / (2 * n + 1))
            if k == 3:
                return np.exp(2j * np.pi * (i - 1) * (j - 1) / n) \
                    / math.sqrt(n)
            if k == 4:
                m = np.zeros((n, n))
                m[0, :] = 1.0 / math.sqrt(n)
                for r in range(2, n + 1):
                    m[r - 1, :r - 1] = 1.0 / math.sqrt(r * (r - 1))
                    m[r - 1, r - 1] = -(r - 1) / math.sqrt(
                        r * (r - 1))
                return m
            if k == 5:
                t = 2 * np.pi * (i - 1) * (j - 1) / n
                return (np.sin(t) + np.cos(t)) / math.sqrt(n)
            if k == 6:
                return np.sqrt(2.0 / n) * np.cos(
                    (i - 0.5) * (j - 0.5) * np.pi / n)
            if k == -1:
                if n < 2:
                    err("gallery('orthog', n, -1): n دست‌کم 2 است")
                return np.cos((i - 1) * (j - 1) * np.pi / (n - 1))
            if k == -2:
                return np.cos((i - 1) * (j - 0.5) * np.pi / n)
            err("gallery('orthog'): k یکی از 1 تا 6 و -1 و -2 است")
        if name == "parter":
            _need(name, args, (1,), "gallery('parter', n)")
            n = pos_int("gallery", args[0])
            i = np.arange(1, n + 1)
            d = i[:, None] - i[None, :] + 0.5
            return 1.0 / d
        if name == "pei":
            _need(name, args, (1, 2), "gallery('pei', n[, alpha])")
            n = pos_int("gallery", args[0])
            alpha = scalar("gallery", args[1], "alpha") \
                if len(args) == 2 else 1.0
            return np.ones((n, n)) + alpha * np.eye(n)
        if name == "poisson":
            _need(name, args, (1,), "gallery('poisson', n)")
            n = pos_int("gallery", args[0])
            if n == 1:
                return np.array([[4.0]])
            t = 2 * np.eye(n) - np.diag(np.ones(n - 1), 1) \
                - np.diag(np.ones(n - 1), -1)
            return np.kron(np.eye(n), t) + np.kron(t, np.eye(n))
        if name == "prolate":
            _need(name, args, (1, 2), "gallery('prolate', n[, w])")
            n = pos_int("gallery", args[0])
            w = scalar("gallery", args[1], "w") if len(args) == 2 \
                else 0.25
            if not 0 < w < 0.5:
                err("gallery('prolate'): w میان 0 و 0.5 است")
            i = np.arange(n)
            d = (i[:, None] - i[None, :]).astype(float)
            m = np.where(d == 0, 2 * w,
                         np.sin(2 * np.pi * w * d) / (np.pi * d))
            return m
        if name == "redheff":
            _need(name, args, (1,), "gallery('redheff', n)")
            n = pos_int("gallery", args[0])
            i = np.arange(1, n + 1)
            m = ((i[None, :] % i[:, None]) == 0).astype(float)
            m[:, 0] = 1.0
            return m
        if name == "riemann":
            _need(name, args, (1,), "gallery('riemann', n)")
            n = pos_int("gallery", args[0])
            m = np.zeros((n, n))
            for r in range(2, n + 2):
                for c in range(2, n + 2):
                    m[r - 2, c - 2] = r - 1 if c % r == 0 else -1
            return m
        if name == "ris":
            _need(name, args, (1,), "gallery('ris', n)")
            n = pos_int("gallery", args[0])
            i = np.arange(1, n + 1)
            return 0.5 / (n - i[:, None] - i[None, :] + 1.5)
        if name == "smoke":
            _need(name, args, (1, 2), "gallery('smoke', n[, 1])")
            n = pos_int("gallery", args[0])
            k = int(scalar("gallery", args[1], "k")) \
                if len(args) == 2 else 0
            if k not in (0, 1):
                err("gallery('smoke'): ورودی دوم فقط 1 است")
            m = np.diag(np.ones(n - 1), 1).astype(complex) \
                if n > 1 else np.zeros((1, 1), dtype=complex)
            if n > 1 and k == 0:
                m[n - 1, 0] = 1.0
            roots = np.exp(2j * np.pi * np.arange(n) / n)
            return m + np.diag(roots)
        if name == "toeppd":
            _need(name, args, (1, 2, 3, 4),
                  "gallery('toeppd', n[, m[, w[, theta]]])")
            n = pos_int("gallery", args[0])
            m_ = pos_int("gallery", args[1], "m") \
                if len(args) >= 2 else n
            # Deterministic weights/angles in place of MATLAB's
            # rand defaults, so runs are reproducible.
            w = vec("gallery", args[2], "w") if len(args) >= 3 \
                else np.ones(m_) / m_
            theta = vec("gallery", args[3], "theta") \
                if len(args) == 4 else \
                (np.arange(m_) + 0.5) / (2 * m_)
            if len(w) != m_ or len(theta) != m_:
                err("gallery('toeppd'): w و theta هر یک m درایه "
                    "دارند")
            if np.any(w < 0):
                err("gallery('toeppd'): وزن‌ها w نامنفی‌اند تا "
                    "ماتریس نیمه‌معین مثبت بماند")
            d = (np.arange(n)[:, None]
                 - np.arange(n)[None, :]).astype(float)
            m = np.zeros((n, n))
            for wk, tk in zip(w, theta):
                m += wk * np.cos(2 * np.pi * tk * d)
            return m
        if name == "tridiag":
            if len(args) == 1:
                n = pos_int("gallery", args[0])
                return (2 * np.eye(n)
                        - np.diag(np.ones(n - 1), 1)
                        - np.diag(np.ones(n - 1), -1)) if n > 1 \
                    else np.array([[2.0]])
            if len(args) == 4:
                n = pos_int("gallery", args[0])
                c = scalar("gallery", args[1], "c")
                d = scalar("gallery", args[2], "d")
                e = scalar("gallery", args[3], "e")
                m = d * np.eye(n)
                if n > 1:
                    m += np.diag(np.full(n - 1, c), -1)
                    m += np.diag(np.full(n - 1, e), 1)
                return m
            _need(name, args, (3,),
                  "gallery('tridiag', x, y, z) یا (n) یا "
                  "(n, c, d, e)")
            x = vec("gallery", args[0], "x")
            y = vec("gallery", args[1], "y")
            z = vec("gallery", args[2], "z")
            n = len(y)
            if len(x) != n - 1 or len(z) != n - 1:
                err("gallery('tridiag'): x و z هر یک n-1 درایه "
                    "دارند و y دارای n درایه است")
            return np.diag(y) + np.diag(x, -1) + np.diag(z, 1)
        if name == "triw":
            _need(name, args, (1, 2, 3),
                  "gallery('triw', n[, alpha[, k]])")
            dims = vec("gallery", args[0], "ابعاد")
            if len(dims) == 1:
                rows = cols = int(dims[0])
            elif len(dims) == 2:
                rows, cols = int(dims[0]), int(dims[1])
            else:
                err("gallery('triw'): ابعاد n یا [m n] است")
            if rows < 1 or cols < 1:
                err("gallery('triw'): ابعاد مثبت‌اند")
            alpha = scalar("gallery", args[1], "alpha") \
                if len(args) >= 2 else -1.0
            k = int(scalar("gallery", args[2], "k")) \
                if len(args) == 3 else cols
            if k < 0:
                err("gallery('triw'): k نامنفی است")
            m = np.zeros((rows, cols))
            for i in range(rows):
                for j in range(cols):
                    if i == j:
                        m[i, j] = 1.0
                    elif 0 < j - i <= k:
                        m[i, j] = alpha
            return m
        if name == "chebvand":
            _need(name, args, (1, 2),
                  "gallery('chebvand', p) یا (m, p)")
            if len(args) == 2:
                m_ = pos_int("gallery", args[0], "m")
                pa = real("gallery", args[1])
                x = np.linspace(0, 1, int(pa.ravel()[0])) \
                    if pa.size == 1 else vec("gallery", args[1], "p")
            else:
                pa = real("gallery", args[0])
                x = np.linspace(0, 1, int(pa.ravel()[0])) \
                    if pa.size == 1 else vec("gallery", args[0], "p")
                m_ = len(x)
            if np.any(np.abs(x) > 1):
                err("gallery('chebvand'): نقطه‌ها در [-1, 1] اند")
            theta = np.arccos(np.clip(x, -1, 1))
            return np.cos(np.outer(np.arange(m_), theta))
        if name == "compar":
            _need(name, args, (1, 2), "gallery('compar', A[, k])")
            A = real("gallery", args[0])
            k = int(scalar("gallery", args[1], "k")) \
                if len(args) == 2 else 0
            if k == 0:
                m = -np.abs(A)
                np.fill_diagonal(m, np.abs(np.diag(A)))
                return m
            if k == 1:
                m = np.zeros_like(A)
                for i in range(A.shape[0]):
                    off = [abs(A[i, j]) for j in range(A.shape[1])
                           if j != i]
                    m[i, :] = -max(off) if off else 0.0
                    m[i, i] = abs(A[i, i])
                return m
            err("gallery('compar'): k برابر 0 یا 1 است")
        if name == "condex":
            _need(name, args, (1, 2, 3),
                  "gallery('condex', n[, k[, theta]])")
            n = pos_int("gallery", args[0])
            k = int(scalar("gallery", args[1], "k")) \
                if len(args) >= 2 else 1
            theta = scalar("gallery", args[2], "theta") \
                if len(args) == 3 else 100.0
            if k not in (1, 2, 3, 4):
                err("gallery('condex'): k میان 1 تا 4 است")
            m = np.eye(n)
            if n > 1:
                m[0, 1] = theta
            if k >= 2 and n > 2:
                m[1, 2] = theta
            if k >= 3 and n > 1:
                m[-1, 0] = 1.0
            if k == 4 and n > 2:
                m[2, 0] = 1.0
            return m
        if name == "cycol":
            _need(name, args, (1, 2), "gallery('cycol', [m n][, k])")
            dims = vec("gallery", args[0], "ابعاد")
            if len(dims) == 1:
                m_ = n = int(dims[0])
            elif len(dims) == 2:
                m_, n = int(dims[0]), int(dims[1])
            else:
                err("gallery('cycol'): ابعاد [m n] است")
            k = int(scalar("gallery", args[1], "k")) \
                if len(args) == 2 else max(1, round(n / 4))
            if m_ < 1 or n < 1 or k < 1:
                err("gallery('cycol'): ابعاد و k مثبت‌اند")
            rng = np.random.default_rng(0)
            base = rng.standard_normal((m_, k))
            return base[:, np.arange(n) % k]
        if name == "dorr":
            _need(name, args, (1, 2), "gallery('dorr', n[, theta])")
            n = pos_int("gallery", args[0])
            theta = scalar("gallery", args[1], "theta") \
                if len(args) == 2 else 0.01
            if theta <= 0:
                err("gallery('dorr'): theta مثبت است")
            h = 1.0 / (n + 1)
            m = np.zeros((n, n))
            for i in range(1, n + 1):
                if i <= (n + 1) // 2:
                    m[i - 1, i - 1] = theta / h ** 2 + 0.5 / (i * h)
                    if i > 1:
                        m[i - 1, i - 2] = -theta / h ** 2
                    if i < n:
                        m[i - 1, i] = -theta / h ** 2 - 0.5 / (i * h)
                else:
                    m[i - 1, i - 1] = theta / h ** 2 - 0.5 / (i * h)
                    if i > 1:
                        m[i - 1, i - 2] = -theta / h ** 2 + 0.5 / (i * h)
                    if i < n:
                        m[i - 1, i] = -theta / h ** 2
            if it._nout_stack[-1] >= 3:
                sub = np.diag(m, -1).reshape(-1, 1)
                dia = np.diag(m).reshape(-1, 1)
                sup = np.diag(m, 1).reshape(-1, 1)
                return multi_out(it, [sub, dia, sup])
            return m
        if name == "dramadah":
            _need(name, args, (1, 2), "gallery('dramadah', n[, k])")
            n = pos_int("gallery", args[0])
            k = int(scalar("gallery", args[1], "k")) \
                if len(args) == 2 else 1
            if k not in (1, 2, 3):
                err("gallery('dramadah'): k میان 1 تا 3 است")
            def toeplitz(c, r):
                return np.array(
                    [[c[i - j] if i >= j else r[j - i]
                      for j in range(n)] for i in range(n)],
                    dtype=float)
            if k == 1:
                c = np.ones(n)
                for i in range(1, n, 4):
                    c[i:i + 2] = 0.0
                r = np.zeros(n)
                r[:min(4, n)] = [1, 1, 0, 1][:min(4, n)]
                return toeplitz(c, r)
            if k == 2:
                c = np.zeros(n)
                c[0] = 1.0
                r = np.ones(n)
                r[2::2] = 0.0
                return toeplitz(c, r)
            c = np.array([1.0 if i % 2 == 0 else 0.0
                          for i in range(n)])
            r = np.zeros(n)
            r[:min(2, n)] = 1.0
            return toeplitz(c, r)
        if name == "forsythe":
            _need(name, args, (1, 2, 3),
                  "gallery('forsythe', n[, alpha[, lambda]])")
            n = pos_int("gallery", args[0])
            alpha = scalar("gallery", args[1], "alpha") \
                if len(args) >= 2 else math.sqrt(np.finfo(float).eps)
            lam = scalar("gallery", args[2], "lambda") \
                if len(args) == 3 else 0.0
            m = lam * np.eye(n)
            if n > 1:
                m += np.diag(np.ones(n - 1), 1)
                m[n - 1, 0] = alpha
            return m
        if name == "gearmat":
            _need(name, args, (1, 2, 3),
                  "gallery('gearmat', n[, i[, j]])")
            n = pos_int("gallery", args[0])
            gi = int(scalar("gallery", args[1], "i")) \
                if len(args) >= 2 else n
            gj = int(scalar("gallery", args[2], "j")) \
                if len(args) == 3 else -n
            if gi == 0 or gj == 0 or abs(gi) > n or abs(gj) > n:
                err("gallery('gearmat'): i و j ناصفر و قدرمطلقشان "
                    "حداکثر n است")
            m = np.zeros((n, n))
            if n > 1:
                m += np.diag(np.ones(n - 1), 1)
                m += np.diag(np.ones(n - 1), -1)
            m[0, abs(gi) - 1] += math.copysign(1, gi)
            m[n - 1, n - abs(gj)] += math.copysign(1, gj)
            return m
        if name == "house":
            _need(name, args, (1, 2), "gallery('house', x[, k])")
            x = vec("gallery", args[0], "x")
            k = int(scalar("gallery", args[1], "k")) \
                if len(args) == 2 else 0
            if k not in (0, 1, 2):
                err("gallery('house'): k یکی از 0 و 1 و 2 است")
            n = len(x)
            normx = float(np.linalg.norm(x))
            if normx == 0:
                v = np.zeros(n)
                return multi_out(it, [v.reshape(-1, 1),
                                      np.array([[1.0]]),
                                      np.array([[0.0]])])
            sgn = 1.0 if k == 2 else \
                (math.copysign(1, x[0]) if x[0] != 0 else 1.0)
            s_val = -sgn * normx if k == 0 else sgn * normx
            v = x.copy()
            v[0] -= s_val
            vv = float(v @ v)
            beta = 2.0 / vv if vv > 0 else 0.0
            if vv == 0:
                v = np.zeros(n)
                beta = 1.0
                s_val = x[0]
            return multi_out(it, [v.reshape(-1, 1),
                                  np.array([[beta]]),
                                  np.array([[s_val]])])
        if name == "invhess":
            _need(name, args, (1, 2), "gallery('invhess', x[, y])")
            xa = real("gallery", args[0])
            x = np.arange(1, int(xa.ravel()[0]) + 1, dtype=float) \
                if xa.size == 1 else vec("gallery", args[0], "x")
            n = len(x)
            y = vec("gallery", args[1], "y") if len(args) == 2 \
                else -x[:n - 1]
            if len(y) != n - 1:
                err("gallery('invhess'): y دارای n-1 درایه است")
            head = np.concatenate([[1.0], y])
            m = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    m[i, j] = x[j] if j <= i else head[i]
            return m
        if name == "ipjfact":
            _need(name, args, (1, 2), "gallery('ipjfact', n[, k])")
            n = pos_int("gallery", args[0])
            k = int(scalar("gallery", args[1], "k")) \
                if len(args) == 2 else 0
            if k not in (0, 1):
                err("gallery('ipjfact'): k برابر 0 یا 1 است")
            if k == 0 and 2 * n > 170:
                err("gallery('ipjfact'): (i+j)! از حد double "
                    "می‌گذرد؛ n کوچک‌تر بده یا k=1")
            i = np.arange(1, n + 1)
            sums = i[:, None] + i[None, :]
            fact = np.array([math.factorial(int(t))
                             for t in range(2 * n + 1)], dtype=float)
            m = fact[sums] if k == 0 else 1.0 / fact[sums]
            return multi_out(it, [m, np.array(
                [[float(np.linalg.det(m))]])])
        if name == "jordbloc":
            _need(name, args, (1, 2),
                  "gallery('jordbloc', n[, lambda])")
            n = pos_int("gallery", args[0])
            lam = scalar("gallery", args[1], "lambda") \
                if len(args) == 2 else 1.0
            m = lam * np.eye(n)
            if n > 1:
                m += np.diag(np.ones(n - 1), 1)
            return m
        if name == "kahan":
            _need(name, args, (1, 2, 3),
                  "gallery('kahan', n[, theta[, pert]])")
            dims = vec("gallery", args[0], "ابعاد")
            if len(dims) == 1:
                rows = cols = int(dims[0])
            elif len(dims) == 2:
                rows, cols = int(dims[0]), int(dims[1])
            else:
                err("gallery('kahan'): ابعاد n یا [m n] است")
            theta = scalar("gallery", args[1], "theta") \
                if len(args) >= 2 else 1.2
            pert = scalar("gallery", args[2], "pert") \
                if len(args) == 3 else 25.0
            if not 0 < theta < math.pi:
                err("gallery('kahan'): theta میان 0 و pi است")
            s_, c_ = math.sin(theta), math.cos(theta)
            m = np.zeros((rows, cols))
            for i in range(rows):
                for j in range(cols):
                    if i == j:
                        m[i, j] = s_ ** i
                    elif j > i:
                        m[i, j] = -c_ * s_ ** i
            eps = np.finfo(float).eps
            for i in range(min(rows, cols)):
                m[i, i] += pert * eps * (cols - i)
            return m
        if name == "krylov":
            _need(name, args, (1, 2, 3),
                  "gallery('krylov', A[, x[, j]])")
            A = real("gallery", args[0])
            if A.shape[0] != A.shape[1]:
                err("gallery('krylov'): A مربعی است")
            n = A.shape[0]
            x = vec("gallery", args[1], "x") if len(args) >= 2 \
                else np.ones(n)
            j = pos_int("gallery", args[2], "j") \
                if len(args) == 3 else n
            if len(x) != n:
                err("gallery('krylov'): طول x برابر مرتبهٔ A است")
            cols = []
            v = x.copy()
            for _ in range(j):
                cols.append(v.copy())
                v = A @ v
            return np.column_stack(cols)
        if name == "lauchli":
            _need(name, args, (1, 2), "gallery('lauchli', n[, mu])")
            n = pos_int("gallery", args[0])
            mu = scalar("gallery", args[1], "mu") \
                if len(args) == 2 else math.sqrt(np.finfo(float).eps)
            m = np.zeros((n + 1, n))
            m[0, :] = 1.0
            m[1:, :] = mu * np.eye(n)
            return m
        if name == "lesp":
            _need(name, args, (1,), "gallery('lesp', n)")
            n = pos_int("gallery", args[0])
            m = np.diag(-(2 * np.arange(1, n + 1) + 3.0))
            if n > 1:
                m += np.diag(np.arange(2, n + 1, dtype=float), 1)
                m += np.diag(1.0 / np.arange(2, n + 1), -1)
            return m
        if name == "neumann":
            _need(name, args, (1,),
                  "gallery('neumann', n) با n مربع کامل یا [r c]")
            dims = vec("gallery", args[0], "ابعاد")
            if len(dims) == 1:
                total = int(dims[0])
                side = int(round(math.sqrt(total)))
                if side * side != total or total < 1:
                    err("gallery('neumann'): n مربع کامل است یا "
                        "ابعاد شبکه [r c] بده")
                rows = cols = side
            elif len(dims) == 2:
                rows, cols = int(dims[0]), int(dims[1])
                if rows < 1 or cols < 1:
                    err("gallery('neumann'): ابعاد شبکه مثبت‌اند")
            else:
                err("gallery('neumann'): n مربع کامل یا [r c] است")
            total = rows * cols
            m = np.zeros((total, total))
            for r in range(rows):
                for c in range(cols):
                    idx = r * cols + c
                    deg = 0
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < rows and 0 <= cc < cols:
                            m[idx, rr * cols + cc] = -1.0
                            deg += 1
                    m[idx, idx] = float(deg)
            return m
        if name == "sampling":
            _need(name, args, (1,), "gallery('sampling', x) یا (n)")
            xa = real("gallery", args[0])
            x = np.arange(1, int(xa.ravel()[0]) + 1, dtype=float) \
                if xa.size == 1 else vec("gallery", args[0], "x")
            n = len(x)
            if len(np.unique(x)) != n:
                err("gallery('sampling'): درایه‌های x متمایزند")
            m = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i != j:
                        m[i, j] = x[i] / (x[i] - x[j])
            for j in range(n):
                m[j, j] = np.sum(m[:, j]) - m[j, j]
            return m
        if name == "wilk":
            _need(name, args, (1,), "gallery('wilk', n)")
            n = pos_int("gallery", args[0])
            if n not in (3, 4, 5, 21):
                err("gallery('wilk'): n یکی از 3 و 4 و 5 و 21 است")
            if n == 3:
                return np.array([[1.0, 1, 0], [1, 0, 1], [0, 1, 1]])
            if n == 4:
                return np.array(
                    [[1.0, 1, 0, 0], [1, 0, 1, 0],
                     [0, 1, 0, 1], [0, 0, 1, 1]])
            if n == 5:
                return np.array(
                    [[1.0, 1, 0, 0, 0], [1, 0, 1, 0, 0],
                     [0, 1, 0, 1, 0], [0, 0, 1, 0, 1],
                     [0, 0, 0, 1, 1]])
            m = np.zeros((21, 21))
            for i in range(21):
                m[i, i] = abs(10 - i) if i != 10 else 0.0
                if i < 20:
                    m[i, i + 1] = 1.0
                    m[i + 1, i] = 1.0
            return m
        if name == "wilson":
            _need(name, args, (0,), "gallery('wilson')")
            return np.array([[5.0, 7, 6, 5], [7, 10, 8, 7],
                             [6, 8, 10, 9], [5, 7, 9, 10]])
        if name == "binomial":
            _need(name, args, (1,), "gallery('binomial', n)")
            n = pos_int("gallery", args[0])
            # A(i,j) = (-1)^(i+j) C(i+j-2, i-1) C(n, i) ... built
            # as Pascal conjugation so A^2 = 2^(n-1) I exactly:
            from math import comb
            lower = np.array(
                [[comb(i, j) if j <= i else 0 for j in range(n)]
                 for i in range(n)], dtype=float)
            signs = np.diag([(-1.0) ** i for i in range(n)])
            a_mat = lower @ signs @ np.linalg.inv(lower)
            return a_mat * (2.0 ** ((n - 1) / 2))
        if name == "chow":
            _need(name, args, (1, 2, 3),
                  "gallery('chow', n[, alpha[, delta]])")
            n = pos_int("gallery", args[0])
            alpha = scalar("gallery", args[1], "alpha") \
                if len(args) >= 2 else 1.0
            delta = scalar("gallery", args[2], "delta") \
                if len(args) == 3 else 0.0
            i = np.arange(1, n + 1)
            power = i[:, None] - i[None, :] + 1
            m = np.where(power >= 0, alpha ** np.maximum(power, 0),
                         0.0)
            return m + delta * np.eye(n)
        if name == "gcdmat":
            _need(name, args, (1,), "gallery('gcdmat', n)")
            n = pos_int("gallery", args[0])
            return np.array(
                [[math.gcd(i, j) for j in range(1, n + 1)]
                 for i in range(1, n + 1)], dtype=float)
        if name == "leslie":
            _need(name, args, (1, 2),
                  "gallery('leslie', a, b) یا (n)")
            if len(args) == 1:
                n = pos_int("gallery", args[0])
                a_vec = np.ones(n)
                b_vec = np.ones(max(n - 1, 0))
            else:
                a_vec = vec("gallery", args[0], "a")
                b_vec = vec("gallery", args[1], "b")
                n = len(a_vec)
                if len(b_vec) != n - 1:
                    err("gallery('leslie'): b دارای n-1 درایه است")
                if np.any(a_vec < 0) or np.any(b_vec <= 0) \
                        or np.any(b_vec > 1):
                    err("gallery('leslie'): a نامنفی و b در (0, 1] "
                        "است")
            m = np.zeros((n, n))
            m[0, :] = a_vec
            if n > 1:
                m += np.diag(b_vec, -1)
            return m
        if name == "toeppen":
            _need(name, args, (1, 2, 3, 4, 5, 6),
                  "gallery('toeppen', n[, a, b, c, d, e])")
            n = pos_int("gallery", args[0])
            vals = [1.0, -10.0, 0.0, 10.0, 1.0]
            for t in range(len(args) - 1):
                vals[t] = scalar("gallery", args[t + 1], "ضریب")
            m = np.zeros((n, n))
            for offset, val in zip((-2, -1, 0, 1, 2), vals):
                if abs(offset) < n:
                    m += np.diag(np.full(n - abs(offset), val),
                                 offset)
            return m
        err(f"gallery: ماتریس '{name}' شناخته نیست؛ "
            "gallery('list') فهرست نام‌های پشتیبانی‌شده را می‌دهد")

    cat = "ماتریس و عدد"
    return {
        "gallery": (gallery,
                    "A = gallery(name, ...)  یا  gallery('list')\n"
                    "ماتریس‌های آزمون نام‌دار هایم/متلب برای سنجش "
                    "الگوریتم‌های عددی: cauchy و circul و frank و "
                    "grcar و kms و lehmer و lotkin و minij و moler و "
                    "parter و pei و poisson و prolate و redheff و "
                    "riemann و ris و smoke و toeppd و tridiag و triw "
                    "و چند تای دیگر؛ gallery('list') فهرست کامل "
                    "پشتیبانی‌شده را برمی‌گرداند.\n"
                    "مثال: A = gallery('frank', 4)",
                    (-1, 3), cat),
        "hadamard": (hadamard,
                     "H = hadamard(n)\n"
                     "ماتریس هادامارد n در n با درایه‌های ‎+1 و ‎-1 "
                     "و H*H' = n*I؛ n توان 2 یا 12 یا 20 یا "
                     "حاصل‌ضرب آن‌ها در توان 2 است (ساخت سیلوستر و "
                     "پالی).\n"
                     "مثال: H = hadamard(4)",
                     (1, 1), cat),
        "pascal": (pascal,
                   "P = pascal(n)  یا  pascal(n, k)\n"
                   "ماتریس پاسکال: k=0 (پیش‌فرض) متقارن با درایهٔ "
                   "C(i+j-2, i-1)، k=1 پایین‌مثلثی (عامل چولسکی "
                   "آن) و k=2 ترانهادهٔ آن.\n"
                   "مثال: P = pascal(4)",
                   (-1, 1), cat),
        "magic": (magic,
                  "M = magic(n)\n"
                  "مربع جادویی n در n از 1 تا n^2 که مجموع هر سطر و "
                  "ستون و دو قطرش برابر است؛ n=1 پذیرفته و n=2 "
                  "ناممکن است. هر سه ردهٔ فرد و مضرب 4 و زوجِ "
                  "غیرمضرب 4 (روش LUX) ساخته می‌شود.\n"
                  "مثال: M = magic(3)",
                  (1, 1), cat),
    }
