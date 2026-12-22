"""Phase 275: structured matrices hankel / toeplitz / vander / compan.

gallery already exists in the core, so this phase adds the missing
structured-matrix constructors with MATLAB semantics:
  hankel(c, r)   constant anti-diagonals, first column c, last row r
  toeplitz(c, r) constant diagonals, first column c, first row r
  vander(v)      Vandermonde, columns v.^(n-1) ... v.^0
  compan(p)      companion matrix of polynomial coefficients p
One-argument hankel/toeplitz build the symmetric form from c alone
(zeros past the end of c), as MATLAB does.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vector(v, fname, what):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or min(a.shape) != 1 or a.size == 0:
            raise EvalError(f"{fname}: {what} بردار ناتهی است")
        a = np.asarray(a, dtype=complex) if np.iscomplexobj(a) \
            else np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{fname}: {what} نباید NaN یا Inf داشته باشد")
        return a.ravel()

    def _hankel(it, a):
        if len(a) not in (1, 2):
            raise EvalError("hankel یک یا دو ورودی می‌خواهد: "
                            "H = hankel(c, r)")
        c = _vector(a[0], "hankel", "c")
        if len(a) == 2:
            r = _vector(a[1], "hankel", "r")
            if r[0] != c[-1]:
                raise EvalError(
                    "hankel: r(1) باید با c(end) برابر باشد")
        else:
            r = np.zeros_like(c)
            r[0] = c[-1]
        m, n = len(c), len(r)
        # H[i, j] = seq[i+j] with seq = [c, r[1:]]
        seq = np.concatenate([c, r[1:]])
        idx = np.add.outer(np.arange(m), np.arange(n))
        return seq[idx]

    def _toeplitz(it, a):
        if len(a) not in (1, 2):
            raise EvalError("toeplitz یک یا دو ورودی می‌خواهد: "
                            "T = toeplitz(c, r)")
        c = _vector(a[0], "toeplitz", "c")
        if len(a) == 2:
            r = _vector(a[1], "toeplitz", "r")
            if r[0] != c[0]:
                raise EvalError(
                    "toeplitz: r(1) باید با c(1) برابر باشد")
        else:
            # Symmetric form: r = conj(c) for complex, c for real.
            r = np.conj(c)
        m, n = len(c), len(r)
        # T[i, j] = c[i-j] if i>=j else r[j-i]
        d = np.subtract.outer(np.arange(m), np.arange(n))
        out = np.empty((m, n), dtype=np.result_type(c, r))
        out[d >= 0] = c[d[d >= 0]]
        out[d < 0] = r[-d[d < 0]]
        return out

    def _vander(it, a):
        if len(a) != 1:
            raise EvalError("vander یک ورودی می‌خواهد: V = vander(v)")
        v = _vector(a[0], "vander", "v")
        n = len(v)
        # Columns v.^(n-1), ..., v.^0 (MATLAB order).
        return np.vander(v, N=n, increasing=False)

    def _compan(it, a):
        if len(a) != 1:
            raise EvalError("compan یک ورودی می‌خواهد: C = compan(p)")
        p = _vector(a[0], "compan", "p")
        if len(p) < 2:
            raise EvalError(
                "compan: p دست‌کم دو ضریب می‌خواهد (درجهٔ یک یا بیشتر)")
        if p[0] == 0:
            raise EvalError(
                "compan: ضریب پیشرو p(1) نباید صفر باشد")
        p = p / p[0]
        n = len(p) - 1
        C = np.zeros((n, n), dtype=p.dtype)
        C[0, :] = -p[1:]
        if n > 1:
            C[1:, :-1] = np.eye(n - 1, dtype=p.dtype)
        return C

    cat = "جبر خطی"
    return {
        "hankel": (_hankel,
                   "H = hankel(c, r)\n"
                   "ماتریس هنکل با قطرهای فرعی ثابت: ستون نخست c و سطر "
                   "آخر r است (r(1) باید c(end) باشد)؛ با یک ورودی، "
                   "r با صفر ادامه می‌یابد.\n"
                   "مثال: H = hankel([1 2 3], [3 4 5]);",
                   (-1, 1), cat),
        "toeplitz": (_toeplitz,
                     "T = toeplitz(c, r)\n"
                     "ماتریس توپلیتز با قطرهای ثابت: ستون نخست c و سطر "
                     "نخست r است (r(1) باید c(1) باشد)؛ با یک ورودی، "
                     "فرم هرمیتی متقارن از c ساخته می‌شود.\n"
                     "مثال: T = toeplitz([1 2 3], [1 4 5]);",
                     (-1, 1), cat),
        "vander": (_vander,
                   "V = vander(v)\n"
                   "ماتریس واندرموند گره‌های v: ستون‌ها v.^(n-1) تا "
                   "v.^0 اند، چنان‌که V*p مقدار چندجمله‌ای با ضرایب p "
                   "را در گره‌ها می‌دهد.\n"
                   "مثال: V = vander([1 2 3]);",
                   (1, 1), cat),
        "compan": (_compan,
                   "C = compan(p)\n"
                   "ماتریس همدم چندجمله‌ای با ضرایب p (از درجهٔ بالا به "
                   "پایین): مقادیر ویژهٔ C ریشه‌های چندجمله‌ای‌اند و "
                   "سطر نخست منفی ضرایب نرمال‌شده است.\n"
                   "مثال: C = compan([1 -6 11 -6]);",
                   (1, 1), cat),
    }
