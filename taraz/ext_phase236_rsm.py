"""Phase 236: response surface methodology (second-order model)."""

import itertools


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"rsm: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"rsm: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"rsm: {what} باید ماتریس ناتهی باشد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"rsm: {what} نباید NaN یا Inf داشته باشد")
        return a

    def rsm(it, a):
        if len(a) != 2:
            raise EvalError("rsm دو ورودی می‌خواهد: rsm(X, y)")
        X = _mat(a[0], "X (نقطه‌های طرح، واحد کدشده)")
        y_mat = _mat(a[1], "y (پاسخ‌ها)")
        if min(y_mat.shape) != 1:
            raise EvalError("rsm: y باید بردار باشد")
        y = y_mat.ravel()
        n, k = X.shape
        if y.size != n:
            raise EvalError(
                f"rsm: شمار پاسخ‌ها ({y.size}) با سطرهای X ({n}) "
                "نمی‌خواند")
        if not 1 <= k <= 8:
            raise EvalError("rsm: شمار عامل‌ها k میان 1 و 8 است")
        pairs = list(itertools.combinations(range(k), 2))
        # Design matrix: 1 | x_i | x_i^2 | x_i x_j (i<j).
        cols = [np.ones(n)]
        cols += [X[:, j] for j in range(k)]
        cols += [X[:, j] ** 2 for j in range(k)]
        cols += [X[:, i] * X[:, j] for i, j in pairs]
        D = np.column_stack(cols)
        p = D.shape[1]
        if n < p:
            raise EvalError(
                f"rsm: مدل درجهٔ دوم {k} عاملی {p} ضریب دارد و دست‌کم "
                f"همین شمار اجرا می‌خواهد؛ {n} اجرا داده شد")
        if np.linalg.matrix_rank(D) < p:
            raise EvalError(
                "rsm: ماتریس طرح رتبهٔ کامل ندارد؛ نقطه‌ها برای برآورد "
                "همهٔ ضریب‌های درجهٔ دوم کافی نیستند (مثلاً طرح دو سطحی "
                "جملهٔ مربعی را جدا نمی‌کند)")
        coef, *_ = np.linalg.lstsq(D, y, rcond=None)
        fitted = D @ coef
        resid = y - fitted
        sse = float(resid @ resid)
        sst = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - sse / sst if sst > 0 else np.nan
        dof = n - p
        sigma = float(np.sqrt(sse / dof)) if dof > 0 else np.nan
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / dof \
            if dof > 0 and sst > 0 else np.nan
        b0 = float(coef[0])
        b = coef[1:1 + k]
        B = np.diag(coef[1 + k:1 + 2 * k]).astype(float)
        for t, (i, j) in enumerate(pairs):
            B[i, j] = B[j, i] = 0.5 * coef[1 + 2 * k + t]
        eigenvalues = np.linalg.eigvalsh(B)
        # Stationary point xs = -0.5 B^{-1} b when B is invertible.
        if np.linalg.matrix_rank(B) == k and np.all(
                np.abs(eigenvalues) > 1e-12):
            xs = -0.5 * np.linalg.solve(B, b)
            y_stat = float(b0 + 0.5 * b @ xs)
            if np.all(eigenvalues < 0):
                nature = 1.0      # maximum
            elif np.all(eigenvalues > 0):
                nature = -1.0     # minimum
            else:
                nature = 0.0      # saddle
        else:
            xs = np.full(k, np.nan)
            y_stat = np.nan
            nature = 2.0          # ridge / singular B
        grad_norm = float(np.linalg.norm(b))
        direction = b / grad_norm if grad_norm > 0 else np.zeros(k)
        steps = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
        path = np.outer(steps, direction)
        fields = ["stationary", "predictedAtStationary", "eigenvalues",
                  "natureCode", "rSquared", "adjRSquared", "sigma",
                  "gradientAtCenter", "steepestAscentDirection",
                  "ascentPath", "ascentSteps", "numFactors"]
        summary = H["StructArray"](fields, [[{
            "stationary": xs.reshape(1, -1),
            "predictedAtStationary": np.array([[y_stat]]),
            "eigenvalues": eigenvalues.reshape(1, -1),
            "natureCode": np.array([[nature]]),
            "rSquared": np.array([[r2]]),
            "adjRSquared": np.array([[adj_r2]]),
            "sigma": np.array([[sigma]]),
            "gradientAtCenter": b.reshape(1, -1),
            "steepestAscentDirection": direction.reshape(1, -1),
            "ascentPath": path,
            "ascentSteps": steps.reshape(1, -1),
            "numFactors": np.array([[float(k)]]),
        }]])
        return H["multi_out"](it, [
            coef.reshape(-1, 1), xs.reshape(1, -1), summary])

    help_text = (
        "[coef, xs, summary] = rsm(X, y)\n"
        "سطح پاسخ درجهٔ دوم: X نقطه‌های طرح در واحد کدشده و y پاسخ‌ها؛ "
        "مدل b0 + b'x + x'Bx با کمترین مربعات برازش می‌شود. coef به "
        "ترتیب [ثابت؛ خطی؛ مربعی؛ برهم‌کنش‌های i<j] است، xs نقطهٔ ایستا "
        "‎-0.5*inv(B)*b و summary مقدار پیش‌بینی در آن، مقدارهای ویژهٔ B، "
        "کد ماهیت (1 بیشینه، ‎-1 کمینه، 0 زینی، 2 خط‌الرأس/تکین)، R^2 و "
        "مسیر صعود تند از مرکز در راستای گرادیان b (گام‌های 0 تا 2) را "
        "دارد.\n"
        "مثال: [c, xs, s] = rsm([-1 -1; 0 -1; 1 -1; -1 0; 0 0; 1 0; "
        "-1 1; 0 1; 1 1], [2 5 6 7 10 11 8 11 12])")
    return {"rsm": (rsm, help_text, (2, 3), "جعبه‌ابزار مهندسی صنایع")}
