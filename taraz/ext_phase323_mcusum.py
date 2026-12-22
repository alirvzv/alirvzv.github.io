"""Phase 323: multivariate CUSUM chart (Crosier 1988).

hotelling / t2chart (phase 202) are Shewhart-type: each point
stands alone, so a small sustained mean shift is slow to signal.
MCUSUM accumulates evidence.  With in-control mean mu and
covariance Sigma, whiten observations z_i = L^-1 (x_i - mu)
(Sigma = L L') and recurse on the vector S:

    C_i = S_{i-1} + z_i
    S_i = 0                          if ||C_i|| <= k
    S_i = C_i (1 - k/||C_i||)        otherwise,

charting Y_i = ||S_i|| against decision interval h.  k is the
reference value (half the shift, in Mahalanobis units, that the
chart is tuned to detect); defaults k = 0.5, h = 5 are the usual
starting pair for a 1-sigma shift, to be calibrated by simulation
for a target in-control ARL in serious use.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"mcusum: {name} باید ماتریس عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"mcusum: {name} باید ماتریس عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"mcusum: {name} ماتریس دوبعدی ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"mcusum: {name} مقدار نامتناهی یا NaN دارد")
        return a

    def mcusum(it, a):
        if len(a) not in (3, 4, 5):
            raise EvalError(
                "mcusum سه تا پنج ورودی می‌خواهد: "
                "[Y, signal, info] = mcusum(X, mu, Sigma, k, h)")
        X = mat("X", a[0])
        mu = mat("mu", a[1]).ravel()
        Sigma = mat("Sigma", a[2])
        n, p = X.shape
        if mu.size != p:
            raise EvalError(
                f"mcusum: mu باید {p} مؤلفه داشته باشد، یکی برای "
                "هر ستون X")
        if Sigma.shape != (p, p):
            raise EvalError(
                f"mcusum: Sigma ماتریس کوواریانس {p}x{p} است")
        if np.max(np.abs(Sigma - Sigma.T)) > 1e-10 * max(
                1.0, np.max(np.abs(Sigma))):
            raise EvalError("mcusum: Sigma باید متقارن باشد")
        k = H["scalar"](a[3]) if len(a) >= 4 else 0.5
        h = H["scalar"](a[4]) if len(a) >= 5 else 5.0
        if not np.isfinite(k) or k <= 0:
            raise EvalError(
                "mcusum: k مقدار مرجع و مثبت است (نصف اندازهٔ "
                "شیفت هدف در واحد ماهالانوبیس)")
        if not np.isfinite(h) or h <= 0:
            raise EvalError(
                "mcusum: h فاصلهٔ تصمیم و مثبت است")
        try:
            L = np.linalg.cholesky(Sigma)
        except np.linalg.LinAlgError:
            raise EvalError(
                "mcusum: Sigma باید معین مثبت باشد") from None
        Z = np.linalg.solve(L, (X - mu).T).T
        S = np.zeros(p)
        Y = np.zeros(n)
        for i in range(n):
            C = S + Z[i]
            norm = np.linalg.norm(C)
            S = np.zeros(p) if norm <= k else C * (1 - k / norm)
            Y[i] = np.linalg.norm(S)
        signal = Y > h
        first = int(np.argmax(signal)) + 1 if signal.any() else 0
        info = H["StructArray"](
            ["firstSignal", "maxY", "k", "h", "finalS"],
            [[{"firstSignal": np.array([[float(first)]]),
               "maxY": np.array([[float(Y.max())]]),
               "k": np.array([[float(k)]]),
               "h": np.array([[float(h)]]),
               "finalS": (L @ S).reshape(1, -1)}]])
        return H["multi_out"](
            it, [Y.reshape(-1, 1), signal.reshape(-1, 1), info])

    help_text = (
        "[Y, signal, info] = mcusum(X, mu, Sigma, k, h)\n"
        "نمودار CUSUM چندمتغیرهٔ کروزیر (1988) برای فاز دو: هر "
        "سطر X یک مشاهدهٔ برداری، mu میانگین تحت کنترل و Sigma "
        "کوواریانس تحت کنترل است. برخلاف نمودار T2 هاتلینگ که هر "
        "نقطه را تنها می‌سنجد، اینجا شواهد شیفت کوچک و پایدار "
        "انباشته می‌شود: مشاهده‌ها با Sigma سفید می‌شوند و بردار "
        "انباشت S هر گام به اندازهٔ k به سوی صفر جمع می‌شود "
        "(و اگر نرمش از k کمتر شود صفر می‌شود)؛ Y(i) نرم "
        "ماهالانوبیس S پس از مشاهدهٔ i و signal(i) عبور آن از "
        "فاصلهٔ تصمیم h است. k مقدار مرجع، نصف شیفت هدف در واحد "
        "ماهالانوبیس، با پیش‌فرض 0.5 و h با پیش‌فرض 5 است؛ این "
        "جفت نقطهٔ شروع معمول برای شیفت یک‌سیگماست و برای ARL "
        "هدف باید با شبیه‌سازی کالیبره شود. info.firstSignal "
        "نخستین مشاهدهٔ سیگنال‌دهنده (صفر اگر هیچ‌کدام) است. "
        "خروجی تکی همان Y است.\n"
        "مثال: [Y, signal] = mcusum([0 0; 1 0; 1 0; 1 0; 1 0], "
        "[0 0], eye(2), 0.5, 1.2)")
    return {"mcusum": (mcusum, help_text, (-1, 3),
                        "کنترل کیفیت آماری")}
