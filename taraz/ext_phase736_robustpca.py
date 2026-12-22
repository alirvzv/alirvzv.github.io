"""Phase 736: robustpca (Principal Component Pursuit).

Decomposes M = L + S with L low-rank and S sparse by minimising
||L||_* + lambda||S||_1 (Candes et al.), solved with the inexact
augmented Lagrange multiplier method: singular-value thresholding
for L, soft thresholding for S, geometric penalty growth.
Default lambda = 1/sqrt(max(m,n)), the theory value.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def robustpca(it, a):
        if len(a) not in (1, 2):
            raise EvalError("robustpca یک یا دو ورودی می‌خواهد: "
                            "[L, S, info] = robustpca(M, lambda)")
        if text_of(a[0]) is not None:
            raise EvalError("robustpca: M ماتریس عددی است، نه رشته")
        M = H["as_array"](a[0])
        if not isinstance(M, np.ndarray) or M.ndim != 2 or min(M.shape) < 2:
            raise EvalError("robustpca: M ماتریس عددی با دست‌کم دو سطر و دو ستون است")
        if np.iscomplexobj(M):
            if np.any(M.imag != 0):
                raise EvalError("robustpca: M باید حقیقی باشد")
            M = M.real
        M = M.astype(float)
        if not np.all(np.isfinite(M)):
            raise EvalError("robustpca: M باید متناهی باشد")
        if max(M.shape) > 2000:
            raise EvalError("robustpca: ابعاد M بیش از 2000 پشتیبانی نمی‌شود")
        lam = 1.0 / np.sqrt(max(M.shape))
        if len(a) == 2:
            lam = float(H["scalar"](a[1]))
            if lam <= 0:
                raise EvalError("robustpca: lambda باید مثبت باشد")
        mn = np.linalg.norm(M)
        if mn == 0:
            raise EvalError("robustpca: M صفر تجزیه‌ای ندارد")
        spec = np.linalg.norm(M, 2)
        Y = M / max(spec, np.max(np.abs(M)) / lam)
        mu = 1.25 / spec
        rho = 1.5
        L = np.zeros_like(M)
        S = np.zeros_like(M)
        iters = 0
        for iters in range(1, 1001):
            T = M - L + Y / mu
            S = np.sign(T) * np.maximum(np.abs(T) - lam / mu, 0.0)
            U, s, Vt = np.linalg.svd(M - S + Y / mu, full_matrices=False)
            s_thr = np.maximum(s - 1.0 / mu, 0.0)
            L = (U * s_thr) @ Vt
            R = M - L - S
            Y = Y + mu * R
            mu = min(mu * rho, 1e10)
            if np.linalg.norm(R) / mn < 1e-7:
                break
        sv = np.linalg.svd(L, compute_uv=False)
        rank = int(np.sum(sv > 1e-6 * max(sv[0], 1e-300)))
        fields = ["rank", "sparsity", "relResidual", "iterations", "lambda"]
        row = {
            "rank": num(rank),
            "sparsity": num(float(np.mean(np.abs(S) > 0.01 * np.max(np.abs(S))))),
            "relResidual": num(np.linalg.norm(M - L - S) / mn),
            "iterations": num(iters),
            "lambda": num(lam),
        }
        return multi_out(it, [L, S, StructArray(fields, [[row]])])

    return {"robustpca": (
        robustpca,
        "[L, S, info] = robustpca(M, lambda)\n"
        "پی‌سی‌ای استوار (تعقیب مؤلفهٔ اصلی): M به بخش کم‌رتبهٔ L و بخش "
        "تنک S شکسته می‌شود با کمینه‌سازی نرم هسته‌ای به‌علاوهٔ lambda "
        "برابر نرم یک؛ حل با لاگرانژی افزودهٔ نادقیق، آستانه‌گذاری مقدار "
        "تکین برای L و آستانه‌گذاری نرم برای S. lambda پیش‌فرض مقدار "
        "نظری 1/sqrt(max(m,n)) است. info رتبهٔ L و تنکی S را دارد.\n"
        "مثال: u = [1;2;3;4;5]; M = u*[1 2 1 0 1]; M(2,3) = 40; "
        "[L, S, info] = robustpca(M)",
        (-1, 3), "پردازش سیگنال و تصویر")}
