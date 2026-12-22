"""Phase 734: ica (FastICA independent component analysis).

Rows of X are samples, columns are channels.  The data are centred
and whitened by SVD, then symmetric FastICA with the tanh contrast
maximises non-Gaussianity of all components at once.  Sources S
(samples x components) and mixing A (channels x components) satisfy
X ~= mean + S*A'.  Sign, scale and order of components are, as in
any ICA, not identifiable.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def ica(it, a):
        if len(a) not in (1, 2):
            raise EvalError("ica یک یا دو ورودی می‌خواهد: [S, A, info] = ica(X, ncomp)")
        if text_of(a[0]) is not None:
            raise EvalError("ica: X ماتریس عددی است، نه رشته")
        X = H["as_array"](a[0])
        if not isinstance(X, np.ndarray) or X.ndim != 2 or min(X.shape) < 2:
            raise EvalError("ica: X ماتریس نمونه×کانال با دست‌کم دو سطر و دو ستون است")
        if np.iscomplexobj(X):
            if np.any(X.imag != 0):
                raise EvalError("ica: X باید حقیقی باشد")
            X = X.real
        X = X.astype(float)
        if not np.all(np.isfinite(X)):
            raise EvalError("ica: X باید متناهی باشد")
        if max(X.shape) > 20000:
            raise EvalError("ica: ابعاد X بیش از 20000 پشتیبانی نمی‌شود")
        n, p = X.shape
        nc = p
        if len(a) == 2:
            v = H["scalar"](a[1])
            if v != int(v) or v < 1 or v > p:
                raise EvalError("ica: ncomp عدد صحیح میان 1 و شمار کانال‌هاست")
            nc = int(v)
        if n <= nc:
            raise EvalError("ica: شمار نمونه‌ها باید از شمار مؤلفه‌ها بیشتر باشد")
        mean = X.mean(axis=0)
        Xc = X - mean
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        if s[nc - 1] <= 1e-12 * s[0]:
            raise EvalError("ica: X رتبهٔ کافی برای این شمار مؤلفه ندارد")
        # Whitening: Z = Xc @ K has identity sample covariance.
        K = Vt[:nc].T / (s[:nc] / np.sqrt(n - 1))
        Z = Xc @ K
        W = np.eye(nc)
        converged = False
        iters = 0
        for iters in range(1, 501):
            Y = Z @ W.T
            g = np.tanh(Y)
            gp = 1.0 - g ** 2
            Wnew = (g.T @ Z) / n - np.diag(gp.mean(axis=0)) @ W
            Uw, _, Vtw = np.linalg.svd(Wnew)
            Wnew = Uw @ Vtw
            if np.max(np.abs(np.abs(np.diag(Wnew @ W.T)) - 1.0)) < 1e-9:
                W = Wnew
                converged = True
                break
            W = Wnew
        S = Z @ W.T
        # Mixing matrix from the least-squares fit Xc ~= S @ A'.
        A = np.linalg.lstsq(S, Xc, rcond=None)[0].T
        kurt = np.mean(S ** 4, axis=0) / np.maximum(np.var(S, axis=0), 1e-300) ** 2 - 3.0
        fields = ["mean", "iterations", "converged", "excessKurtosis",
                  "relResidual"]
        row = {
            "mean": mean.reshape(1, -1),
            "iterations": num(iters),
            "converged": H["logical_scalar"](converged),
            "excessKurtosis": kurt.reshape(1, -1),
            "relResidual": num(np.linalg.norm(Xc - S @ A.T)
                                / max(np.linalg.norm(Xc), 1e-300)),
        }
        return multi_out(it, [S, A, StructArray(fields, [[row]])])

    return {"ica": (
        ica,
        "[S, A, info] = ica(X, ncomp)\n"
        "تحلیل مؤلفهٔ مستقل FastICA متقارن با تابع تقابل tanh: سطرهای X "
        "نمونه و ستون‌هایش کانال‌اند؛ داده مرکززدایی و با SVD سفید می‌شود "
        "و منابع ناگاوسی S و ماتریس آمیزش A چنان برمی‌گردند که "
        "X تقریباً mean + S*A' باشد. علامت و مقیاس و ترتیب مؤلفه‌ها "
        "شناسایی‌پذیر نیست. info کشیدگی اضافی هر منبع را دارد.\n"
        "مثال: t = (0:499)/500; s1 = sin(2*pi*3*t); "
        "s2 = sign(sin(2*pi*7*t)); X = [2*s1+s2; s1-1.5*s2]'; "
        "[S, A, info] = ica(X, 2)",
        (-1, 3), "پردازش سیگنال و تصویر")}
