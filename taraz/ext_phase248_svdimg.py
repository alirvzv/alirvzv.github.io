"""Phase 248: rank-k SVD image compression with reconstruction error."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]

    def svdimg(it, a):
        if len(a) != 2:
            raise EvalError("svdimg دو ورودی می‌خواهد: svdimg(A, k)")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size == 0:
            raise EvalError(
                "svdimg: A باید ماتریس عددی حقیقی ناتهی (تصویر خاکستری) باشد")
        A = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(A)):
            raise EvalError("svdimg: A نباید نامتناهی باشد")
        k_arr = as_array(a[1])
        if not isinstance(k_arr, np.ndarray) or np.iscomplexobj(k_arr) \
                or k_arr.size != 1:
            raise EvalError("svdimg: k باید اسکالر باشد")
        k_real = float(np.asarray(k_arr, dtype=float).ravel()[0])
        r = min(A.shape)
        if k_real != int(k_real) or k_real < 0 or k_real > r:
            raise EvalError(
                f"svdimg: k رتبهٔ نگه‌داشته‌شده است (عدد صحیح میان 0 و {r})")
        k = int(k_real)
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        if k == 0:
            B = np.zeros_like(A)
        else:
            B = (U[:, :k] * s[:k]) @ Vt[:k, :]
        norm_a = float(np.linalg.norm(A))
        if norm_a == 0.0:
            rel_err = 0.0
            energy = 1.0
        else:
            rel_err = float(np.linalg.norm(A - B) / norm_a)
            energy = float(np.sum(s[:k] ** 2) / np.sum(s ** 2))
        return multi_out(it, [B, np.array([[rel_err]]),
                              np.array([[energy]])])

    help_text = (
        "[B, relErr, energy] = svdimg(A, k)\n"
        "فشرده‌سازی تصویر خاکستری A با تقریب رتبهٔ k تجزیهٔ مقدار تکین "
        "(بهترین تقریب رتبهٔ k در نرم فروبنیوس). relErr خطای نسبی "
        "بازسازی ||A-B||/||A|| و energy سهم انرژی مقادیر تکین نگه‌داشته‌شده "
        "است. k=0 تصویر صفر و k=min(size(A)) بازسازی کامل می‌دهد.\n"
        "مثال: [B, e, en] = svdimg([3 0; 0 1], 1)")
    return {"svdimg": (svdimg, help_text, (2, 3),
                       "پردازش سیگنال و تصویر")}
