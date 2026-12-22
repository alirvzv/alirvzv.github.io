"""Phase 798: Leontief input-output model.

[x, stats] = leontief(A, d)
    A is the matrix of technical coefficients (A[i,j] = input from
    sector i per unit of sector j output), d final demand.  Gross
    output x = (I - A)^-1 d.  stats: the Leontief inverse, output
    multipliers (column sums of the inverse), spectral radius of A
    (must be < 1 for a productive economy) and total output.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def leontief(it, a):
        if len(a) != 2:
            raise EvalError("leontief دو ورودی می‌خواهد: "
                            "[x, stats] = leontief(A, d)")
        A = mat("leontief", a[0])
        d = mat("leontief", a[1])
        if A.shape[0] != A.shape[1]:
            raise EvalError("leontief: A ماتریس ضرایب فنی و مربعی است")
        nsec = A.shape[0]
        if min(d.shape) != 1 or d.size != nsec:
            raise EvalError("leontief: d بردار تقاضای نهایی با طول "
                            "شمار بخش‌هاست")
        d = d.ravel()
        if np.any(A < 0):
            raise EvalError("leontief: ضرایب فنی نامنفی‌اند")
        if np.any(d < 0):
            raise EvalError("leontief: تقاضای نهایی نامنفی است")
        rho = float(np.max(np.abs(np.linalg.eigvals(A)))) \
            if nsec else 0.0
        if rho >= 1:
            raise EvalError(f"leontief: شعاع طیفی A برابر {rho:.4g} و "
                            "نه کمتر از یک است؛ اقتصاد مولد نیست و "
                            "(I-A) وارون نامنفی ندارد")
        L = np.linalg.inv(np.eye(nsec) - A)
        if np.any(L < -1e-9):
            raise EvalError("leontief: وارون لئونتیف عضو منفی دارد؛ "
                            "شرایط هاوکینز–سایمون برقرار نیست")
        x = L @ d
        stats = StructArray(
            ["inverse", "multipliers", "spectralradius",
             "totaloutput"],
            [[{"inverse": L,
               "multipliers": np.sum(L, axis=0).reshape(-1, 1),
               "spectralradius": np.array([[rho]]),
               "totaloutput": np.array([[float(np.sum(x))]])}]])
        return multi_out(it, [x.reshape(-1, 1), stats])

    return {
        "leontief": (leontief,
                     "[x, stats] = leontief(A, d)\n"
                     "مدل داده–ستاندهٔ لئونتیف: A ماتریس ضرایب فنی "
                     "(A(i,j) نهادهٔ بخش i برای یک واحد ستاندهٔ بخش j) "
                     "و d تقاضای نهایی است و ستاندهٔ ناخالص "
                     "x=(I-A)^-1*d. stats وارون لئونتیف، ضریب‌های "
                     "فزایندهٔ ستانده (مجموع ستونی وارون)، شعاع طیفی A "
                     "و ستاندهٔ کل را دارد؛ شعاع طیفی یک یا بیشتر یعنی "
                     "اقتصاد مولد نیست و خطاست.\n"
                     "مثال: [x, stats] = leontief([0.2 0.3; 0.4 0.1], "
                     "[100; 50])",
                     (2, 2), "مالی و اقتصادسنجی"),
    }
