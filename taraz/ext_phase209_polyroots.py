"""Phase 209: polynomial roots/coefficients/companion matrix.

The core already ships roots/poly, so this phase adds the
non-colliding polyroots (sorted, with multiplicities), polyfromroots
and polycompanion.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vector(v, what, fname, allow_empty=False):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or (a.size and 1 not in a.shape):
            raise EvalError(f"{fname}: {what} باید بردار عددی باشد")
        if a.size == 0 and not allow_empty:
            raise EvalError(f"{fname}: {what} نباید خالی باشد")
        a = np.asarray(a, dtype=complex).ravel()
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{fname}: {what} نباید NaN یا Inf داشته باشد")
        return a

    def _trim(c):
        first = 0
        while first < len(c) and c[first] == 0:
            first += 1
        return c[first:]

    def polycompanion(it, a):
        if len(a) != 1:
            raise EvalError(
                "polycompanion یک ورودی می‌خواهد: C = polycompanion(c)")
        c = _trim(_vector(a[0], "c", "polycompanion"))
        if len(c) < 2:
            raise EvalError(
                "polycompanion: چندجمله‌ای دست‌کم درجهٔ یک می‌خواهد")
        n = len(c) - 1
        comp = np.zeros((n, n), dtype=complex)
        comp[0, :] = -c[1:] / c[0]
        if n > 1:
            comp[1:, :-1] = np.eye(n - 1)
        if np.all(comp.imag == 0):
            comp = comp.real
        return comp

    def polyroots(it, a):
        if len(a) != 1:
            raise EvalError(
                "polyroots یک ورودی می‌خواهد: [r, mult] = polyroots(c)")
        c = _trim(_vector(a[0], "c", "polyroots"))
        if len(c) == 0:
            raise EvalError("polyroots: چندجمله‌ای صفر ریشهٔ معین ندارد")
        if len(c) == 1:
            return H["multi_out"](it, [np.empty((0, 1)),
                                       np.empty((0, 1))])
        n = len(c) - 1
        comp = np.zeros((n, n), dtype=complex)
        comp[0, :] = -c[1:] / c[0]
        if n > 1:
            comp[1:, :-1] = np.eye(n - 1)
        r = np.linalg.eigvals(comp)
        # Deterministic order: real part descending, then imaginary.
        r = np.array(sorted(r, key=lambda z: (-round(z.real, 9),
                                              -round(z.imag, 9))))
        # Cluster near-equal roots into multiplicities.
        scale = max(1.0, float(np.max(np.abs(r))))
        tol = 1e-6 * scale
        reps, mult = [], []
        for z in r:
            if reps and abs(z - reps[-1]) <= tol:
                mult[-1] += 1
                reps[-1] = reps[-1] + (z - reps[-1]) / mult[-1]
            else:
                reps.append(z)
                mult.append(1)
        roots = np.array(reps, dtype=complex).reshape(-1, 1)
        if np.all(np.abs(roots.imag) < 1e-12 * scale):
            roots = roots.real
        return H["multi_out"](it, [
            roots, np.array(mult, dtype=float).reshape(-1, 1)])

    def polyfromroots(it, a):
        if len(a) != 1:
            raise EvalError(
                "polyfromroots یک ورودی می‌خواهد: c = polyfromroots(r)")
        r = _vector(a[0], "r", "polyfromroots", allow_empty=True)
        c = np.array([1.0 + 0j])
        for z in r:
            c = np.convolve(c, np.array([1.0 + 0j, -z]))
        scale = max(1.0, float(np.max(np.abs(c))))
        if np.all(np.abs(c.imag) < 1e-10 * scale):
            c = c.real
        return c.reshape(1, -1)

    cat = "حساب عددی"
    return {
        "polyroots": (polyroots,
                      "[r, mult] = polyroots(c)\n"
                      "ریشه‌های چندجمله‌ای با ضرایب c (از درجهٔ بالا به ثابت) از "
                      "مقادیر ویژهٔ ماتریس همراه؛ ریشه‌ها مرتب‌اند (بخش حقیقی "
                      "نزولی، سپس موهومی) و ریشه‌های تکراری در mult شمرده "
                      "می‌شوند. چندجمله‌ای ثابت ریشهٔ خالی می‌دهد.\n"
                      "مثال: [r, mult] = polyroots([1 -3 2]);",
                      (1, 2), cat),
        "polyfromroots": (polyfromroots,
                          "c = polyfromroots(r)\n"
                          "ضرایب چندجمله‌ای مونیک با ریشه‌های r؛ اگر ریشه‌ها جفت "
                          "مزدوج باشند ضرایب حقیقی برمی‌گردند و r خالی [1] می‌دهد.\n"
                          "مثال: c = polyfromroots([1 2]);",
                          (1, 1), cat),
        "polycompanion": (polycompanion,
                          "C = polycompanion(c)\n"
                          "ماتریس همراه چندجمله‌ای با ضرایب c؛ مقادیر ویژهٔ آن "
                          "همان ریشه‌های چندجمله‌ای‌اند.\n"
                          "مثال: C = polycompanion([1 -3 2]);",
                          (1, 1), cat),
    }
