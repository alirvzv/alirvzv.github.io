"""Phase 253: Welsh-Powell graph coloring (graphcolor)."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def graphcolor(it, a):
        if len(a) != 1:
            raise EvalError(
                "graphcolor یک ورودی می‌خواهد: "
                "[colors, ncolors, order, classes] = graphcolor(A)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("graphcolor: A باید ماتریس مجاورت عددی باشد، نه رشته")
        A = H["as_array"](a[0])
        if np.iscomplexobj(A):
            if np.any(A.imag != 0):
                raise EvalError("graphcolor: A نباید مختلط باشد")
            A = A.real
        A = np.asarray(A, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.size == 0:
            raise EvalError("graphcolor: A باید ماتریس مربعی ناتهی باشد")
        if np.any(np.isnan(A)):
            raise EvalError("graphcolor: A نباید NaN داشته باشد")
        if np.any(np.diag(A) != 0):
            raise EvalError(
                "graphcolor: حلقهٔ خودی (درایهٔ قطری ناصفر) رنگ‌آمیزی "
                "درست را ناممکن می‌کند")
        n = A.shape[0]
        # Undirected reading: an edge exists if either direction is nonzero
        # (Inf counts as an edge, as in the other graph builtins).
        adj = (A != 0) | (A.T != 0)
        np.fill_diagonal(adj, False)
        degree = adj.sum(axis=1)
        # Welsh-Powell order: degree descending, index ascending on ties.
        order = sorted(range(n), key=lambda i: (-int(degree[i]), i))
        colors = np.zeros(n, dtype=int)
        for i in order:
            used = {int(colors[j]) for j in np.nonzero(adj[i])[0]
                    if colors[j] > 0}
            c = 1
            while c in used:
                c += 1
            colors[i] = c
        ncolors = int(colors.max())
        classes = H["CellArray"](
            [[np.array([[i + 1 for i in range(n) if colors[i] == c]],
                       dtype=float)] for c in range(1, ncolors + 1)])
        return H["multi_out"](it, [
            colors.reshape(1, -1).astype(float),
            np.array([[float(ncolors)]]),
            np.array([[i + 1 for i in order]], dtype=float),
            classes])

    help_text = (
        "[colors, ncolors, order, classes] = graphcolor(A)\n"
        "رنگ‌آمیزی گراف با روش ولش–پاول: A ماتریس مجاورت است و یال بی‌جهت "
        "خوانده می‌شود (ناصفر در هر سو یعنی یال؛ حلقهٔ خودی خطاست). گره‌ها "
        "به ترتیب درجهٔ نزولی (order) پیموده می‌شوند و هر گره کوچک‌ترین "
        "رنگی را می‌گیرد که هیچ همسایهٔ رنگ‌شده‌ای ندارد، پس هیچ دو سر یک "
        "یال هم‌رنگ نمی‌شوند. colors(i) رنگ گره i (یک‌مبنا)، ncolors شمار "
        "رنگ‌های به‌کاررفته و classes سلول‌آرایهٔ گره‌های هر رنگ است. روش "
        "ابتکاری است و کمینهٔ رنگ (عدد رنگی) را تضمین نمی‌کند، هرچند روی "
        "گراف‌های درسی کوچک معمولاً بهینه درمی‌آید. خروجی تکی همان colors است.\n"
        "مثال: [colors, ncolors] = graphcolor([0 1 1 0; 1 0 1 0; 1 1 0 1; 0 0 1 0])")
    return {"graphcolor": (graphcolor, help_text, (1, 4),
                           "جعبه‌ابزار مهندسی صنایع")}
