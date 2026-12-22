"""Phase 938: invariant inference (invinfer).

invinfer(X, ...) infers likely invariants of the variables in
the columns of X from observed rows, Daikon-style: constants,
observed bounds and signs, small value sets, pairwise order and
equality, constant sums/differences/products, modular residues
of integer columns, and exact linear relations a.x + b = 0 from
the null space of [X 1] (SVD).  Inferred invariants are only as
good as the data: with 'Validate', f the invariants are inferred
on the first part of the rows and checked on the held-out rest,
so overfitted bounds are exposed instead of believed.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def fmt(v):
        return f"{v:g}"

    def invinfer(it, a):
        if len(a) < 1:
            raise EvalError(
                "invinfer یک ورودی می‌خواهد: [inv, info] = "
                "invinfer(X, 'Names', {...}, 'Validate', f)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("invinfer: X ماتریس عددی است")
        X = H["as_array"](a[0])
        if np.iscomplexobj(X):
            if np.any(X.imag != 0):
                raise EvalError("invinfer: X مختلط نیست")
            X = X.real
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] == 0:
            raise EvalError(
                "invinfer: X ماتریس دست‌کم دوسطر است "
                "(هر سطر یک مشاهده)")
        if X.shape[0] > 1000000 or X.shape[1] > 200:
            raise EvalError("invinfer: داده بیش از اندازه است")
        if not np.all(np.isfinite(X)):
            raise EvalError("invinfer: داده متناهی است")
        opts = H["name_value"](
            "invinfer", list(a[1:]),
            ["Names", "Tol", "Validate"]) if len(a) > 1 else {}
        n_rows, n_cols = X.shape
        if "Names" in opts:
            if not isinstance(opts["Names"], CellArray):
                raise EvalError(
                    "invinfer: Names آرایهٔ سلولی نام‌هاست")
            names = []
            for row in opts["Names"].data:
                for cell in row:
                    text = H["text_of"](cell)
                    if text is None:
                        raise EvalError(
                            "invinfer: Names نام‌های رشته‌ای‌اند")
                    names.append(text)
            if len(names) != n_cols:
                raise EvalError(
                    "invinfer: Names به شمار ستون‌های X نام دارد")
        else:
            names = [f"x{j + 1}" for j in range(n_cols)]
        tol = 1e-9
        if "Tol" in opts:
            arr = H["as_array"](opts["Tol"])
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError("invinfer: Tol عدد نامنفی است")
            tol = float(arr.ravel()[0])
            if not np.isfinite(tol) or tol < 0:
                raise EvalError("invinfer: Tol عدد نامنفی است")
        validate = 0.0
        if "Validate" in opts:
            arr = H["as_array"](opts["Validate"])
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError(
                    "invinfer: Validate کسری میان 0 و 0.9 است")
            validate = float(arr.ravel()[0])
            if not 0 <= validate <= 0.9:
                raise EvalError(
                    "invinfer: Validate کسری میان 0 و 0.9 است")
        if validate > 0:
            n_train = int(math.ceil((1 - validate) * n_rows))
            n_train = min(max(n_train, 2), n_rows - 1)
        else:
            n_train = n_rows
        train = X[:n_train]
        holdout = X[n_train:]

        def close(u, v):
            return np.abs(u - v) <= tol * (1 + np.abs(v))

        # Each invariant: (text, check(rows) -> bool per row).
        invariants = []

        def add(text, check):
            if all(text != t for t, _ in invariants):
                invariants.append((text, check))

        constants = np.full(n_cols, np.nan)
        lower = train.min(axis=0)
        upper = train.max(axis=0)
        for j in range(n_cols):
            col = train[:, j]
            name = names[j]
            lo, hi = float(lower[j]), float(upper[j])
            if hi - lo <= tol * (1 + abs(lo)):
                constants[j] = lo
                add(f"{name} == {fmt(lo)}",
                    lambda rows, j=j, lo=lo: close(rows[:, j], lo))
                continue
            add(f"{fmt(lo)} <= {name} <= {fmt(hi)}",
                lambda rows, j=j, lo=lo, hi=hi:
                (rows[:, j] >= lo - tol * (1 + abs(lo)))
                & (rows[:, j] <= hi + tol * (1 + abs(hi))))
            if lo > tol:
                add(f"{name} > 0",
                    lambda rows, j=j: rows[:, j] > 0)
            elif lo >= -tol:
                add(f"{name} >= 0",
                    lambda rows, j=j: rows[:, j] >= -tol)
            if hi < -tol:
                add(f"{name} < 0",
                    lambda rows, j=j: rows[:, j] < 0)
            elif hi <= tol:
                add(f"{name} <= 0",
                    lambda rows, j=j: rows[:, j] <= tol)
            values = sorted(set(float(v) for v in col))
            if len(values) <= 5 and len(values) < n_train:
                shown = ", ".join(fmt(v) for v in values)
                add(f"{name} in {{{shown}}}",
                    lambda rows, j=j, values=tuple(values):
                    np.array([any(abs(v - u)
                                  <= tol * (1 + abs(u))
                                  for u in values)
                              for v in rows[:, j]]))
            if np.all(np.abs(col - np.round(col)) <= tol):
                ints = np.round(col).astype(int)
                for m in range(2, 13):
                    residues = set(int(v % m) for v in ints)
                    if len(residues) == 1:
                        r = residues.pop()
                        add(f"mod({name}, {m}) == {r}",
                            lambda rows, j=j, m=m, r=r:
                            np.round(rows[:, j]).astype(int)
                            % m == r)
                        break

        for i in range(n_cols):
            for j in range(i + 1, n_cols):
                xi, xj = train[:, i], train[:, j]
                ni, nj = names[i], names[j]
                diff = xi - xj
                if np.all(close(diff, 0)):
                    add(f"{ni} == {nj}",
                        lambda rows, i=i, j=j:
                        close(rows[:, i], rows[:, j]))
                elif np.all(diff < -tol):
                    add(f"{ni} < {nj}",
                        lambda rows, i=i, j=j:
                        rows[:, i] < rows[:, j])
                elif np.all(diff <= tol):
                    add(f"{ni} <= {nj}",
                        lambda rows, i=i, j=j:
                        rows[:, i] <= rows[:, j] + tol)
                elif np.all(diff > tol):
                    add(f"{ni} > {nj}",
                        lambda rows, i=i, j=j:
                        rows[:, i] > rows[:, j])
                elif np.all(diff >= -tol):
                    add(f"{ni} >= {nj}",
                        lambda rows, i=i, j=j:
                        rows[:, i] >= rows[:, j] - tol)
                total = xi + xj
                if total.max() - total.min() \
                        <= tol * (1 + abs(total[0])):
                    c = float(total[0])
                    add(f"{ni} + {nj} == {fmt(c)}",
                        lambda rows, i=i, j=j, c=c:
                        close(rows[:, i] + rows[:, j], c))
                if diff.max() - diff.min() \
                        <= tol * (1 + abs(diff[0])) \
                        and not np.all(close(diff, 0)):
                    c = float(diff[0])
                    add(f"{ni} - {nj} == {fmt(c)}",
                        lambda rows, i=i, j=j, c=c:
                        close(rows[:, i] - rows[:, j], c))
                product = xi * xj
                if product.max() - product.min() \
                        <= tol * (1 + abs(product[0])):
                    c = float(product[0])
                    add(f"{ni} * {nj} == {fmt(c)}",
                        lambda rows, i=i, j=j, c=c:
                        close(rows[:, i] * rows[:, j], c))

        # Exact linear relations from the null space of [X 1].
        relations = np.zeros((0, n_cols + 1))
        residuals = np.zeros((0, 1))
        linear_skipped = 0
        # Fewer rows than augmented columns would make null
        # relations a linear-algebra certainty, not a finding.
        if n_train >= n_cols + 1:
            aug = np.hstack([train, np.ones((n_train, 1))])
            _, sigma, vt = np.linalg.svd(aug, full_matrices=True)
            threshold = max(tol, 1e-10) * max(
                1.0, float(sigma[0]) if sigma.size else 1.0)
            null_rows = []
            for k in range(vt.shape[0]):
                s = sigma[k] if k < sigma.size else 0.0
                if s <= threshold:
                    null_rows.append(vt[k])
            null_rows = null_rows[:50]
            if null_rows:
                relations = np.array(null_rows)
                for r in range(relations.shape[0]):
                    scale = np.max(np.abs(relations[r]))
                    if scale > 0:
                        relations[r] /= scale
                    first = next(
                        (v for v in relations[r]
                         if abs(v) > 1e-9), 0)
                    if first < 0:
                        relations[r] = -relations[r]
                residuals = np.max(
                    np.abs(aug @ relations.T), axis=0
                ).reshape(-1, 1)
                for r in range(relations.shape[0]):
                    coef = relations[r]
                    terms = [f"{fmt(coef[j])}*{names[j]}"
                             for j in range(n_cols)
                             if abs(coef[j]) > 1e-9]
                    text = " + ".join(terms).replace("+ -", "- ")
                    if abs(coef[-1]) > 1e-9:
                        text += f" + {fmt(coef[-1])}"
                        text = text.replace("+ -", "- ")
                    add(text + " == 0",
                        lambda rows, coef=coef:
                        close(rows @ coef[:-1] + coef[-1], 0))
        else:
            linear_skipped = 1

        if holdout.shape[0]:
            validated = np.array(
                [[1.0 if np.all(check(holdout)) else 0.0
                  for _, check in invariants]])
        else:
            validated = np.ones((1, len(invariants)))
        fields = ["nInvariants", "nRows", "nCols", "constants",
                  "lower", "upper", "linearRelations",
                  "relationResiduals", "validated",
                  "nValidated", "holdout", "linearSkipped"]
        row = {
            "nInvariants": num(len(invariants)),
            "nRows": num(n_rows),
            "nCols": num(n_cols),
            "constants": constants.reshape(1, -1),
            "lower": lower.reshape(1, -1),
            "upper": upper.reshape(1, -1),
            "linearRelations": relations,
            "relationResiduals": residuals,
            "validated": validated,
            "nValidated": num(float(validated.sum())),
            "holdout": num(holdout.shape[0]),
            "linearSkipped": num(linear_skipped),
        }
        info = StructArray(fields, [[row]])
        inv = CellArray([[text for text, _ in invariants]])
        return multi_out(it, [inv, info])

    help_text = (
        "[inv, info] = invinfer(X, 'Names', {...}, 'Tol', t, "
        "'Validate', f)\n"
        "استنتاج ناوردا به سبک Daikon از مشاهده‌های سطرهای X: "
        "ثابت‌ها، کران‌های مشاهده‌شده و علامت‌ها، مجموعه‌های مقدار "
        "کوچک، ترتیب و برابری دوبه‌دو، مجموع و تفاضل و حاصل‌ضرب "
        "ثابت، باقیماندهٔ پیمانه‌ای ستون‌های صحیح و رابطه‌های خطی "
        "دقیق a.x + b = 0 از فضای پوچ [X 1] با SVD. ناوردای "
        "استنتاج‌شده به خوبی داده است و نه بیشتر: با Validate و کسر "
        "f ناورداها روی بخش نخست سطرها استنتاج و روی بخش نگه‌داشته "
        "وارسی می‌شوند تا کران بیش‌برازش‌شده آشکار شود نه باور. "
        "info ثابت‌ها، کران‌ها، ماتریس رابطه‌های خطی با باقیمانده و "
        "پرچم اعتبارسنجی هر ناوردا را دارد.\n"
        "مثال: [inv, info] = invinfer([1 2 9; 2 4 8; 3 6 7; "
        "4 8 6])")
    return {"invinfer": (invinfer, help_text, (-1, 2),
                         "آزمون و راستی‌آزمایی")}
