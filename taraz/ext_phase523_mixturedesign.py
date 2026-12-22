"""Phase 523: mixture experiment designs (mixturedesign).

Simplex-lattice {q,m}, simplex-centroid, axial (centroid + axial
points) and extreme-vertices designs under lower/upper component
bounds.  Lower bounds alone are handled by the pseudocomponent
transform x = L + (1 - sum L) * x_pseudo.  Extreme vertices are
enumerated exactly: a vertex has q-1 components on a bound and the
last determined by the sum constraint.  The Scheffe quadratic model
matrix quality (D-criterion) is reported for every design.
"""
import itertools
import math

import numpy as np


def _scheffe_quad(X):
    n, q = X.shape
    cols = [X[:, j] for j in range(q)]
    cols += [X[:, i] * X[:, j]
             for i, j in itertools.combinations(range(q), 2)]
    return np.column_stack(cols)


def register(H):
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what, q):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"mixturedesign: {what} بردار عددی است")
        a = np.asarray(a, dtype=float)
        if min(a.shape) != 1 or a.size != q or not np.all(
                np.isfinite(a)):
            raise EvalError(
                f"mixturedesign: {what} بردار {q}تایی متناهی است")
        return a.ravel()

    def mixturedesign(it, a):
        if len(a) < 1:
            raise EvalError(
                "mixturedesign ورودی می‌خواهد: [X, info] = "
                "mixturedesign(3, 2) برای شبکهٔ {3,2}")
        try:
            q = float(H["scalar"](a[0]))
        except EvalError:
            raise EvalError(
                "mixturedesign: q شمار اجزاست") from None
        if q != int(q) or not 2 <= q <= 8:
            raise EvalError("mixturedesign: q صحیح میان 2 و 8 است")
        q = int(q)
        rest = list(a[1:])
        degree = 2
        if rest and H["text_of"](rest[0]) is None:
            try:
                degree = float(H["scalar"](rest[0]))
            except EvalError:
                raise EvalError(
                    "mixturedesign: درجهٔ شبکه m اسکالر است") from None
            rest = rest[1:]
            if degree != int(degree) or not 1 <= degree <= 6:
                raise EvalError(
                    "mixturedesign: m صحیح میان 1 و 6 است")
            degree = int(degree)
        opts = H["name_value"](
            "mixturedesign", rest,
            ["Type", "Lower", "Upper", "Center"])
        kind = H["text_of"](opts.get("Type", "lattice"))
        if kind is None or kind.strip().lower() not in (
                "lattice", "centroid", "axial", "extreme"):
            raise EvalError(
                "mixturedesign: Type یکی از 'lattice' و 'centroid' و "
                "'axial' و 'extreme' است")
        kind = kind.strip().lower()
        lower = (vec(opts["Lower"], "Lower", q)
                 if "Lower" in opts else np.zeros(q))
        upper = (vec(opts["Upper"], "Upper", q)
                 if "Upper" in opts else np.ones(q))
        if np.any(lower < 0) or np.any(upper > 1) or np.any(
                lower >= upper):
            raise EvalError(
                "mixturedesign: برای هر جزء 0 <= Lower < Upper <= 1")
        if lower.sum() >= 1 or upper.sum() <= 1:
            raise EvalError(
                "mixturedesign: ناحیهٔ شدنی تهی است: sum(Lower) < 1 < "
                "sum(Upper) لازم است")
        center = 0
        if "Center" in opts:
            try:
                center = float(H["scalar"](opts["Center"]))
            except EvalError:
                raise EvalError(
                    "mixturedesign: Center اسکالر است") from None
            if center != int(center) or not 0 <= center <= 50:
                raise EvalError(
                    "mixturedesign: Center صحیح میان 0 و 50 است")
            center = int(center)

        if kind == "extreme":
            verts = []
            for free in range(q):
                others = [j for j in range(q) if j != free]
                for bounds in itertools.product([0, 1], repeat=q - 1):
                    row = np.empty(q)
                    for j, bnd in zip(others, bounds):
                        row[j] = upper[j] if bnd else lower[j]
                    row[free] = 1.0 - sum(row[j] for j in others)
                    if lower[free] - 1e-9 <= row[free] <= \
                            upper[free] + 1e-9:
                        row[free] = min(max(row[free], lower[free]),
                                        upper[free])
                        if not any(np.allclose(row, v, atol=1e-9)
                                   for v in verts):
                            verts.append(row)
            if len(verts) < q:
                raise EvalError(
                    "mixturedesign: رأس‌های حدی کافی یافت نشد؛ "
                    "کران‌ها را بازبینی کن")
            X = np.array(verts)
            # Edge midpoints and overall centroid augment the vertices.
            mids = []
            for i, j in itertools.combinations(range(len(verts)), 2):
                mid = 0.5 * (verts[i] + verts[j])
                if np.all(mid >= lower - 1e-9) and np.all(
                        mid <= upper + 1e-9):
                    # keep only midpoints of edges: q-2 shared bounds
                    shared = sum(
                        1 for t in range(q)
                        if abs(verts[i][t] - verts[j][t]) < 1e-9
                        and (abs(verts[i][t] - lower[t]) < 1e-9
                             or abs(verts[i][t] - upper[t]) < 1e-9))
                    if shared >= q - 2:
                        mids.append(mid)
            if mids:
                X = np.vstack([X, np.array(mids)])
            X = np.vstack([X, X[:len(verts)].mean(axis=0)])
        else:
            if np.any(upper < 1):
                raise EvalError(
                    "mixturedesign: کران بالا فقط با Type='extreme' "
                    "پشتیبانی می‌شود")
            if kind == "lattice":
                rows = []
                for combo in itertools.combinations_with_replacement(
                        range(q), degree):
                    row = np.zeros(q)
                    for j in combo:
                        row[j] += 1.0 / degree
                    rows.append(row)
                X = np.array(rows)
            elif kind == "centroid":
                rows = []
                for size in range(1, q + 1):
                    for combo in itertools.combinations(range(q), size):
                        row = np.zeros(q)
                        row[list(combo)] = 1.0 / size
                        rows.append(row)
                X = np.array(rows)
            else:  # axial: centroid + axial points toward each vertex
                rows = [np.full(q, 1.0 / q)]
                delta = 1.0 / (q + 1)  # axial distance parameter
                for j in range(q):
                    row = np.full(q, delta / q)
                    row[j] = 1.0 - (q - 1) * delta / q
                    rows.append(row)
                # renormalize exactly
                X = np.array(rows)
                X = X / X.sum(axis=1, keepdims=True)
            if lower.sum() > 0:
                X = lower + (1.0 - lower.sum()) * X
        if center:
            cen = X.mean(axis=0)
            cen = cen / cen.sum()
            X = np.vstack([X, np.tile(cen, (center, 1))])
        # Exact row sums.
        X = X / X.sum(axis=1, keepdims=True)
        Xm = _scheffe_quad(X)
        p_terms = Xm.shape[1]
        rank = int(np.linalg.matrix_rank(Xm))
        det = (float(np.linalg.det(Xm.T @ Xm / X.shape[0]))
               if rank == p_terms else 0.0)
        d_crit = det ** (1.0 / p_terms) if det > 0 else 0.0
        fields = ["type", "runs", "components", "degree",
                  "scheffeTerms", "scheffeRank", "dCriterion",
                  "rowSumError"]
        row = {"type": kind, "runs": num(X.shape[0]),
               "components": num(q),
               "degree": num(degree if kind == "lattice"
                             else float("nan")),
               "scheffeTerms": num(p_terms), "scheffeRank": num(rank),
               "dCriterion": num(d_crit),
               "rowSumError": num(np.abs(X.sum(axis=1) - 1).max())}
        return multi_out(it, [X, StructArray(fields, [[row]])])

    return {"mixturedesign": (
        mixturedesign,
        "[X, info] = mixturedesign(q, m, 'Type', 'lattice'|'centroid'|"
        "'axial'|'extreme', 'Lower', L, 'Upper', U, 'Center', c)\n"
        "طرح آزمایش آمیخته با سطرهای جمع‌یک: شبکهٔ سیمپلکس {q,m} "
        "(پیش‌فرض، شمار اجرا C(q+m-1,m))، مرکزنما (مرکز همهٔ زیرمجموعه‌ها)، "
        "محوری (مرکز کل و نقاط محوری رو به رأس‌ها) و رأس‌های حدی زیر "
        "کران‌های Lower و Upper هر جزء با نقاط میانی یال‌ها و مرکز "
        "رأس‌ها. کران پایین تنها با تبدیل شبه‌جزء "
        "x = L + (1-sum(L))*x_pseudo اعمال می‌شود. info شمار اجرا، "
        "جمله‌های مدل درجه‌دو Scheffe و رتبه و معیار D آن را دارد.\n"
        "مثال: [X, info] = mixturedesign(3, 2)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
