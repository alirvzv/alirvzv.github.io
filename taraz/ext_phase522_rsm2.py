"""Phase 522: response-surface design generation (rsm2).

Central composite designs (full or half-fraction factorial portion,
axial points at +/-alpha, center points) and Box-Behnken designs,
in coded units.  Alpha choices: 'rotatable' (F^(1/4), F = factorial
runs), 'face' (alpha = 1), 'orthogonal' (alpha from the orthogonality
condition alpha^2 = (sqrt(F*N) - F)/2), or a numeric value.  Design
quality is measured, not asserted: prediction-variance ratio between
axial and diagonal directions at radius 1 (1.0 when rotatable) and
D-efficiency of the full quadratic model.
"""
import itertools
import math

import numpy as np


def _quad_model(X):
    n, k = X.shape
    cols = [np.ones(n)]
    cols += [X[:, j] for j in range(k)]
    cols += [X[:, j] ** 2 for j in range(k)]
    cols += [X[:, i] * X[:, j]
             for i, j in itertools.combinations(range(k), 2)]
    return np.column_stack(cols)


def register(H):
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def rsm2(it, a):
        if len(a) < 1:
            raise EvalError(
                "rsm2 ورودی می‌خواهد: [X, info] = rsm2(3, 'Type', "
                "'ccd', 'Alpha', 'rotatable')")
        try:
            k = float(H["scalar"](a[0]))
        except EvalError:
            raise EvalError("rsm2: k شمار عامل‌هاست") from None
        if k != int(k) or not 2 <= k <= 8:
            raise EvalError("rsm2: k صحیح میان 2 و 8 است")
        k = int(k)
        opts = H["name_value"](
            "rsm2", a[1:], ["Type", "Alpha", "Center", "Fraction"])
        kind = H["text_of"](opts.get("Type", "ccd"))
        if kind is None or kind.strip().lower() not in ("ccd", "bbd"):
            raise EvalError("rsm2: Type یکی از 'ccd' و 'bbd' است")
        kind = kind.strip().lower()
        center = 5
        if "Center" in opts:
            try:
                center = float(H["scalar"](opts["Center"]))
            except EvalError:
                raise EvalError("rsm2: Center اسکالر است") from None
            if center != int(center) or not 0 <= center <= 50:
                raise EvalError("rsm2: Center صحیح میان 0 و 50 است")
            center = int(center)
        fraction = 0
        if "Fraction" in opts:
            try:
                fraction = float(H["scalar"](opts["Fraction"]))
            except EvalError:
                raise EvalError("rsm2: Fraction اسکالر است") from None
            if fraction not in (0.0, 1.0):
                raise EvalError("rsm2: Fraction صفر یا یک (نیم‌کسر) است")
            fraction = int(fraction)

        if kind == "bbd":
            if k < 3:
                raise EvalError(
                    "rsm2: Box-Behnken دست‌کم سه عامل می‌خواهد")
            if fraction:
                raise EvalError(
                    "rsm2: Fraction فقط برای ccd است")
            rows = []
            for i, j in itertools.combinations(range(k), 2):
                for si in (-1.0, 1.0):
                    for sj in (-1.0, 1.0):
                        row = np.zeros(k)
                        row[i], row[j] = si, sj
                        rows.append(row)
            X = np.array(rows)
            alpha = float("nan")
            n_fact = 0
        else:
            b = k - fraction
            if b < 2:
                raise EvalError(
                    "rsm2: نیم‌کسر دست‌کم سه عامل می‌خواهد")
            runs = 2 ** b
            basic = np.empty((runs, b))
            for j in range(b):
                basic[:, j] = np.tile(
                    np.repeat([-1.0, 1.0], 2 ** j), 2 ** (b - j - 1))
            fact = np.empty((runs, k))
            fact[:, :b] = basic
            if fraction:
                fact[:, k - 1] = np.prod(basic, axis=1)
            n_fact = runs
            n_total = runs + 2 * k + center
            alpha_opt = opts.get("Alpha", "rotatable")
            alpha_text = H["text_of"](alpha_opt)
            if alpha_text is not None:
                mode = alpha_text.strip().lower()
                if mode == "rotatable":
                    alpha = runs ** 0.25
                elif mode == "face":
                    alpha = 1.0
                elif mode == "orthogonal":
                    alpha = math.sqrt(
                        (math.sqrt(runs * n_total) - runs) / 2.0)
                else:
                    raise EvalError(
                        "rsm2: Alpha یکی از 'rotatable' و 'face' و "
                        "'orthogonal' یا عدد مثبت است")
            else:
                try:
                    alpha = float(H["scalar"](alpha_opt))
                except EvalError:
                    raise EvalError(
                        "rsm2: Alpha رشته یا عدد مثبت است") from None
                if not (math.isfinite(alpha) and alpha > 0):
                    raise EvalError("rsm2: Alpha مثبت و متناهی است")
            axial = np.zeros((2 * k, k))
            for j in range(k):
                axial[2 * j, j] = -alpha
                axial[2 * j + 1, j] = alpha
            X = np.vstack([fact, axial])
        if center:
            X = np.vstack([X, np.zeros((center, k))])
        n = X.shape[0]
        Xm = _quad_model(X)
        p_terms = Xm.shape[1]
        if np.linalg.matrix_rank(Xm) < p_terms:
            raise EvalError(
                "rsm2: این طرح مدل درجه‌دو را برآورد نمی‌کند؛ "
                "Center را بیشتر کن")
        XtX_inv = np.linalg.inv(Xm.T @ Xm)
        det = float(np.linalg.det(Xm.T @ Xm / n))
        d_eff = 100.0 * det ** (1.0 / p_terms) if det > 0 else 0.0
        # Prediction variance at radius 1: axial vs diagonal direction.
        def pred_var(point):
            v = _quad_model(point.reshape(1, -1))[0]
            return float(v @ XtX_inv @ v)
        axis_pt = np.zeros(k)
        axis_pt[0] = 1.0
        diag_pt = np.full(k, 1.0 / math.sqrt(k))
        var_axis, var_diag = pred_var(axis_pt), pred_var(diag_pt)
        fields = ["type", "runs", "factors", "alpha", "factorialRuns",
                  "centerPoints", "quadraticTerms", "dEfficiency",
                  "predVarAxis", "predVarDiag", "rotatabilityRatio"]
        row = {"type": kind, "runs": num(n), "factors": num(k),
               "alpha": num(alpha), "factorialRuns": num(n_fact),
               "centerPoints": num(center),
               "quadraticTerms": num(p_terms),
               "dEfficiency": num(d_eff),
               "predVarAxis": num(var_axis),
               "predVarDiag": num(var_diag),
               "rotatabilityRatio": num(var_diag / var_axis)}
        return multi_out(it, [X, StructArray(fields, [[row]])])

    return {"rsm2": (
        rsm2,
        "[X, info] = rsm2(k, 'Type', 'ccd'|'bbd', 'Alpha', "
        "'rotatable'|'face'|'orthogonal'|a, 'Center', c, 'Fraction', 0|1)\n"
        "تولید طرح سطح پاسخ در واحد کدشده (گونهٔ سازندهٔ rsm تحلیلی): "
        "ccd طرح مرکب مرکزی با بخش عاملی کامل یا نیم‌کسر، نقاط محوری "
        "+/-alpha و نقاط مرکزی است؛ alpha چرخش‌پذیر F^(1/4)، وجهی 1 و "
        "متعامد از شرط تعامد ساخته می‌شود. bbd طرح Box-Behnken سه‌سطحی "
        "بی‌نقطهٔ گوشه‌ای است (k>=3). info شمار اجرا، alpha، کارایی D "
        "مدل درجه‌دو و واریانس پیش‌بینی در شعاع 1 در راستای محور و قطر "
        "را دارد؛ نسبت آن‌ها برای طرح چرخش‌پذیر 1 است.\n"
        "مثال: [X, info] = rsm2(3, 'Type', 'ccd')",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
