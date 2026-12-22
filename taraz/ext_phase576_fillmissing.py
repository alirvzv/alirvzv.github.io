"""Phase 576: fillmissing -- fill missing values (MATLAB semantics+).

Methods: constant, previous, next, nearest, linear, spline (natural
cubic), pchip (monotone Fritsch-Carlson cubic), movmean/movmedian
(window).  'SamplePoints' gives the x coordinates for interpolation,
'EndValues' controls leading/trailing gaps (none/nearest/extrap/
constant value), and 'MaxGap' leaves gaps longer than k samples
unfilled.  Works columnwise on matrices, preserves vector
orientation, and reports filled/remaining counts.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CAT = "آمار و احتمال"
    METHODS = ("constant", "previous", "next", "nearest", "linear",
               "spline", "pchip", "movmean", "movmedian")

    def num(x):
        return np.array([[float(x)]])

    def natural_spline(x, y, xq):
        n = len(x)
        if n < 3:
            return np.interp(xq, x, y)
        h = np.diff(x)
        # solve for second derivatives (natural: ends zero)
        A = np.zeros((n, n))
        rhs = np.zeros(n)
        A[0, 0] = A[-1, -1] = 1.0
        for i in range(1, n - 1):
            A[i, i - 1] = h[i - 1]
            A[i, i] = 2 * (h[i - 1] + h[i])
            A[i, i + 1] = h[i]
            rhs[i] = 6 * ((y[i + 1] - y[i]) / h[i]
                          - (y[i] - y[i - 1]) / h[i - 1])
        m = np.linalg.solve(A, rhs)
        out = []
        for q in xq:
            j = min(max(np.searchsorted(x, q) - 1, 0), n - 2)
            hj = h[j]
            a = (x[j + 1] - q) / hj
            b = (q - x[j]) / hj
            out.append(a * y[j] + b * y[j + 1]
                       + ((a ** 3 - a) * m[j]
                          + (b ** 3 - b) * m[j + 1]) * hj ** 2 / 6)
        return np.array(out)

    def pchip(x, y, xq):
        n = len(x)
        if n < 3:
            return np.interp(xq, x, y)
        h = np.diff(x)
        delta = np.diff(y) / h
        d = np.zeros(n)
        d[0], d[-1] = delta[0], delta[-1]
        for i in range(1, n - 1):
            if delta[i - 1] * delta[i] <= 0:
                d[i] = 0.0
            else:
                w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
                d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
        out = []
        for q in xq:
            j = min(max(np.searchsorted(x, q) - 1, 0), n - 2)
            hj = h[j]
            t = (q - x[j]) / hj
            out.append((2 * t ** 3 - 3 * t ** 2 + 1) * y[j]
                       + (t ** 3 - 2 * t ** 2 + t) * hj * d[j]
                       + (-2 * t ** 3 + 3 * t ** 2) * y[j + 1]
                       + (t ** 3 - t ** 2) * hj * d[j + 1])
        return np.array(out)

    def fill_col(y, xs, method, const, window, end_values, max_gap):
        y = y.astype(float).copy()
        n = len(y)
        missing = np.isnan(y)
        if not missing.any() or missing.all():
            return y
        # gap runs (start, end exclusive, is_end_gap)
        runs = []
        i = 0
        while i < n:
            if missing[i]:
                j = i
                while j < n and missing[j]:
                    j += 1
                runs.append((i, j))
                i = j
            else:
                i += 1
        known = np.where(~missing)[0]
        for s, e in runs:
            if max_gap is not None and (e - s) > max_gap:
                continue
            idx = np.arange(s, e)
            is_end = s == 0 or e == n
            if method == "constant":
                y[idx] = const
                continue
            if is_end:
                if end_values == "none":
                    continue
                if isinstance(end_values, float):
                    y[idx] = end_values
                    continue
                if end_values == "nearest":
                    y[idx] = y[known[0]] if s == 0 else y[known[-1]]
                    continue
                # extrap: fall through to method extrapolation below
                if method in ("previous", "next", "nearest",
                              "movmean", "movmedian"):
                    y[idx] = y[known[0]] if s == 0 else y[known[-1]]
                    continue
            if method == "previous":
                y[idx] = y[s - 1] if s > 0 else y[known[0]]
            elif method == "next":
                y[idx] = y[e] if e < n else y[known[-1]]
            elif method == "nearest":
                for k in idx:
                    left = known[known < k]
                    right = known[known > k]
                    if len(left) and len(right):
                        y[k] = y[left[-1]] if xs[k] - xs[left[-1]] \
                            <= xs[right[0]] - xs[k] else y[right[0]]
                    elif len(left):
                        y[k] = y[left[-1]]
                    else:
                        y[k] = y[right[0]]
            elif method in ("linear", "spline", "pchip"):
                xk, yk = xs[known], y[known]
                if method == "linear":
                    y[idx] = np.interp(xs[idx], xk, yk)
                    if is_end and end_values == "extrap" and \
                            len(known) >= 2:
                        # linear extrapolation from the end segment
                        if s == 0:
                            sl = (yk[1] - yk[0]) / (xk[1] - xk[0])
                            y[idx] = yk[0] + sl * (xs[idx] - xk[0])
                        else:
                            sl = (yk[-1] - yk[-2]) / (xk[-1] - xk[-2])
                            y[idx] = yk[-1] + sl * (xs[idx] - xk[-1])
                elif method == "spline":
                    y[idx] = natural_spline(xk, yk, xs[idx])
                else:
                    y[idx] = pchip(xk, yk, xs[idx])
            else:                                # movmean / movmedian
                half = window // 2
                orig = np.where(missing, np.nan, y)
                for k in idx:
                    lo = max(0, k - half)
                    hi = min(n, k + half + 1)
                    seg = orig[lo:hi]
                    seg = seg[np.isfinite(seg)]
                    if seg.size:
                        y[k] = seg.mean() if method == "movmean" \
                            else np.median(seg)
        return y

    def fillmissing(it, a):
        if len(a) < 2:
            raise EvalError("fillmissing: [y, info] = fillmissing(x, "
                            "'linear')")
        X = np.asarray(H["as_array"](a[0]), dtype=float)
        if np.iscomplexobj(X):
            raise EvalError("fillmissing: x حقیقی است")
        if X.ndim > 2:
            raise EvalError("fillmissing: x بردار یا ماتریس است")
        rest = list(a[2:])
        const = 0.0
        method = None
        t = H["text_of"](a[1])
        if t is not None and t.strip().lower() in METHODS:
            method = t.strip().lower()
            if method == "constant" and rest and \
                    H["text_of"](rest[0]) is None:
                try:
                    const = float(H["scalar"](rest[0]))
                except EvalError:
                    raise EvalError("fillmissing: مقدار constant عدد "
                                    "اسکالر است") from None
                rest = rest[1:]
            elif method in ("movmean", "movmedian") and rest and \
                    H["text_of"](rest[0]) is None:
                window = None
                try:
                    window = float(H["scalar"](rest[0]))
                except EvalError:
                    raise EvalError("fillmissing: پنجرهٔ متحرک عدد صحیح "
                                    "مثبت است") from None
                rest = rest[1:]
                return _finish(it, X, method, const, window, rest)
        if method is None:
            raise EvalError("fillmissing: روش یکی از " +
                            " و ".join(METHODS) + " است")
        return _finish(it, X, method, const, 3, rest)

    def _finish(it, X, method, const, window, rest):
        opts = H["name_value"]("fillmissing", rest,
                               ["SamplePoints", "EndValues", "MaxGap",
                                "Window"])
        if "Window" in opts:
            try:
                window = float(H["scalar"](opts["Window"]))
            except EvalError:
                raise EvalError("fillmissing: Window عدد صحیح مثبت است") \
                    from None
        if window is None or window < 1 or window != int(window):
            raise EvalError("fillmissing: پنجره عدد صحیح مثبت است")
        window = int(window)
        end_values = "nearest" if method in ("previous", "next",
                                             "nearest", "constant") \
            else "none"
        if "EndValues" in opts:
            v = opts["EndValues"]
            t = H["text_of"](v)
            if t is not None:
                if t.strip().lower() not in ("none", "nearest",
                                             "extrap"):
                    raise EvalError("fillmissing: EndValues یکی از "
                                    "'none' و 'nearest' و 'extrap' یا "
                                    "عدد است")
                end_values = t.strip().lower()
            else:
                try:
                    end_values = float(H["scalar"](v))
                except EvalError:
                    raise EvalError("fillmissing: EndValues متن یا عدد "
                                    "است") from None
        max_gap = None
        if "MaxGap" in opts:
            try:
                max_gap = float(H["scalar"](opts["MaxGap"]))
            except EvalError:
                raise EvalError("fillmissing: MaxGap عدد صحیح نامنفی "
                                "است") from None
            if max_gap < 0 or max_gap != int(max_gap):
                raise EvalError("fillmissing: MaxGap عدد صحیح نامنفی "
                                "است")
            max_gap = int(max_gap)
        was_row = X.ndim == 2 and X.shape[0] == 1 and X.shape[1] > 1
        M = X.T if was_row else (X.reshape(-1, 1) if X.ndim == 1 else X)
        n = M.shape[0]
        if "SamplePoints" in opts:
            xs = np.asarray(H["as_array"](opts["SamplePoints"]),
                            dtype=float).ravel(order="F")
            if xs.size != n or np.any(np.diff(xs) <= 0) or \
                    not np.all(np.isfinite(xs)):
                raise EvalError("fillmissing: SamplePoints صعودی و "
                                "هم‌طول سطرهای x است")
        else:
            xs = np.arange(1, n + 1, dtype=float)
        before = int(np.isnan(M).sum())
        Y = np.column_stack([
            fill_col(M[:, c], xs, method, const, window, end_values,
                     max_gap) for c in range(M.shape[1])]) \
            if M.shape[1] else M
        after = int(np.isnan(Y).sum())
        out = Y.T if was_row else Y
        fields = ["method", "filled", "remaining", "missingBefore"]
        row = {"method": method, "filled": num(before - after),
               "remaining": num(after), "missingBefore": num(before)}
        return H["multi_out"](it, [out, StructArray(fields, [[row]])])

    return {"fillmissing": (
        fillmissing,
        "[y, info] = fillmissing(x, 'linear')\n"
        "پرکردن مقدارهای گمشده (NaN) ستون‌به‌ستون: روش constant با "
        "مقدار، previous و next و nearest، درون‌یابی linear و spline "
        "(مکعبی طبیعی) و pchip (مکعبی یکنوا)، و movmean و movmedian با "
        "پنجره. 'SamplePoints' مختصات x، 'EndValues' رفتار شکاف‌های "
        "ابتدا/انتها ('none' و 'nearest' و 'extrap' یا عدد) و 'MaxGap' "
        "سقف طول شکاف پرشونده است.\n"
        "مثال: [y, info] = fillmissing([1 NaN 3 NaN 5], 'linear')",
        (-1, 2), CAT)}
