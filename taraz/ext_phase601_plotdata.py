"""Phase 601: plotdata -- renderer-ready line/scatter plot data.

Cleans non-finite points into line segments, computes Heckbert nice
axis limits/ticks, OLS fit and correlation, peak/valley indices with
a prominence floor, arc length, and (on request) an LTTB
(largest-triangle-three-buckets) downsampling that preserves shape.
No drawing happens here; the output feeds any renderer.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Mode", "MaxPoints", "Prominence"]

    def vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"plotdata: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"plotdata: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"plotdata: {what} بردار ناتهی است")
        return a.ravel()

    def nice_ticks(lo, hi, target=6):
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        span = hi - lo
        raw = span / max(target - 1, 1)
        mag = 10.0 ** np.floor(np.log10(raw))
        step = min((1, 2, 2.5, 5, 10),
                   key=lambda c: abs(c * mag - raw)) * mag
        start = np.floor(lo / step) * step
        stop = np.ceil(hi / step) * step
        ticks = np.arange(start, stop + 0.5 * step, step)
        return ticks, start, stop

    def lttb(x, y, threshold):
        n = x.size
        if threshold >= n:
            return np.arange(n)
        kept = [0]
        every = (n - 2) / (threshold - 2)
        a = 0
        for i in range(threshold - 2):
            lo = int(np.floor((i + 1) * every)) + 1
            hi = min(int(np.floor((i + 2) * every)) + 1, n)
            avg_x = x[lo:hi].mean()
            avg_y = y[lo:hi].mean()
            cand = np.arange(int(np.floor(i * every)) + 1,
                             int(np.floor((i + 1) * every)) + 1)
            area = np.abs((x[a] - avg_x) * (y[cand] - y[a])
                          - (x[a] - x[cand]) * (avg_y - y[a]))
            a = int(cand[int(np.argmax(area))])
            kept.append(a)
        kept.append(n - 1)
        return np.array(kept)

    def extrema(y, prom):
        peaks, valleys = [], []
        for i in range(1, y.size - 1):
            if y[i] > y[i - 1] and y[i] >= y[i + 1]:
                left = y[i] - y[max(0, i - 50):i + 1].min()
                right = y[i] - y[i:i + 51].min()
                if min(left, right) >= prom:
                    peaks.append(i)
            if y[i] < y[i - 1] and y[i] <= y[i + 1]:
                left = y[max(0, i - 50):i + 1].max() - y[i]
                right = y[i:i + 51].max() - y[i]
                if min(left, right) >= prom:
                    valleys.append(i)
        return peaks, valleys

    def plotdata(it, a):
        if len(a) < 2:
            raise EvalError("plotdata: [data, info] = plotdata(x, y)")
        x = vec(a[0], "x")
        y = vec(a[1], "y")
        if x.size != y.size:
            raise EvalError("plotdata: x و y هم‌طول‌اند")
        if x.size > 200000:
            raise EvalError("plotdata: حداکثر 200000 نقطه")
        opts = H["name_value"]("plotdata", list(a[2:]), OPTS)
        mode = H["text_of"](opts["Mode"]).strip().lower() \
            if "Mode" in opts and H["text_of"](opts["Mode"]) else "line"
        if mode not in ("line", "scatter"):
            raise EvalError("plotdata: Mode یکی از 'line' و 'scatter' است")
        max_pts = int(H["scalar"](opts["MaxPoints"])) \
            if "MaxPoints" in opts else 0
        if "MaxPoints" in opts and max_pts < 3:
            raise EvalError("plotdata: MaxPoints دست‌کم 3 است")

        finite = np.isfinite(x) & np.isfinite(y)
        if finite.sum() < 2:
            raise EvalError("plotdata: دست‌کم دو نقطهٔ متناهی لازم است")
        seg = np.zeros(x.size, dtype=float)
        cur = 0
        for i in range(x.size):
            if finite[i]:
                if i == 0 or not finite[i - 1]:
                    cur += 1
                seg[i] = cur
        n_seg = int(cur) if mode == "line" else 1
        if mode == "scatter":
            seg = np.where(finite, 1.0, 0.0)

        xf, yf = x[finite], y[finite]
        prom = float(H["scalar"](opts["Prominence"])) \
            if "Prominence" in opts else 0.05 * (yf.max() - yf.min())
        if prom < 0:
            raise EvalError("plotdata: Prominence نامنفی است")
        peaks, valleys = extrema(y, prom) if mode == "line" else ([], [])
        peaks = [i for i in peaks if finite[i]]
        valleys = [i for i in valleys if finite[i]]

        # OLS + correlation on finite points.
        xm, ym = xf.mean(), yf.mean()
        sxx = float(np.sum((xf - xm) ** 2))
        slope = float(np.sum((xf - xm) * (yf - ym)) / sxx) if sxx > 0 else 0.0
        intercept = float(ym - slope * xm)
        syy = float(np.sum((yf - ym) ** 2))
        corr = float(np.sum((xf - xm) * (yf - ym))
                     / np.sqrt(sxx * syy)) if sxx > 0 and syy > 0 else 0.0

        arc = 0.0
        if mode == "line":
            dx = np.diff(x)
            dy = np.diff(y)
            ok = finite[:-1] & finite[1:]
            arc = float(np.sum(np.hypot(dx[ok], dy[ok])))

        kept = np.arange(x.size)
        if max_pts and finite.sum() > max_pts:
            idx = np.flatnonzero(finite)
            kept = idx[lttb(xf, yf, max_pts)]

        xt, xlo, xhi = nice_ticks(float(xf.min()), float(xf.max()))
        yt, ylo, yhi = nice_ticks(float(yf.min()), float(yf.max()))
        is_peak = np.zeros(x.size)
        is_peak[peaks] = 1.0
        is_valley = np.zeros(x.size)
        is_valley[valleys] = 1.0
        data = np.column_stack([x, y, seg, is_peak, is_valley])
        num = lambda v: np.array([[float(v)]])
        fields = ["mode", "n", "nFinite", "segments", "xLim", "yLim",
                  "xTicks", "yTicks", "slope", "intercept", "corr",
                  "r2", "arcLength", "peakIdx", "valleyIdx", "keptIdx"]
        info = H["StructArray"](fields, [[{
            "mode": mode,
            "n": num(x.size),
            "nFinite": num(finite.sum()),
            "segments": num(n_seg),
            "xLim": np.array([[xlo, xhi]]),
            "yLim": np.array([[ylo, yhi]]),
            "xTicks": xt.reshape(1, -1),
            "yTicks": yt.reshape(1, -1),
            "slope": num(slope),
            "intercept": num(intercept),
            "corr": num(corr),
            "r2": num(corr ** 2),
            "arcLength": num(arc),
            "peakIdx": np.array(peaks, dtype=float).reshape(1, -1) + 1,
            "valleyIdx": np.array(valleys, dtype=float).reshape(1, -1) + 1,
            "keptIdx": kept.reshape(1, -1).astype(float) + 1,
        }]])
        return H["multi_out"](it, [data, info])

    return {"plotdata": (
        plotdata,
        "[data, info] = plotdata(x, y, 'Mode', 'line', 'MaxPoints', 500)\n"
        "دادهٔ آمادهٔ رسم نمودار خطی یا پراکندگی: ستون‌های data برابر "
        "[x y segmentId isPeak isValley] است (نقاط نامتناهی خط را به "
        "قطعه‌ها می‌شکنند) و info حدهای محور و تیک‌های خوش‌عدد، برازش "
        "خطی و همبستگی، طول کمان، اندیس قله‌ها و دره‌ها و اندیس نقاط "
        "نگه‌داشته‌شده با کاهش نمونهٔ LTTB را دارد.\n"
        "مثال: [data, info] = plotdata(0:0.1:6.3, sin(0:0.1:6.3))",
        (-1, 2), CAT)}
