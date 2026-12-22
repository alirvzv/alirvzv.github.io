"""Phase 704: stereo disparity and depth (stereovision).

Rectified pair, block matching along the scanline: for each integer
disparity the sum of absolute differences over a square window is
computed with integral images, the winner takes all, and a parabolic
fit through the three costs around the minimum gives sub-pixel
disparity.  Depth follows the pinhole relation Z = f*B/d; pixels
whose best match is still poor (occlusions, textureless areas) are
flagged in the validity mask instead of being given a fake depth.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def img(v, what):
        try:
            m = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"stereovision: {what} باید ماتریس عددی "
                            "باشد") from None
        if m.ndim != 2 or min(m.shape) < 3 \
                or not np.all(np.isfinite(m)):
            raise EvalError(f"stereovision: {what} باید تصویر عددی "
                            "متناهی دست‌کم 3×3 باشد")
        return m

    def box_sum(m, w):
        p = np.pad(m, w, mode="edge")
        c = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
        c[1:, 1:] = np.cumsum(np.cumsum(p, axis=0), axis=1)
        s = 2 * w + 1
        return (c[s:, s:] - c[:-s, s:] - c[s:, :-s] + c[:-s, :-s])

    def stereovision(it, a):
        if len(a) < 4 or len(a) % 2 != 0:
            raise EvalError("stereovision چهار ورودی و گزینه‌های جفت "
                            "نام-مقدار می‌خواهد: [disp, depth, info] = "
                            "stereovision(L, R, baseline, focal, "
                            "'MaxDisparity', 32)")
        L = img(a[0], "L")
        R = img(a[1], "R")
        if L.shape != R.shape:
            raise EvalError("stereovision: L و R باید هم‌اندازه باشند")
        if L.size > 2000000:
            raise EvalError("stereovision: تصویر از سقف 2 میلیون "
                            "پیکسل بزرگ‌تر است")
        baseline = float(H["scalar"](a[2]))
        focal = float(H["scalar"](a[3]))
        if not (np.isfinite(baseline) and baseline > 0):
            raise EvalError("stereovision: baseline (فاصلهٔ دو دوربین) "
                            "مثبت است")
        if not (np.isfinite(focal) and focal > 0):
            raise EvalError("stereovision: focal (فاصلهٔ کانونی به "
                            "پیکسل) مثبت است")
        opts = H["name_value"]("stereovision", list(a[4:]),
                               ["MaxDisparity", "Window", "MaxCost"])
        h, wd = L.shape
        dmax = int(H["scalar"](opts["MaxDisparity"])) \
            if "MaxDisparity" in opts else min(64, wd - 1)
        if dmax < 1 or dmax > wd - 1 or dmax > 512:
            raise EvalError("stereovision: MaxDisparity میان 1 و "
                            "پهنای تصویر منهای یک (و حداکثر 512) است")
        w = int(H["scalar"](opts["Window"])) if "Window" in opts else 2
        if w < 0 or w > 25:
            raise EvalError("stereovision: Window میان 0 و 25 است")
        max_cost = float(H["scalar"](opts["MaxCost"])) \
            if "MaxCost" in opts else np.inf
        if np.isnan(max_cost) or max_cost < 0:
            raise EvalError("stereovision: MaxCost نامنفی است")

        # Cost volume slice by slice: L(x) matches R(x-d).
        best = np.full((h, wd), np.inf)
        disp = np.zeros((h, wd))
        costs = np.empty((dmax + 1, h, wd))
        for d in range(dmax + 1):
            shifted = np.empty_like(R)
            if d == 0:
                shifted[:] = R
            else:
                shifted[:, d:] = R[:, :-d]
                shifted[:, :d] = R[:, :1]
            c = box_sum(np.abs(L - shifted), w)
            if d > 0:
                c[:, :d] = np.inf        # no source pixel there
            costs[d] = c
            better = c < best
            best = np.where(better, c, best)
            disp = np.where(better, float(d), disp)
        # Parabolic sub-pixel refinement around the integer minimum.
        di = disp.astype(int)
        sub = disp.copy()
        interior = (di > 0) & (di < dmax) & np.isfinite(best)
        if np.any(interior):
            idx = np.where(interior)
            c0 = costs[di[idx] - 1, idx[0], idx[1]]
            c1 = costs[di[idx], idx[0], idx[1]]
            c2 = costs[di[idx] + 1, idx[0], idx[1]]
            denom = c0 - 2 * c1 + c2
            ok = np.isfinite(c0) & np.isfinite(c2) & (denom > 1e-300)
            off = np.where(ok, 0.5 * (c0 - c2)
                           / np.where(ok, denom, 1.0), 0.0)
            sub[idx] = di[idx] + np.clip(off, -1.0, 1.0)
        win = float((2 * w + 1) ** 2)
        mean_cost = best / win
        valid = (mean_cost <= max_cost) & (sub > 0)
        depth = np.where(sub > 0, focal * baseline
                         / np.maximum(sub, 1e-300), np.inf)
        fields = ["valid", "cost", "validFraction", "medianDepth",
                  "medianDisparity"]
        finite_depth = depth[np.isfinite(depth)]
        row = {
            "valid": valid.astype(bool),
            "cost": mean_cost,
            "validFraction": num(valid.mean()),
            "medianDepth": num(np.median(finite_depth))
            if finite_depth.size else num(np.inf),
            "medianDisparity": num(np.median(sub)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [sub, depth, info])

    return {"stereovision": (
        stereovision,
        "[disp, depth, info] = stereovision(L, R, baseline, focal, "
        "'MaxDisparity', d, 'Window', w, 'MaxCost', c)\n"
        "بینایی استریوی یکسو‌شده: اختلاف منظر هر پیکسل L با تطبیق "
        "بلوکی (مجموع قدرمطلق اختلاف روی پنجره) و پالایش سهموی "
        "زیرپیکسلی، و عمق از رابطهٔ Z = focal*baseline/disp با همان "
        "واحد baseline. info ماسک اعتبار (هزینهٔ تطبیق زیر MaxCost و "
        "اختلاف منظر مثبت)، نقشهٔ هزینه و میانه‌ها را دارد.\n"
        "مثال: L = mod((1:20)'*7 + (1:30)*13, 17); "
        "R = [L(:,4:30), zeros(20,3)]; "
        "[disp, depth] = stereovision(L, R, 0.1, 500)",
        (-1, 3), "بینایی و صوت")}
