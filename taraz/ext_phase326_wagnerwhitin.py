"""Phase 326: capacitated single-item lot sizing, exact DP.

clsp (phase 196) is the multi-item MILP; this is the classic
single-item Wagner-Whitin problem extended with a per-period
production capacity, solved exactly by dynamic programming over
ending inventory.  Demand D(t) is integer, producing in period t
costs setup K plus c per unit, holding one unit from t to t+1
costs h, capacity cap(t) bounds production, backlog is not
allowed and terminal inventory is zero:

    F_t(I) = min over I' of [ F_{t-1}(I')
             + K*1{q>0} + c q + h I ],
    q = D(t) + I - I',  0 <= q <= cap(t).

With cap = Inf the solution has the Wagner-Whitin zero-inventory
property (produce only when entering inventory is zero); finite
capacity is exactly what breaks it, forcing pre-production.
State space is (periods x total demand); a guard rejects sizes
where the exact DP would be irresponsible and points at clsp.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v, allow_inf=False):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"wagnerwhitin: {name} باید بردار عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"wagnerwhitin: {name} باید بردار عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"wagnerwhitin: {name} بردار ناتهی می‌خواهد")
        if np.any(np.isnan(a)) or (not allow_inf
                                   and not np.all(np.isfinite(a))):
            raise EvalError(
                f"wagnerwhitin: {name} مقدار نامتناهی یا NaN دارد")
        return a.ravel()

    def wagnerwhitin(it, a):
        if len(a) != 5:
            raise EvalError(
                "wagnerwhitin پنج ورودی می‌خواهد: [q, cost, info] = "
                "wagnerwhitin(D, K, h, c, cap)")
        D = vec("D", a[0])
        T = D.size
        K = H["scalar"](a[1])
        h = H["scalar"](a[2])
        cvec = vec("c", a[3])
        cap = vec("cap", a[4], allow_inf=True)
        if cvec.size == 1:
            cvec = np.full(T, cvec[0])
        if cap.size == 1:
            cap = np.full(T, cap[0])
        if cvec.size != T or cap.size != T:
            raise EvalError(
                "wagnerwhitin: c و cap اسکالر یا هم‌طول D هستند، "
                "یک مؤلفه برای هر دوره")
        if np.any(D < 0) or np.any(D != np.round(D)):
            raise EvalError(
                "wagnerwhitin: D تقاضای هر دوره، صحیح و نامنفی است")
        if not np.isfinite(K) or K < 0:
            raise EvalError(
                "wagnerwhitin: K هزینهٔ راه‌اندازی و نامنفی است")
        if not np.isfinite(h) or h < 0:
            raise EvalError(
                "wagnerwhitin: h هزینهٔ نگهداری هر واحد در دوره و "
                "نامنفی است")
        if np.any(cvec < 0):
            raise EvalError(
                "wagnerwhitin: c هزینهٔ تولید هر واحد و نامنفی است")
        if np.any(cap < 0):
            raise EvalError(
                "wagnerwhitin: cap ظرفیت تولید هر دوره و نامنفی "
                "است (Inf یعنی بی‌ظرفیت)")
        D = D.astype(int)
        total = int(D.sum())
        if np.any(np.cumsum(np.minimum(cap, total + 1))
                  < np.cumsum(D)):
            raise EvalError(
                "wagnerwhitin: ظرفیت تجمعی تا دوره‌ای از تقاضای "
                "تجمعی کمتر است؛ بدون پس‌افت مسئله شدنی نیست")
        if T * (total + 1) ** 2 > 50_000_000:
            raise EvalError(
                "wagnerwhitin: فضای حالت DP دقیق برای این اندازه "
                "بزرگ است؛ برای مسئلهٔ بزرگ clsp ابزار درست است")
        # F[I] = min cost up to previous period ending with I.
        INF = np.inf
        F = np.full(total + 1, INF)
        F[0] = 0.0
        parents = []
        for t in range(T):
            Ft = np.full(total + 1, INF)
            par = np.full(total + 1, -1, dtype=int)
            cap_t = min(cap[t], total + 1)
            for I_out in range(total + 1):
                # q = D[t] + I_out - I_in in [0, cap_t]
                lo = max(0, D[t] + I_out - int(np.floor(cap_t)))
                hi = min(total, D[t] + I_out)
                for I_in in range(lo, hi + 1):
                    if not np.isfinite(F[I_in]):
                        continue
                    q = D[t] + I_out - I_in
                    val = (F[I_in] + (K if q > 0 else 0.0)
                           + cvec[t] * q + h * I_out)
                    if val < Ft[I_out] - 1e-12:
                        Ft[I_out] = val
                        par[I_out] = I_in
            parents.append(par)
            F = Ft
        if not np.isfinite(F[0]):
            raise EvalError("wagnerwhitin: مسئله شدنی نیست")
        cost = float(F[0])
        inv = np.zeros(T, dtype=int)
        q = np.zeros(T, dtype=int)
        I_out = 0
        for t in range(T - 1, -1, -1):
            I_in = parents[t][I_out]
            inv[t] = I_out
            q[t] = D[t] + I_out - I_in
            I_out = I_in
        setups = int(np.sum(q > 0))
        info = H["StructArray"](
            ["inventory", "setups", "setupCost", "holdingCost",
             "prodCost"],
            [[{"inventory": inv.astype(float).reshape(1, -1),
               "setups": np.array([[float(setups)]]),
               "setupCost": np.array([[float(K * setups)]]),
               "holdingCost": np.array([[float(h * inv.sum())]]),
               "prodCost": np.array(
                   [[float(cvec @ q)]])}]])
        return H["multi_out"](
            it, [q.astype(float).reshape(1, -1),
                 np.array([[cost]]), info])

    help_text = (
        "[q, cost, info] = wagnerwhitin(D, K, h, c, cap)\n"
        "تعیین اندازهٔ دستهٔ تک‌قلم ظرفیت‌دار، دقیق با "
        "برنامه‌ریزی پویا روی موجودی پایان دوره: D(t) تقاضای صحیح "
        "دورهٔ t، K هزینهٔ راه‌اندازی، h هزینهٔ نگهداری هر واحد "
        "در دوره، c هزینهٔ تولید هر واحد و cap(t) ظرفیت تولید "
        "دوره است (c و cap اسکالر یا بردار؛ cap برابر Inf یعنی "
        "بی‌ظرفیت). پس‌افت مجاز نیست و موجودی پایانی صفر است. با "
        "cap بی‌نهایت جواب خاصیت موجودی صفر واگنر-ویتین را دارد "
        "(تولید فقط وقتی موجودی ورودی صفر است) و ظرفیت متناهی "
        "دقیقاً همان است که این خاصیت را می‌شکند و پیش‌تولید را "
        "تحمیل می‌کند. q(t) تولید دوره، cost مجموع بهینهٔ "
        "راه‌اندازی و تولید و نگهداری و info.inventory موجودی "
        "پایان هر دوره و تفکیک هزینه‌هاست. خروجی تکی همان q "
        "است.\n"
        "مثال: [q, cost, info] = wagnerwhitin([10 20 10], 100, "
        "1, 0, Inf)")
    return {"wagnerwhitin": (wagnerwhitin, help_text, (5, 3),
                              "جعبه‌ابزار مهندسی صنایع")}
