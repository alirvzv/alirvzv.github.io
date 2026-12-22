"""Phase 237: sigma level, DPMO and yield."""

from statistics import NormalDist

_NORM = NormalDist()


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"sixsigma: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"sixsigma: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0:
            raise EvalError(f"sixsigma: {what} باید بردار ناتهی باشد")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"sixsigma: {what} نباید NaN یا Inf داشته باشد")
        return a.ravel()

    def sixsigma(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "sixsigma سه یا چهار ورودی می‌خواهد: "
                "sixsigma(defects, units, opportunities) یا با shift")
        defects = _vec(a[0], "defects (شمار عیب)")
        units = _vec(a[1], "units (شمار واحد)")
        opp = _vec(a[2], "opportunities (فرصت عیب در هر واحد)")
        shift = 1.5
        if len(a) == 4:
            s = _vec(a[3], "shift (جابه‌جایی بلندمدت)")
            if s.size != 1 or s[0] < 0:
                raise EvalError(
                    "sixsigma: shift اسکالر نامنفی است (پیش‌فرض 1.5)")
            shift = float(s[0])
        size = max(defects.size, units.size, opp.size)
        for name, v in (("defects", defects), ("units", units),
                        ("opportunities", opp)):
            if v.size not in (1, size):
                raise EvalError(
                    f"sixsigma: {name} باید اسکالر یا هم‌اندازهٔ بقیه "
                    "باشد")
        defects = np.broadcast_to(defects, (size,)).astype(float)
        units = np.broadcast_to(units, (size,)).astype(float)
        opp = np.broadcast_to(opp, (size,)).astype(float)
        if np.any(defects < 0):
            raise EvalError("sixsigma: شمار عیب منفی نمی‌شود")
        if np.any(units <= 0):
            raise EvalError("sixsigma: شمار واحد باید مثبت باشد")
        if np.any(opp <= 0):
            raise EvalError(
                "sixsigma: فرصت عیب در هر واحد باید مثبت باشد")
        total_opp = units * opp
        if np.any(defects > total_opp):
            raise EvalError(
                "sixsigma: عیب‌ها از کل فرصت‌ها بیشترند؛ احتمال عیب "
                "در هر فرصت از 1 می‌گذرد و سطح سیگما معنا ندارد")
        dpu = defects / units
        p_opp = defects / total_opp
        dpmo = p_opp * 1e6
        yield_opp = 1.0 - p_opp
        # Poisson first-pass yield: P(no defect in a unit) = exp(-DPU).
        fpy = np.exp(-dpu)
        z = np.empty(size)
        for i in range(size):
            if p_opp[i] == 0:
                z[i] = np.inf
            elif p_opp[i] >= 1:
                z[i] = -np.inf
            else:
                z[i] = _NORM.inv_cdf(1.0 - p_opp[i])
        sigma_level = z + shift
        table = np.column_stack(
            [dpu, dpmo, yield_opp, fpy, z, sigma_level])
        fields = ["dpmo", "sigmaLevel", "yieldPerOpportunity",
                  "firstPassYield", "shift"]
        summary = H["StructArray"](fields, [[{
            "dpmo": dpmo.reshape(1, -1),
            "sigmaLevel": sigma_level.reshape(1, -1),
            "yieldPerOpportunity": yield_opp.reshape(1, -1),
            "firstPassYield": fpy.reshape(1, -1),
            "shift": np.array([[shift]]),
        }]])
        return H["multi_out"](it, [table, summary])

    help_text = (
        "[table, summary] = sixsigma(defects, units, opportunities)  "
        "یا  sixsigma(defects, units, opportunities, shift)\n"
        "سطح سیگما و DPMO: از شمار عیب، شمار واحد و فرصت عیب هر واحد، "
        "عیب در واحد DPU، عیب در میلیون فرصت DPMO، بازده هر فرصت "
        "1-p، بازده عبور نخست پواسونی exp(-DPU) و سطح سیگما "
        "Phi^-1(1-p)+shift (جابه‌جایی بلندمدت پیش‌فرض 1.5؛ پس 3.4 "
        "DPMO یعنی سیگمای 6) حساب می‌شود. ورودی‌ها برداری و قابل پخش "
        "اسکالری‌اند؛ ستون‌های table: [DPU، DPMO، بازده فرصت، بازده "
        "عبور نخست، Z کوتاه‌مدت، سطح سیگما].\n"
        "مثال: [t, s] = sixsigma(50, 1000, 10)")
    return {"sixsigma": (sixsigma, help_text, (-1, 2),
                         "جعبه‌ابزار مهندسی صنایع")}
