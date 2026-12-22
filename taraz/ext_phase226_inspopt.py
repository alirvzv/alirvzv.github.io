"""Phase 226: optimal inspection and age replacement.

inspopt: failures arrive as a Poisson process of rate lambda and
stay undetected until the next perfect inspection, T apart. An
inspection costs ci, repairing a found failure cf, and undetected
downtime costs cd per unit time. Expected undetected downtime per
cycle is lambda*T^2/2, so the cost rate
    ci/T + lambda*cf + cd*lambda*T/2
is minimised at T* = sqrt(2*ci/(cd*lambda)).

agereplace: a unit with Weibull(beta, eta) life is replaced
preventively at age T (cost cp) or on failure (cost cf > cp),
whichever comes first. The long-run cost rate
    (cp*R(T) + cf*F(T)) / E[min(life, T)]
is minimised numerically; for beta <= 1 (no ageing) preventive
replacement never pays and T = Inf is returned."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def positive(fname, name, v, allow_zero=False):
        x = H["scalar"](v)
        if isinstance(x, complex) or not np.isfinite(x) or \
                x < 0 or (x == 0 and not allow_zero):
            raise EvalError(
                f"{fname}: {name} باید عدد "
                f"{'نامنفی' if allow_zero else 'مثبت'} باشد")
        return float(x)

    def inspopt(it, a):
        if len(a) != 4:
            raise EvalError(
                "inspopt چهار ورودی می‌خواهد: [T, cost, info] = "
                "inspopt(lambda, ci, cd, cf)")
        lam = positive("inspopt", "lambda", a[0])
        ci = positive("inspopt", "ci", a[1])
        cd = positive("inspopt", "cd", a[2])
        cf = positive("inspopt", "cf", a[3], allow_zero=True)
        T = float(np.sqrt(2 * ci / (cd * lam)))
        insp_rate = ci / T
        down_rate = cd * lam * T / 2
        repair_rate = lam * cf
        cost = insp_rate + down_rate + repair_rate
        info = H["StructArray"](
            ["inspectionRate", "downtimeRate", "repairRate",
             "expDowntimePerCycle", "expFailuresPerCycle"],
            [[{"inspectionRate": np.array([[insp_rate]]),
               "downtimeRate": np.array([[down_rate]]),
               "repairRate": np.array([[repair_rate]]),
               "expDowntimePerCycle": np.array([[lam * T * T / 2]]),
               "expFailuresPerCycle": np.array([[lam * T]])}]])
        return H["multi_out"](it, [np.array([[T]]),
                                   np.array([[cost]]), info])

    def agereplace(it, a):
        if len(a) != 4:
            raise EvalError(
                "agereplace چهار ورودی می‌خواهد: [T, cost, info] = "
                "agereplace(beta, eta, cp, cf)")
        from scipy.optimize import minimize_scalar
        from scipy.special import gammainc, gamma
        beta = positive("agereplace", "beta", a[0])
        eta = positive("agereplace", "eta", a[1])
        cp = positive("agereplace", "cp", a[2])
        cf = positive("agereplace", "cf", a[3])
        if cf <= cp:
            raise EvalError(
                "agereplace: هزینهٔ تعویض پس از خرابی cf باید از "
                "هزینهٔ تعویض پیشگیرانه cp بیشتر باشد")
        mean_life = eta * gamma(1 + 1 / beta)

        def rate(T):
            # R(T) = exp(-(T/eta)^beta);
            # E[min(life,T)] = integral_0^T R = eta/beta *
            # gamma(1/beta) * P(1/beta, (T/eta)^beta) with P the
            # regularised lower incomplete gamma.
            u = (T / eta) ** beta
            R = np.exp(-u)
            cycle = (eta / beta) * gamma(1 / beta) * \
                gammainc(1 / beta, u)
            return (cp * R + cf * (1 - R)) / cycle, R, cycle

        if beta <= 1:
            T, cost = np.inf, cf / mean_life
            R, cycle = 0.0, mean_life
        else:
            # Bracket on a log grid first so the bounded search
            # cannot settle on a boundary artefact.
            grid = eta * np.logspace(-3, 1.5, 400)
            vals = [rate(t)[0] for t in grid]
            t0 = grid[int(np.argmin(vals))]
            r = minimize_scalar(lambda t: rate(t)[0],
                                bounds=(t0 / 3, t0 * 3),
                                method="bounded",
                                options={"xatol": eta * 1e-12})
            T = float(r.x)
            cost, R, cycle = rate(T)
            if cost >= cf / mean_life:
                T, cost, R, cycle = np.inf, cf / mean_life, 0.0, \
                    mean_life
        info = H["StructArray"](
            ["meanLife", "runToFailureRate", "probPreventive",
             "expCycleLength"],
            [[{"meanLife": np.array([[float(mean_life)]]),
               "runToFailureRate": np.array([[cf / mean_life]]),
               "probPreventive": np.array([[float(R)]]),
               "expCycleLength": np.array([[float(cycle)]])}]])
        return H["multi_out"](it, [np.array([[T]]),
                                   np.array([[float(cost)]]), info])

    return {
        "inspopt": (inspopt,
            "[T, cost, info] = inspopt(lambda, ci, cd, cf)\n"
            "فاصلهٔ بهینهٔ بازرسی: خرابی‌ها فرایند پواسون با نرخ "
            "lambda هستند و تا بازرسی کامل بعدی ناشناخته می‌مانند؛ "
            "هر بازرسی ci، تعمیر خرابی یافت‌شده cf و هر واحد زمان "
            "توقف ناشناخته cd هزینه دارد. توقف ناشناختهٔ مورد "
            "انتظار در هر چرخه lambda*T^2/2 است، پس نرخ هزینه "
            "ci/T+lambda*cf+cd*lambda*T/2 در "
            "T=sqrt(2*ci/(cd*lambda)) کمینه می‌شود و در بهینه نرخ "
            "هزینهٔ بازرسی و توقف برابرند. info تجزیهٔ نرخ هزینه و "
            "توقف و شمار خرابی مورد انتظار هر چرخه را دارد. خروجی "
            "تکی همان T است.\n"
            "مثال: [T, cost] = inspopt(0.1, 50, 100, 200)",
            (4, 3), "جعبه‌ابزار مهندسی صنایع"),
        "agereplace": (agereplace,
            "[T, cost, info] = agereplace(beta, eta, cp, cf)\n"
            "تعویض پیشگیرانهٔ سنی بهینه: عمر واحد ویبول با شکل beta "
            "و مقیاس eta است و واحد در سن T با هزینهٔ cp یا هنگام "
            "خرابی با هزینهٔ cf (بیشتر از cp)، هرکدام زودتر، تعویض "
            "می‌شود. نرخ هزینهٔ بلندمدت "
            "(cp*R(T)+cf*F(T))/E[min(life,T)] عددی کمینه می‌شود؛ "
            "با beta<=1 واحد پیر نمی‌شود و تعویض پیشگیرانه هرگز "
            "نمی‌ارزد، پس T=Inf و نرخ کار تا خرابی برمی‌گردد. info "
            "عمر میانگین، نرخ کار تا خرابی، احتمال تعویض پیشگیرانه "
            "و طول چرخهٔ مورد انتظار را دارد. خروجی تکی همان T "
            "است.\n"
            "مثال: [T, cost] = agereplace(2, 100, 10, 100)",
            (4, 3), "جعبه‌ابزار مهندسی صنایع"),
    }
