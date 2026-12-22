"""Phase 668: seisstats -- earthquake catalogue statistics.

Gutenberg-Richter b-value by Aki maximum likelihood with bin-width
correction (completeness magnitude Mc by maximum curvature unless
given), Shi-Bolt standard error, annual a-value, exceedance rate /
return period / Poisson probability for a target magnitude, total
seismic moment and radiated energy with equivalent magnitude, and
an Omori-Utsu aftershock-decay fit (profile-likelihood grid search
over p and c) when aftershock times are supplied.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "علوم زمین و محیط زیست"
    OPTS = ["Mc", "BinWidth", "TargetMag", "ForecastYears", "TimesDays"]

    def seisstats(it, a):
        if len(a) < 2:
            raise EvalError("seisstats: [b, info] = seisstats(mags, "
                            "durationYears, 'TargetMag', 6)")
        ma = H["as_array"](a[0])
        if isinstance(ma, str):
            raise EvalError("seisstats: mags باید عددی باشد")
        mags = np.asarray(ma, dtype=float).ravel()
        if mags.size < 5 or mags.size > 1000000 \
                or not np.all(np.isfinite(mags)):
            raise EvalError("seisstats: mags دست‌کم ۵ بزرگی متناهی "
                            "کاتالوگ است")
        if np.any((mags < -2) | (mags > 10)):
            raise EvalError("seisstats: بزرگی میان ‎-2‎ و 10 است")
        duration = float(H["scalar"](a[1]))
        if duration <= 0:
            raise EvalError("seisstats: durationYears مثبت است")
        opts = H["name_value"]("seisstats", list(a[2:]), OPTS)
        bin_w = float(H["scalar"](opts["BinWidth"])) \
            if "BinWidth" in opts else 0.1
        if not 0 < bin_w <= 1:
            raise EvalError("seisstats: BinWidth میان صفر و 1 است")
        target = float(H["scalar"](opts["TargetMag"])) \
            if "TargetMag" in opts else 6.0
        if not -2 <= target <= 10:
            raise EvalError("seisstats: TargetMag میان ‎-2‎ و 10 است")
        forecast = float(H["scalar"](opts["ForecastYears"])) \
            if "ForecastYears" in opts else 1.0
        if forecast <= 0:
            raise EvalError("seisstats: ForecastYears مثبت است")

        if "Mc" in opts:
            mc = float(H["scalar"](opts["Mc"]))
            if not -2 <= mc <= 10:
                raise EvalError("seisstats: Mc میان ‎-2‎ و 10 است")
        else:
            edges = np.arange(np.floor(mags.min() / bin_w) * bin_w,
                              mags.max() + bin_w, bin_w)
            counts, _ = np.histogram(mags, bins=edges)
            mc = float(edges[int(np.argmax(counts))])
        above = mags[mags >= mc - 1e-9]
        n_above = above.size
        if n_above < 2:
            raise EvalError("seisstats: رویداد بالای Mc برای برآورد b "
                            "کافی نیست")
        mean_above = float(above.mean())
        denom = mean_above - (mc - bin_w / 2.0)
        if denom <= 0:
            raise EvalError("seisstats: میانگین بزرگی بالای Mc از Mc "
                            "بزرگ‌تر نیست؛ Mc را پایین بیاورید")
        b = math.log10(math.e) / denom
        if n_above > 2:
            var = float(np.sum((above - mean_above) ** 2)
                        / (n_above * (n_above - 1)))
            b_sigma = 2.30 * b ** 2 * math.sqrt(var)
        else:
            b_sigma = float("nan")
        a_annual = math.log10(n_above / duration) + b * mc
        rate_target = 10 ** (a_annual - b * target)
        return_period = 1.0 / rate_target if rate_target > 0 \
            else float("inf")
        prob = 1.0 - math.exp(-rate_target * forecast)

        moments = 10 ** (1.5 * mags + 9.1)
        energies = 10 ** (1.5 * mags + 4.8)
        total_moment = float(moments.sum())
        equiv_mw = (math.log10(total_moment) - 9.1) / 1.5

        omori_p = omori_c = omori_k = float("nan")
        if "TimesDays" in opts:
            ta = H["as_array"](opts["TimesDays"])
            if isinstance(ta, str):
                raise EvalError("seisstats: TimesDays باید عددی باشد")
            times = np.asarray(ta, dtype=float).ravel()
            if times.size < 10 or not np.all(np.isfinite(times)) \
                    or np.any(times < 0):
                raise EvalError("seisstats: TimesDays دست‌کم ۱۰ زمان "
                                "نامنفی پس‌لرزه (روز) است")
            t_end = float(times.max())
            if t_end <= 0:
                raise EvalError("seisstats: TimesDays بازهٔ مثبت دارد")
            n_t = times.size

            def profile_ll(p, c):
                if abs(p - 1.0) < 1e-9:
                    integ = math.log((t_end + c) / c)
                else:
                    integ = ((t_end + c) ** (1 - p) - c ** (1 - p)) \
                        / (1 - p)
                if integ <= 0:
                    return -math.inf, 0.0
                k = n_t / integ
                ll = n_t * math.log(k) \
                    - p * float(np.sum(np.log(times + c))) - n_t
                return ll, k

            best = (-math.inf, 1.0, 0.01, 0.0)
            p_grid = np.linspace(0.2, 2.5, 116)
            c_grid = np.logspace(-5, 0, 101)
            for p in p_grid:
                # Vectorise over c coarsely, then refine around best.
                for c in c_grid[::2]:
                    ll, k = profile_ll(float(p), float(c))
                    if ll > best[0]:
                        best = (ll, float(p), float(c), k)
            for _ in range(3):
                _, p0, c0, _ = best
                for p in np.linspace(max(0.05, p0 - 0.04), p0 + 0.04, 41):
                    for c in c0 * np.logspace(-0.3, 0.3, 41):
                        ll, k = profile_ll(float(p), float(c))
                        if ll > best[0]:
                            best = (ll, float(p), float(c), k)
            omori_p, omori_c, omori_k = best[1], best[2], best[3]

        def num(val):
            return np.array([[float(val)]])

        fields = ["bValue", "bSigma", "aValueAnnual", "mc",
                  "nEvents", "nAboveMc", "meanMagAboveMc", "maxMag",
                  "ratePerYearTarget", "returnPeriodYears",
                  "probAtLeastOne", "targetMag", "forecastYears",
                  "totalMomentNm", "equivalentMw", "totalEnergyJ",
                  "omoriP", "omoriCDays", "omoriK"]
        row = {
            "bValue": num(b),
            "bSigma": num(b_sigma),
            "aValueAnnual": num(a_annual),
            "mc": num(mc),
            "nEvents": num(mags.size),
            "nAboveMc": num(n_above),
            "meanMagAboveMc": num(mean_above),
            "maxMag": num(mags.max()),
            "ratePerYearTarget": num(rate_target),
            "returnPeriodYears": num(return_period),
            "probAtLeastOne": num(prob),
            "targetMag": num(target),
            "forecastYears": num(forecast),
            "totalMomentNm": num(total_moment),
            "equivalentMw": num(equiv_mw),
            "totalEnergyJ": num(energies.sum()),
            "omoriP": num(omori_p),
            "omoriCDays": num(omori_c),
            "omoriK": num(omori_k),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [num(b), info])

    return {"seisstats": (
        seisstats,
        "[b, info] = seisstats(mags, durationYears, 'TargetMag', 6, "
        "'ForecastYears', 10)\n"
        "آمار کاتالوگ زلزله: مقدار b گوتنبرگ–ریشتر با بیشینهٔ درست‌نمایی "
        "آکی و تصحیح پهنای بین (Mc با روش بیشینهٔ انحنا یا گزینهٔ Mc)، "
        "خطای استاندارد شی–بولت، مقدار a سالانه، نرخ سالانه و دورهٔ "
        "بازگشت و احتمال پواسونی دست‌کم یک رویداد با بزرگی TargetMag، "
        "گشتاور لرزه‌ای و انرژی کل و بزرگی معادل آن، و با TimesDays "
        "برازش قانون اوموری–اوتسو پس‌لرزه‌ها (p و c و K).\n"
        "مثال: [b, info] = seisstats([4.1 4.3 4.0 4.8 5.2 4.4 4.2 "
        "5.9 4.6 4.1], 5, 'Mc', 4.0)",
        (-1, 2), CAT)}
