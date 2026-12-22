"""Phase 199: lpsens -- LP sensitivity analysis: shadow prices,
reduced costs, and exact allowable ranges for right-hand sides and
objective coefficients.  Ranges are computed by auxiliary LPs
(complementary-slackness characterisation of where the current
shadow price / primal optimum stays optimal), so degeneracy does
not corrupt them the way a naively chosen basis would."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def lpsens(it, a):
        if len(a) < 3:
            raise EvalError("lpsens: lpsens(c, A, b, 'Sense', 'min')")
        c = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
        A = np.asarray(H["as_array"](a[1]), dtype=float)
        if A.ndim == 1:
            A = A.reshape(1, -1)
        b = np.asarray(H["as_array"](a[2]), dtype=float).ravel()
        n = c.size
        if n == 0 or not np.isfinite(c).all():
            raise EvalError("lpsens: c بردار متناهیِ ناتهی است")
        if A.ndim != 2 or A.shape[1] != n or A.shape[0] != b.size \
                or not np.isfinite(A).all() or not np.isfinite(b).all():
            raise EvalError(f"lpsens: A ماتریس mx{n} و b بردار m است")
        m = A.shape[0]
        opts = H["name_value"]("lpsens", list(a[3:]),
                               ["Sense", "lb", "ub", "Aeq", "beq"])
        sense = "min"
        if "Sense" in opts:
            t = H["text_of"](opts["Sense"])
            if t is None or t.strip().lower() not in ("min", "max"):
                raise EvalError("lpsens: Sense یکی از 'min' و 'max' است")
            sense = t.strip().lower()
        sign = 1.0 if sense == "min" else -1.0
        c_int = sign * c

        def bound(name, default):
            if name not in opts:
                return np.full(n, default, dtype=float)
            v = np.asarray(H["as_array"](opts[name]), dtype=float)
            if v.size == 1:
                return np.full(n, float(v.ravel()[0]))
            if v.size != n:
                raise EvalError(f"lpsens: {name} اسکالر یا بردار {n} "
                                "است")
            return v.ravel().astype(float)

        lb = bound("lb", 0.0)
        ub = bound("ub", np.inf)
        if np.isnan(lb).any() or np.isnan(ub).any() or (lb > ub).any():
            raise EvalError("lpsens: lb <= ub و بی‌NaN است")
        Aeq = np.empty((0, n))
        beq = np.empty(0)
        if "Aeq" in opts or "beq" in opts:
            if "Aeq" not in opts or "beq" not in opts:
                raise EvalError("lpsens: Aeq و beq با هم می‌آیند")
            Aeq = np.asarray(H["as_array"](opts["Aeq"]), dtype=float)
            if Aeq.ndim == 1:
                Aeq = Aeq.reshape(1, -1)
            beq = np.asarray(H["as_array"](opts["beq"]),
                             dtype=float).ravel()
            if Aeq.ndim != 2 or Aeq.shape[1] != n or \
                    Aeq.shape[0] != beq.size or \
                    not np.isfinite(Aeq).all() or \
                    not np.isfinite(beq).all():
                raise EvalError("lpsens: Aeq ماتریس kx n و beq بردار "
                                "k است")
        meq = Aeq.shape[0]

        from scipy.optimize import linprog
        res = linprog(c_int, A_ub=A if m else None,
                      b_ub=b if m else None,
                      A_eq=Aeq if meq else None,
                      b_eq=beq if meq else None,
                      bounds=list(zip(lb, ub)), method="highs")
        if res.status == 2:
            raise EvalError("lpsens: مسئله ناشدنی است؛ حساسیت معنا "
                            "ندارد")
        if res.status == 3:
            raise EvalError("lpsens: مسئله بی‌کران است؛ بهینه‌ای نیست "
                            "که حساسیتش را بسنجیم")
        if not res.success:
            raise EvalError(f"lpsens: حل نشد: {res.message}")
        x = res.x
        fval = float(c @ x)

        # ---- standard form: min cz'z, E z = d, z >= 0
        # x_j = lb_j + z_j (finite lb), or z+ - z- (free); ub rows and
        # A rows get slacks; Aeq rows stay equalities.
        cols, cz, z_of_x = [], [], []
        offset = np.zeros(n)
        for j in range(n):
            if np.isfinite(lb[j]):
                offset[j] = lb[j]
                z_of_x.append([(len(cols), 1.0)])
                cols.append(("x", j, 1.0))
                cz.append(c_int[j])
            else:
                z_of_x.append([(len(cols), 1.0), (len(cols) + 1, -1.0)])
                cols.append(("x", j, 1.0))
                cz.append(c_int[j])
                cols.append(("x", j, -1.0))
                cz.append(-c_int[j])
        nx = len(cols)
        rows_E, dvec, row_kind = [], [], []   # kind: ('ineq',i)/('eq',i)/('ub',j)

        def x_row(coef):
            row = np.zeros(nx)
            rhs_shift = 0.0
            for j in range(n):
                rhs_shift += coef[j] * offset[j]
                for zi, s in z_of_x[j]:
                    row[zi] += coef[j] * s
            return row, rhs_shift

        for i in range(m):
            row, sh = x_row(A[i])
            rows_E.append(row)
            dvec.append(b[i] - sh)
            row_kind.append(("ineq", i))
        for i in range(meq):
            row, sh = x_row(Aeq[i])
            rows_E.append(row)
            dvec.append(beq[i] - sh)
            row_kind.append(("eq", i))
        for j in range(n):
            if np.isfinite(ub[j]) and np.isfinite(lb[j]):
                row = np.zeros(nx)
                row[z_of_x[j][0][0]] = 1.0
                rows_E.append(row)
                dvec.append(ub[j] - lb[j])
                row_kind.append(("ub", j))
            elif np.isfinite(ub[j]):      # free var with upper bound
                row, sh = x_row(np.eye(n)[j])
                rows_E.append(row)
                dvec.append(ub[j] - sh)
                row_kind.append(("ub", j))
        nrow = len(rows_E)
        nslack = sum(1 for k, _ in row_kind if k != "eq")
        E = np.zeros((nrow, nx + nslack))
        cz = list(cz) + [0.0] * nslack
        sidx = nx
        slack_of_row = {}
        for r in range(nrow):
            E[r, :nx] = rows_E[r]
            if row_kind[r][0] != "eq":
                E[r, sidx] = 1.0
                slack_of_row[r] = sidx
                sidx += 1
        dvec = np.array(dvec)
        cz = np.array(cz)
        N = E.shape[1]
        # primal z from x
        z = np.zeros(N)
        for j in range(n):
            if np.isfinite(lb[j]):
                z[z_of_x[j][0][0]] = x[j] - lb[j]
            else:
                z[z_of_x[j][0][0]] = max(x[j], 0.0)
                z[z_of_x[j][1][0]] = max(-x[j], 0.0)
        for r, si in slack_of_row.items():
            z[si] = dvec[r] - E[r, :nx] @ z[:nx]
        z[np.abs(z) < 1e-10] = 0.0

        # ---- dual optimum y*: max d'y s.t. E'y <= cz
        dres = linprog(-dvec, A_ub=E.T, b_ub=cz,
                       bounds=[(None, None)] * nrow, method="highs")
        if not dres.success:
            raise EvalError("lpsens: دوگان حل نشد؛ مسئله را بنگر")
        y = dres.x
        rc = cz - E.T @ y
        rc[np.abs(rc) < 1e-9] = 0.0

        # shadow prices: dV/db in the original sense
        shadow = np.zeros(m)
        eq_shadow = np.zeros(meq)
        for r, (kind, i) in enumerate(row_kind):
            if kind == "ineq":
                shadow[i] = sign * y[r]
            elif kind == "eq":
                eq_shadow[i] = sign * y[r]
        reduced = np.zeros(n)
        for j in range(n):
            zi = z_of_x[j][0][0]
            reduced[j] = sign * rc[zi]

        # ---- allowable b ranges: max/min delta s.t. E z =
        # d + delta e_r, z >= 0, z_k = 0 where rc_k > 0
        def b_range(r):
            bounds = [(0, 0) if rc[k] > 1e-7 else (0, None)
                      for k in range(N)] + [(None, None)]
            Aeq2 = np.column_stack([E, -np.eye(nrow)[:, r]])
            out = []
            for sgn in (1.0, -1.0):       # min delta, then max delta
                obj = np.zeros(N + 1)
                obj[-1] = sgn
                rr = linprog(obj, A_eq=Aeq2, b_eq=dvec, bounds=bounds,
                             method="highs")
                if rr.status == 3:
                    out.append(-np.inf if sgn > 0 else np.inf)
                elif rr.success:
                    out.append(rr.x[-1])
                else:
                    out.append(0.0)
            return out[0], out[1]

        b_ranges = np.zeros((m, 2))
        eq_ranges = np.zeros((meq, 2))
        for r, (kind, i) in enumerate(row_kind):
            if kind == "ub":
                continue
            lo_d, hi_d = b_range(r)
            base = b[i] if kind == "ineq" else beq[i]
            if kind == "ineq":
                b_ranges[i] = [base + lo_d, base + hi_d]
            else:
                eq_ranges[i] = [base + lo_d, base + hi_d]

        # ---- allowable c ranges: max/min delta s.t. exists y with
        # E'y <= cz + delta v_j and equality where z_k > 0
        def c_range(j):
            v = np.zeros(N)
            for zi, s in z_of_x[j]:
                v[zi] = s
            # variables [y (nrow), delta]; constraints:
            # E'y - delta v <= cz ; (E'y)_k - delta v_k = cz_k if z_k>0
            Aub = np.column_stack([E.T, -v])
            pos = [k for k in range(N) if z[k] > 1e-7]
            Aeq2 = Aub[pos] if pos else None
            beq2 = cz[pos] if pos else None
            out = []
            for sgn in (1.0, -1.0):
                obj = np.zeros(nrow + 1)
                obj[-1] = sgn
                rr = linprog(obj, A_ub=Aub, b_ub=cz, A_eq=Aeq2,
                             b_eq=beq2,
                             bounds=[(None, None)] * (nrow + 1),
                             method="highs")
                if rr.status == 3:
                    out.append(-np.inf if sgn > 0 else np.inf)
                elif rr.success:
                    out.append(rr.x[-1])
                else:
                    out.append(0.0)
            return out[0], out[1]     # delta range for c_int[j]

        c_ranges = np.zeros((n, 2))
        for j in range(n):
            lo_d, hi_d = c_range(j)
            if sense == "min":
                c_ranges[j] = [c[j] + lo_d, c[j] + hi_d]
            else:
                # c_int = -c: delta_c = -delta_int
                c_ranges[j] = [c[j] - hi_d, c[j] - lo_d]

        info = H["StructArray"](
            ["x", "fval", "reducedCosts", "cRanges", "slack",
             "eqShadow", "eqRanges", "Sense"],
            [[{"x": x.reshape(-1, 1),
               "fval": np.array([[fval]]),
               "reducedCosts": reduced.reshape(-1, 1),
               "cRanges": c_ranges,
               "slack": (b - A @ x).reshape(-1, 1) if m
                        else np.empty((0, 1)),
               "eqShadow": eq_shadow.reshape(-1, 1),
               "eqRanges": eq_ranges,
               "Sense": sense}]])
        return H["multi_out"](it, [shadow.reshape(-1, 1), b_ranges,
                                   info])

    cat = "جعبه‌ابزار مهندسی صنایع"
    return {
        "lpsens": (lpsens,
            "[shadow, bRanges, info] = lpsens(c, A, b, 'Sense', 'min', 'lb', lb, 'ub', ub, 'Aeq', Aeq, 'beq', beq)\n"
            "تحلیل حساسیت LP بهینه: shadow(i) قیمت سایهٔ قید i است (نرخ تغییر مقدار بهینه به ازای واحد افزایش b(i)؛ در کمینه‌سازی با قید <= نامثبت و در بیشینه‌سازی نامنفی) و bRanges(i,:) بازهٔ مطلق b(i) است که در آن همین قیمت سایه برقرار می‌ماند. info ساختار x و fval و reducedCosts (هزینهٔ کاهش‌یافتهٔ هر متغیر) و cRanges (بازهٔ مطلق هر ضریب هدف که در آن جواب بهینهٔ فعلی بهینه می‌ماند) و slack و eqShadow و eqRanges قیدهای تساوی است. lb پیش‌فرض 0 و ub پیش‌فرض Inf است و متغیر آزاد lb برابر -inf می‌خواهد. بازه‌ها با LP کمکی و مکمل‌بودن دقیق‌اند، نه تقریب پایه‌ای. ناشدنی و بی‌کران خطاست.\n"
            "مثال: [shadow, bRanges, info] = lpsens([-3; -5], [1 0; 0 2; 3 2], [4; 12; 18])",
            (-1, 3), cat),
    }
