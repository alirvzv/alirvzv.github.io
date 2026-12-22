"""Phase 801: powerflow -- AC power flow by Newton-Raphson.

Bus matrix rows are [type P Q V thetaDeg] in per unit with
MATPOWER type codes (1 = PQ, 2 = PV, 3 = slack, exactly one
slack).  P and Q are specified injections (generation positive,
load negative); for PV buses P and V are specified, for the slack
V and theta.  Branch rows are [from to r x b] with b the total
line-charging susceptance.  The full Newton-Raphson iteration with
the analytic Jacobian runs to a mismatch tolerance (default
1e-10 pu, at most 50 iterations); non-convergence is an error,
never a silent approximate answer.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(value, name, cols):
        try:
            arr = np.asarray(H["as_array"](value), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"{name}: ورودی ماتریس عددی است") \
                from None
        if arr.ndim != 2 or arr.shape[1] != cols or arr.shape[0] == 0:
            raise EvalError(
                f"{name}: ماتریس باید {cols} ستون و دست‌کم یک "
                "سطر داشته باشد")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: عضو نامتناهی پذیرفته نیست")
        return arr

    def powerflow(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "powerflow دو یا سه ورودی می‌خواهد: "
                "[busOut, info] = powerflow(bus, branch, tol)")
        bus = matrix(a[0], "powerflow: bus", 5)
        branch = matrix(a[1], "powerflow: branch", 5)
        tol = 1e-10
        if len(a) == 3:
            try:
                tol = float(H["scalar"](a[2]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("powerflow: tol اسکالر است") \
                    from None
            if not math.isfinite(tol) or tol <= 0:
                raise EvalError("powerflow: tol باید مثبت باشد")
        n = bus.shape[0]
        if n > 200 or branch.shape[0] > 1000:
            raise EvalError("powerflow: شبکه بیش از ۲۰۰ شینه یا "
                            "۱۰۰۰ شاخه پذیرفته نیست")
        types = bus[:, 0]
        if not np.all(np.isin(types, [1, 2, 3])):
            raise EvalError("powerflow: نوع شینه ۱ (PQ) یا ۲ "
                            "(PV) یا ۳ (اسلک) است")
        slack = np.where(types == 3)[0]
        if len(slack) != 1:
            raise EvalError("powerflow: دقیقاً یک شینهٔ اسلک "
                            "(نوع ۳) لازم است")
        slack = int(slack[0])
        if np.any(bus[:, 3] <= 0):
            raise EvalError("powerflow: اندازهٔ ولتاژ همهٔ شینه‌ها "
                            "باید مثبت باشد")
        ends = branch[:, :2]
        if not np.all(ends == np.round(ends)) \
                or ends.min() < 1 or ends.max() > n:
            raise EvalError("powerflow: شمارهٔ شینه‌های شاخه عدد "
                            "صحیح میان ۱ و شمار شینه‌هاست")
        if np.any(ends[:, 0] == ends[:, 1]):
            raise EvalError("powerflow: شاخه به خود شینه وصل "
                            "نمی‌شود")
        if np.any(branch[:, 2] < 0) \
                or np.any((branch[:, 2] == 0)
                          & (branch[:, 3] == 0)):
            raise EvalError("powerflow: مقاومت شاخه نامنفی است و "
                            "r و x هر دو صفر نمی‌شوند")
        # Connectivity: every bus must reach the slack.
        adj = [[] for _ in range(n)]
        for f, t in ends.astype(int):
            adj[f - 1].append(t - 1)
            adj[t - 1].append(f - 1)
        seen = {slack}
        stack = [slack]
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        if len(seen) != n:
            raise EvalError("powerflow: شبکه گسسته است؛ همهٔ "
                            "شینه‌ها باید به اسلک وصل باشند")
        ybus = np.zeros((n, n), dtype=complex)
        for f, t, r, x, b in branch:
            f, t = int(f) - 1, int(t) - 1
            y = 1.0 / complex(r, x)
            ybus[f, f] += y + 0.5j * b
            ybus[t, t] += y + 0.5j * b
            ybus[f, t] -= y
            ybus[t, f] -= y
        g, bb = ybus.real, ybus.imag
        p_spec, q_spec = bus[:, 1].copy(), bus[:, 2].copy()
        v = bus[:, 3].copy()
        theta = np.deg2rad(bus[:, 4].copy())
        pq = np.where(types == 1)[0]
        non_slack = np.where(types != 3)[0]

        def injections(v, theta):
            vc = v * np.exp(1j * theta)
            s = vc * np.conj(ybus @ vc)
            return s.real, s.imag

        mismatch = np.inf
        iterations = 0
        for iterations in range(1, 51):
            p, q = injections(v, theta)
            dp = p_spec[non_slack] - p[non_slack]
            dq = q_spec[pq] - q[pq]
            mismatch = max(np.max(np.abs(dp)) if len(dp) else 0.0,
                           np.max(np.abs(dq)) if len(dq) else 0.0)
            if mismatch < tol:
                break
            # Analytic Jacobian blocks.
            dth = theta[:, None] - theta[None, :]
            vv = v[:, None] * v[None, :]
            gs = g * np.sin(dth) - bb * np.cos(dth)
            gc = g * np.cos(dth) + bb * np.sin(dth)
            h = vv * gs                       # dP/dtheta off-diag
            nn = v[:, None] * gc              # dP/dV off-diag
            mm = -vv * gc                     # dQ/dtheta off-diag
            ll = v[:, None] * gs              # dQ/dV off-diag
            np.fill_diagonal(h, -q - np.diag(bb) * v ** 2)
            np.fill_diagonal(nn, p / v + np.diag(g) * v)
            np.fill_diagonal(mm, p - np.diag(g) * v ** 2)
            np.fill_diagonal(ll, q / v - np.diag(bb) * v)
            jac = np.block([[h[np.ix_(non_slack, non_slack)],
                             nn[np.ix_(non_slack, pq)]],
                            [mm[np.ix_(pq, non_slack)],
                             ll[np.ix_(pq, pq)]]])
            rhs = np.concatenate([dp, dq])
            try:
                step = np.linalg.solve(jac, rhs)
            except np.linalg.LinAlgError:
                raise EvalError("powerflow: ژاکوبین تکین است؛ "
                                "شبکه حل‌پذیر نیست") from None
            theta[non_slack] += step[:len(non_slack)]
            v[pq] += step[len(non_slack):]
            if not np.all(np.isfinite(v)) or np.any(v <= 0.05) \
                    or np.any(v > 3.0):
                raise EvalError(
                    "powerflow: نیوتن–رافسون واگرا شد؛ بار از "
                    "توان شبکه بیشتر است یا حدس آغازین بد است")
        else:
            raise EvalError(
                f"powerflow: در ۵۰ تکرار همگرا نشد "
                f"(ناهمخوانی {mismatch:.3g} پریونیت)")
        p, q = injections(v, theta)
        bus_out = np.column_stack([v, np.rad2deg(theta), p, q])
        flows = []
        for f, t, r, x, b in branch:
            fi, ti = int(f) - 1, int(t) - 1
            y = 1.0 / complex(r, x)
            vf = v[fi] * np.exp(1j * theta[fi])
            vt = v[ti] * np.exp(1j * theta[ti])
            sf = vf * np.conj((vf - vt) * y + vf * 0.5j * b)
            st = vt * np.conj((vt - vf) * y + vt * 0.5j * b)
            flows.append([f, t, sf.real, sf.imag, st.real,
                          st.imag, sf.real + st.real,
                          sf.imag + st.imag])
        flows = np.array(flows)
        row = {
            "iterations": num(iterations),
            "maxMismatch": num(mismatch),
            "converged": num(1),
            "slackBus": num(slack + 1),
            "slackP": num(p[slack]),
            "slackQ": num(q[slack]),
            "totalLossP": num(flows[:, 6].sum()),
            "totalLossQ": num(flows[:, 7].sum()),
            "branchFlows": flows,
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [bus_out, info])

    return {
        "powerflow": (
            powerflow,
            "[busOut, info] = powerflow(bus, branch, tol)\n"
            "پخش بار AC با نیوتن–رافسون و ژاکوبین تحلیلی، همه‌چیز "
            "پریونیت. سطر bus یعنی [نوع P Q V زاویه‌درجه] با نوع "
            "۱=PQ و ۲=PV و ۳=اسلک (دقیقاً یکی)؛ P و Q تزریق "
            "مقررند (تولید مثبت، بار منفی) و در شینهٔ PV توان P و "
            "اندازهٔ V و در اسلک V و زاویه مقرر است. سطر branch "
            "یعنی [از به r x b] و b سوسپتانس شارژ کل خط است. "
            "busOut ستون‌های [V زاویه‌درجه P Q] تزریق‌های حل‌شده "
            "است و info شمار تکرار، ناهمخوانی بیشینه، توان اسلک، "
            "تلفات کل و شارش هر شاخه "
            "[از به Pf Qf Pt Qt Ploss Qloss] را می‌دهد. tol "
            "پیش‌فرض 1e-10 و سقف ۵۰ تکرار است؛ واگرایی خطاست، نه "
            "پاسخ تقریبی خاموش.\n"
            "مثال: [busOut, info] = powerflow([3 0 0 1 0; "
            "1 -0.5 0 1 0], [1 2 0 0.1 0])",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
