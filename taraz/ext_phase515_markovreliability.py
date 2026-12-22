"""Phase 515: repairable k-out-of-n Markov reliability.

n identical components fail at rate lambda each and are repaired by
`crews` parallel crews at rate mu each; the system is up while at
least k components work.  Steady and transient availability,
reliability (never dropping below k), MTTF and mean downtime all
come from the birth-death generator and its absorbing restriction.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"markovreliability: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a) or a.ndim != 2 or min(a.shape) != 1 \
                or a.size == 0:
            raise EvalError(
                f"markovreliability: {what} باید بردار ناتهی حقیقی باشد")
        a = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"markovreliability: {what} نباید NaN یا Inf داشته باشد")
        return a

    def markovreliability(it, a):
        if not 5 <= len(a) <= 6:
            raise EvalError(
                "markovreliability پنج یا شش ورودی می‌خواهد: "
                "[Ainf, summary, table] = markovreliability(n, k, "
                "lambda, mu, t, crews)")
        n_v = _vec(a[0], "n (شمار جزءها)")
        k_v = _vec(a[1], "k (کمینهٔ جزء سالم)")
        lam_v = _vec(a[2], "lambda (نرخ خرابی هر جزء)")
        mu_v = _vec(a[3], "mu (نرخ تعمیر هر گروه)")
        t = _vec(a[4], "t (زمان‌های ارزیابی)")
        crews = 1
        if len(a) == 6:
            c_v = _vec(a[5], "crews (شمار گروه تعمیر)")
            if c_v.size != 1 or c_v[0] != round(c_v[0]) or c_v[0] < 1:
                raise EvalError(
                    "markovreliability: crews عدد صحیح مثبت است")
            crews = int(c_v[0])
        if n_v.size != 1 or n_v[0] != round(n_v[0]) \
                or not 1 <= n_v[0] <= 50:
            raise EvalError(
                "markovreliability: n عدد صحیح میان 1 و 50 است")
        n = int(n_v[0])
        if k_v.size != 1 or k_v[0] != round(k_v[0]) \
                or not 1 <= k_v[0] <= n:
            raise EvalError(
                "markovreliability: k عدد صحیح میان 1 و n است")
        k = int(k_v[0])
        if lam_v.size != 1 or lam_v[0] <= 0:
            raise EvalError("markovreliability: lambda مثبت است")
        if mu_v.size != 1 or mu_v[0] < 0:
            raise EvalError(
                "markovreliability: mu نامنفی است (صفر یعنی بی‌تعمیر)")
        lam, mu = float(lam_v[0]), float(mu_v[0])
        if t.size > 200 or np.any(t < 0):
            raise EvalError(
                "markovreliability: t حداکثر 200 زمان نامنفی است")
        # Generator over i = number working, 0..n.
        q = np.zeros((n + 1, n + 1))
        for i in range(n + 1):
            if i > 0:
                q[i, i - 1] = i * lam
            if i < n:
                q[i, i + 1] = min(n - i, crews) * mu
            q[i, i] = -q[i].sum()
        if mu == 0:
            pi = np.zeros(n + 1)
            pi[0] = 1.0
        else:
            a_stat = q.T.copy()
            a_stat[-1, :] = 1.0
            rhs = np.zeros(n + 1)
            rhs[-1] = 1.0
            try:
                pi = np.linalg.solve(a_stat, rhs)
            except np.linalg.LinAlgError:
                raise EvalError(
                    "markovreliability: توزیع پایا یکتا نیست") from None
            pi = np.maximum(pi, 0.0)
            pi /= pi.sum()
        availability_inf = float(pi[k:].sum())
        # Absorbing restriction on states k..n for reliability/MTTF.
        q_sub = q[k:, k:].copy()
        # Row k loses k*lambda to the absorbing down state; q already
        # carries it on the diagonal, which is exactly the restriction.
        try:
            tau = np.linalg.solve(-q_sub, np.ones(n - k + 1))
        except np.linalg.LinAlgError:
            raise EvalError(
                "markovreliability: MTTF حل نشد") from None
        mttf = float(tau[-1])
        if mu == 0:
            mean_down = math.inf
        else:
            # Hitting time back to k from states 0..k-1, start k-1.
            q_down = q[:k, :k].copy()
            try:
                tau_down = np.linalg.solve(-q_down, np.ones(k))
                mean_down = float(tau_down[-1])
            except np.linalg.LinAlgError:
                mean_down = math.inf
        from scipy.linalg import expm
        table = np.zeros((t.size, 3))
        for idx, tv in enumerate(t):
            if tv == 0:
                table[idx] = [0.0, 1.0, 1.0]
                continue
            p_t = expm(q * tv)[n]
            r_t = float(expm(q_sub * tv)[-1].sum())
            table[idx] = [tv, float(p_t[k:].sum()), r_t]
        down_rate = float(pi[k] * k * lam) if mu > 0 else 0.0
        fields = ["availability", "unavailability", "MTTF",
                  "meanDowntime", "downEventRate", "downtimePer1000",
                  "n", "k", "crews"]
        vals = [availability_inf, 1.0 - availability_inf, mttf,
                mean_down, down_rate, (1.0 - availability_inf) * 1000.0,
                float(n), float(k), float(crews)]
        summary = H["StructArray"](
            fields, [[{f: np.array([[v]]) for f, v in zip(fields, vals)}]])
        return H["multi_out"](it, [np.array([[availability_inf]]),
                                   summary, table])

    help_text = (
        "[Ainf, summary, table] = markovreliability(n, k, lambda, "
        "mu, t, crews)\n"
        "قابلیت اطمینان مارکوفی تعمیرپذیر k از n: هر جزء با نرخ "
        "lambda خراب می‌شود و crews گروه تعمیر (پیش‌فرض یک) هر یک با "
        "نرخ mu تعمیر می‌کنند؛ سامانه تا وقتی دست‌کم k جزء سالم است "
        "بالاست و آغاز از همه سالم است. Ainf دسترس‌پذیری پایا و "
        "summary زمان میانگین تا نخستین خرابی سامانه MTTF، میانگین "
        "مدت خواب پس از ورود به حالت خراب، نرخ رویداد خواب و خواب به "
        "ازای هر 1000 واحد زمان را دارد؛ table ستون‌های [t، "
        "دسترس‌پذیری گذرا A(t)، قابلیت اطمینان R(t) یعنی هرگز زیر k "
        "نیفتادن تا t] است. mu صفر یعنی بی‌تعمیر.\n"
        "مثال: [A, s, t] = markovreliability(3, 2, 0.01, 0.1, [0 100 1000])")
    return {"markovreliability": (markovreliability, help_text, (-1, 3),
                                  "جعبه‌ابزار مهندسی صنایع")}
