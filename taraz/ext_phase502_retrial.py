"""Phase 502: M/M/c retrial queue (retrial).

Customers who find all c servers busy join an orbit and retry after
exponential times with per-customer rate theta.  The two-dimensional
CTMC (busy servers, orbit size) is truncated adaptively: the orbit
cap doubles until the boundary mass is below 1e-12, so the reported
stationary quantities are exact to well beyond print precision.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _scalar(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"retrial: {what} باید عددی باشد")
        a = np.asarray(a)
        if a.size != 1 or np.iscomplexobj(a):
            raise EvalError(f"retrial: {what} باید اسکالر حقیقی باشد")
        return float(a.ravel()[0])

    def _stationary(lam, mu, theta, c, n_max):
        from scipy import sparse
        from scipy.sparse.linalg import spsolve
        width = n_max + 1
        states = (c + 1) * width
        rows, cols, vals = [], [], []

        def add(i, j, r):
            rows.extend((i, i))
            cols.extend((j, i))
            vals.extend((r, -r))

        for busy in range(c + 1):
            for orbit in range(width):
                s = busy * width + orbit
                if busy < c:
                    add(s, (busy + 1) * width + orbit, lam)
                elif orbit < n_max:
                    add(s, busy * width + orbit + 1, lam)
                if busy > 0:
                    add(s, (busy - 1) * width + orbit, busy * mu)
                if busy < c and orbit > 0:
                    add(s, (busy + 1) * width + orbit - 1, orbit * theta)
        q = sparse.coo_matrix((vals, (rows, cols)),
                              shape=(states, states)).tocsc()
        a_mat = q.T.tolil()
        a_mat[-1, :] = np.ones(states)
        rhs = np.zeros(states)
        rhs[-1] = 1.0
        pi = spsolve(a_mat.tocsc(), rhs)
        if not np.all(np.isfinite(pi)):
            raise EvalError("retrial: حل توزیع پایا ناموفق بود")
        pi = np.maximum(np.asarray(pi, dtype=float), 0.0)
        return (pi / pi.sum()).reshape(c + 1, width)

    def retrial(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "retrial سه یا چهار ورودی می‌خواهد: "
                "[pOrbit, summary] = retrial(lambda, mu, theta, c)")
        lam = _scalar(a[0], "lambda (نرخ ورود)")
        mu = _scalar(a[1], "mu (نرخ خدمت هر خدمت‌دهنده)")
        theta = _scalar(a[2], "theta (نرخ تلاش مجدد هر مشتری مدار)")
        c_real = _scalar(a[3], "c (شمار خدمت‌دهنده)") if len(a) == 4 else 1.0
        for name, v in (("lambda", lam), ("mu", mu), ("theta", theta)):
            if not (math.isfinite(v) and v > 0):
                raise EvalError(f"retrial: {name} باید مثبت و متناهی باشد")
        if c_real != round(c_real) or not 1 <= c_real <= 20:
            raise EvalError("retrial: c عدد صحیح میان 1 و 20 است")
        c = int(c_real)
        if lam >= c * mu:
            raise EvalError(
                "retrial: صف ناپایدار است؛ lambda باید از c*mu کمتر باشد")
        rho = lam / (c * mu)
        # Start near a generous multiple of the M/M/c mean, then double
        # until the orbit boundary carries negligible mass.
        n_max = max(40, int(math.ceil(20.0 / (1.0 - rho))))
        while True:
            if (c + 1) * (n_max + 1) > 60000:
                raise EvalError(
                    "retrial: مدار آن‌قدر بزرگ است که برش عددی در "
                    "60000 حالت جا نمی‌شود")
            pi = _stationary(lam, mu, theta, c, n_max)
            boundary = float(pi[:, -3:].sum())
            if boundary < 1e-12:
                break
            n_max *= 2
        orbit = np.arange(n_max + 1, dtype=float)
        p_orbit = pi.sum(axis=0)
        mean_orbit = float(np.sum(orbit * p_orbit))
        busy_mean = float(np.sum(np.arange(c + 1) * pi.sum(axis=1)))
        mean_n = mean_orbit + busy_mean
        prob_immediate = float(pi[:c, :].sum())
        fields = ["L", "orbitMean", "W", "Wq", "busyServers",
                  "utilization", "probImmediate", "probOrbitNonempty",
                  "attemptsPerCustomer", "rho", "orbitCap"]
        vals = [mean_n, mean_orbit, mean_n / lam, mean_n / lam - 1.0 / mu,
                busy_mean, busy_mean / c, prob_immediate,
                float(1.0 - p_orbit[0]), theta * mean_orbit / lam, rho,
                float(n_max)]
        summary = H["StructArray"](
            fields, [[{f: np.array([[v]]) for f, v in zip(fields, vals)}]])
        return H["multi_out"](it, [p_orbit.reshape(1, -1), summary])

    help_text = (
        "[pOrbit, summary] = retrial(lambda, mu, theta, c)\n"
        "صف تلاش مجدد M/M/c: مشتری‌ای که همهٔ c خدمت‌دهنده را مشغول "
        "بیابد به مدار می‌رود و هر مشتری مدار با نرخ theta دوباره "
        "تلاش می‌کند (c پیش‌فرض یک). توزیع پایای زنجیرهٔ دوبعدی "
        "(خدمت‌دهندهٔ مشغول، اندازهٔ مدار) با برش تطبیقی مدار حل "
        "می‌شود تا جرم مرزی زیر 1e-12 بیاید. pOrbit توزیع اندازهٔ "
        "مدار و summary میانگین شمار در سامانه و مدار، زمان ماندن و "
        "انتظار، احتمال خدمت بی‌درنگ هنگام ورود و میانگین شمار "
        "تلاش‌ها به ازای هر مشتری را دارد. شرط پایداری lambda<c*mu.\n"
        "مثال: [p, s] = retrial(2, 3, 0.5)")
    return {"retrial": (retrial, help_text, (-1, 2),
                        "جعبه‌ابزار مهندسی صنایع")}
