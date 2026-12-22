"""Phase 503: M/M/1 server-vacation queue, exact distribution.

Stronger than the mean-only vacqueue: both multiple- and
single-vacation policies, exponential vacations with rate gamma, and
the full stationary distribution of the number in system from the
truncated CTMC (cap doubled until boundary mass < 1e-12).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _scalar(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"vacationqueue: {what} باید عددی باشد")
        a = np.asarray(a)
        if a.size != 1 or np.iscomplexobj(a):
            raise EvalError(f"vacationqueue: {what} باید اسکالر حقیقی باشد")
        return float(a.ravel()[0])

    def _stationary(lam, mu, gamma, policy, n_max):
        from scipy import sparse
        from scipy.sparse.linalg import spsolve
        # States: vacation with n=0..N, busy with n=1..N, and for the
        # single-vacation policy one idle-available state.
        vac = lambda n: n
        busy = lambda n: n_max + n
        idle = 2 * n_max + 1
        states = idle + 1 if policy == "single" else 2 * n_max + 1
        rows, cols, vals = [], [], []

        def add(i, j, r):
            rows.extend((i, i))
            cols.extend((j, i))
            vals.extend((r, -r))

        for n in range(n_max + 1):
            if n < n_max:
                add(vac(n), vac(n + 1), lam)
            if n == 0:
                if policy == "single":
                    add(vac(0), idle, gamma)
                # multiple: vacation restarts, a self-loop (no-op)
            else:
                add(vac(n), busy(n), gamma)
            if n >= 1:
                if n < n_max:
                    add(busy(n), busy(n + 1), lam)
                add(busy(n), vac(0) if n == 1 else busy(n - 1), mu)
        if policy == "single":
            add(idle, busy(1), lam)
        q = sparse.coo_matrix((vals, (rows, cols)),
                              shape=(states, states)).tocsc()
        a_mat = q.T.tolil()
        a_mat[-1, :] = np.ones(states)
        rhs = np.zeros(states)
        rhs[-1] = 1.0
        pi = spsolve(a_mat.tocsc(), rhs)
        if not np.all(np.isfinite(pi)):
            raise EvalError("vacationqueue: حل توزیع پایا ناموفق بود")
        pi = np.maximum(np.asarray(pi, dtype=float), 0.0)
        return pi / pi.sum()

    def vacationqueue(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "vacationqueue سه یا چهار ورودی می‌خواهد: "
                "[p, summary] = vacationqueue(lambda, mu, gamma, policy)")
        lam = _scalar(a[0], "lambda (نرخ ورود)")
        mu = _scalar(a[1], "mu (نرخ خدمت)")
        gamma = _scalar(a[2], "gamma (نرخ پایان تعطیلات)")
        policy = "multiple"
        if len(a) == 4:
            policy = H["text_of"](a[3])
            if policy is None or policy.strip().lower() not in (
                    "multiple", "single"):
                raise EvalError(
                    "vacationqueue: policy باید 'multiple' (تعطیلات "
                    "چندباره) یا 'single' (تک‌تعطیلات) باشد")
            policy = policy.strip().lower()
        for name, v in (("lambda", lam), ("mu", mu), ("gamma", gamma)):
            if not (math.isfinite(v) and v > 0):
                raise EvalError(
                    f"vacationqueue: {name} باید مثبت و متناهی باشد")
        if lam >= mu:
            raise EvalError(
                "vacationqueue: صف ناپایدار است؛ lambda باید از mu "
                "کمتر باشد")
        rho = lam / mu
        n_max = max(40, int(math.ceil(20.0 / (1.0 - rho)
                                     + 20.0 * lam / gamma)))
        while True:
            if n_max > 30000:
                raise EvalError(
                    "vacationqueue: صف آن‌قدر بزرگ است که برش عددی در "
                    "30000 حالت جا نمی‌شود")
            pi = _stationary(lam, mu, gamma, policy, n_max)
            boundary = float(pi[n_max - 2:n_max + 1].sum()
                             + pi[2 * n_max - 2:2 * n_max + 1].sum())
            if boundary < 1e-12:
                break
            n_max *= 2
        p_vac = pi[:n_max + 1]
        p_busy = np.concatenate(([0.0], pi[n_max + 1:2 * n_max + 1]))
        p_idle = float(pi[-1]) if policy == "single" else 0.0
        p = p_vac + p_busy
        p[0] += p_idle
        n = np.arange(n_max + 1, dtype=float)
        mean_n = float(np.sum(n * p))
        prob_busy = float(p_busy.sum())
        fields = ["L", "Lq", "W", "Wq", "probBusy", "probVacation",
                  "probIdle", "rho", "meanVacation", "cap"]
        vals = [mean_n, mean_n - prob_busy, mean_n / lam,
                mean_n / lam - 1.0 / mu, prob_busy, float(p_vac.sum()),
                p_idle, rho, 1.0 / gamma, float(n_max)]
        summary = H["StructArray"](
            fields, [[{f: np.array([[v]]) for f, v in zip(fields, vals)}]])
        return H["multi_out"](it, [p.reshape(1, -1), summary])

    help_text = (
        "[p, summary] = vacationqueue(lambda, mu, gamma, policy)\n"
        "صف M/M/1 با تعطیلات نمایی خدمت‌دهنده با نرخ پایان gamma و "
        "توزیع پایای دقیق شمار مشتری p، نه فقط میانگین. policy برابر "
        "'multiple' یعنی تا خالی‌ماندن سامانه تعطیلات تکرار می‌شود و "
        "'single' یعنی پس از یک تعطیلات خدمت‌دهنده منتظر ورود "
        "می‌ماند (پیش‌فرض multiple). summary میانگین شمار و زمان در "
        "سامانه و صف و احتمال‌های مشغول، در تعطیلات و بیکارِ منتظر "
        "را دارد؛ برش زنجیره تطبیقی است تا جرم مرزی زیر 1e-12 بیاید. "
        "شرط پایداری lambda<mu.\n"
        "مثال: [p, s] = vacationqueue(1, 2, 1, 'single')")
    return {"vacationqueue": (vacationqueue, help_text, (-1, 2),
                              "جعبه‌ابزار مهندسی صنایع")}
