"""Phase 439: neural NARMA identification and control (neuralcontrol).

neuralcontrol(u, y, na, nb, hidden, epochs, ref) trains a one-
hidden-layer tanh network (full-batch Adam, deterministic seed) as
a NARMA model

    y(k+1) = f(y(k), ..., y(k-na+1), u(k), ..., u(k-nb+1))

on the measured input/output record, then runs one-step-ahead
feedback-linearizing control against the trained model as plant
surrogate: at each step u(k) is solved by safeguarded Newton
iteration so the model output hits ref(k+1).  Returns the one-step
predictions yhat on the record, the control sequence uSim, and
info with rmse and the simulated tracking output ySim.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def vec(name, v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"{name}: {what} باید بردار عددی باشد") \
                from None
        if a.size == 0 or min(a.shape) != 1 or \
                not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: {what} بردار ناتهی و متناهی است")
        return a.ravel()

    def neuralcontrol(it, a):
        if len(a) != 7:
            raise EvalError("neuralcontrol هفت ورودی می‌خواهد: "
                            "[yhat, uSim, info] = neuralcontrol(u, y, "
                            "na, nb, hidden, epochs, ref)")
        u = vec("neuralcontrol", a[0], "u")
        y = vec("neuralcontrol", a[1], "y")
        ref = vec("neuralcontrol", a[6], "ref")
        if len(u) != len(y):
            raise EvalError("neuralcontrol: u و y هم‌طول‌اند")
        try:
            na = int(H["scalar"](a[2]))
            nb = int(H["scalar"](a[3]))
            hidden = int(H["scalar"](a[4]))
            epochs = int(H["scalar"](a[5]))
        except EvalError:
            raise EvalError("neuralcontrol: na و nb و hidden و epochs "
                            "عدد صحیح‌اند") from None
        if na < 1 or nb < 1 or hidden < 1 or epochs < 1:
            raise EvalError("neuralcontrol: na و nb و hidden و epochs "
                            "مثبت‌اند")
        if hidden > 64 or epochs > 20000 or na + nb > 20:
            raise EvalError("neuralcontrol: اندازهٔ شبکه یا آموزش "
                            "بیش از حد است")
        lag = max(na, nb)
        N = len(y)
        if N < lag + 20:
            raise EvalError("neuralcontrol: داده برای آموزش کوتاه است")

        def regressor(k, yy, uu):
            # predict yy[k+1] from yy[k..], uu[k..]
            return np.array([yy[k - i] for i in range(na)] +
                            [uu[k - i] for i in range(nb)])

        ks = list(range(lag - 1, N - 1))
        X = np.array([regressor(k, y, u) for k in ks])
        target = np.array([y[k + 1] for k in ks])
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd[sd == 0] = 1.0
        ym, ys = target.mean(), target.std() or 1.0
        Xn = (X - mu) / sd
        tn = (target - ym) / ys
        d = na + nb
        rng = np.random.default_rng(439)
        W1 = rng.normal(0, 1 / np.sqrt(d), (d, hidden))
        b1 = np.zeros(hidden)
        W2 = rng.normal(0, 1 / np.sqrt(hidden), (hidden, 1))
        b2 = np.zeros(1)
        params = [W1, b1, W2, b2]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        M = len(ks)
        for epoch in range(1, epochs + 1):
            W1, b1, W2, b2 = params
            h = np.tanh(Xn @ W1 + b1)
            out = (h @ W2 + b2).ravel()
            err = out - tn
            gout = (2 * err / M).reshape(-1, 1)
            gW2 = h.T @ gout
            gb2 = gout.sum(axis=0)
            gh = (gout @ W2.T) * (1 - h ** 2)
            gW1 = Xn.T @ gh
            gb1 = gh.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
            lr = 0.02 / (1 + epoch / (epochs / 2))
            for i in range(4):
                m_adam[i] = 0.9 * m_adam[i] + 0.1 * grads[i]
                v_adam[i] = 0.999 * v_adam[i] + 0.001 * grads[i] ** 2
                mh = m_adam[i] / (1 - 0.9 ** epoch)
                vh = v_adam[i] / (1 - 0.999 ** epoch)
                params[i] = params[i] - lr * mh / (np.sqrt(vh) + 1e-8)
        W1, b1, W2, b2 = params

        def model(xvec):
            xn = (xvec - mu) / sd
            return float((np.tanh(xn @ W1 + b1) @ W2 + b2)[0] * ys + ym)

        yhat = np.array([model(X[i]) for i in range(M)])
        rmse = float(np.sqrt(np.mean((yhat - target) ** 2)))

        # One-step-ahead control on the model surrogate.
        umax = 1.1 * np.max(np.abs(u)) + 1e-9
        yhist = list(y[-na:][::-1])          # y(k), y(k-1), ...
        uhist = list(u[-nb:][::-1])          # placeholder, u(k) solved
        ysim = []
        usim = []
        u_prev = float(u[-1])
        for r in ref:
            def g(uu):
                xvec = np.array(yhist + [uu] + uhist[1:])
                return model(xvec) - r
            # Global scan first: the network need not be monotone
            # in u outside the training range, so pure Newton can
            # jump to a spurious branch.  Pick the scan point with
            # smallest |g| (tie-broken toward u_prev), then refine
            # by safeguarded Newton inside its scan cell.
            grid = np.linspace(-umax, umax, 401)
            vals = np.array([abs(g(v)) + 1e-6 * abs(v - u_prev)
                             for v in grid])
            uu = float(grid[np.argmin(vals)])
            cell = grid[1] - grid[0]
            lo_b, hi_b = uu - cell, uu + cell
            for _ in range(60):
                gv = g(uu)
                if abs(gv) < 1e-12:
                    break
                hstep = 1e-6 * (1 + abs(uu))
                deriv = (g(uu + hstep) - gv) / hstep
                if abs(deriv) < 1e-9:
                    break
                step = gv / deriv
                uu_new = uu - step
                if not lo_b <= uu_new <= hi_b:
                    uu_new = uu - np.sign(step) * cell / 2
                    lo_b, hi_b = min(lo_b, uu_new), max(hi_b, uu_new)
                uu = max(-umax, min(umax, uu_new))
            xvec = np.array(yhist + [uu] + uhist[1:])
            ynext = model(xvec)
            usim.append(uu)
            ysim.append(ynext)
            yhist = [ynext] + yhist[:-1]
            uhist = [uu] + uhist[:-1]
            u_prev = uu
        fields = ["rmse", "ySim", "nTrain", "finalError"]
        row = {"rmse": np.array([[rmse]]),
               "ySim": np.array(ysim).reshape(-1, 1),
               "nTrain": np.array([[float(M)]]),
               "finalError": np.array([[abs(ysim[-1] - ref[-1])]])}
        info = StructArray(fields, [[row]])
        return multi_out(it, [yhat.reshape(-1, 1),
                              np.array(usim).reshape(-1, 1), info])

    return {"neuralcontrol": (
        neuralcontrol,
        "[yhat, uSim, info] = neuralcontrol(u, y, na, nb, hidden, "
        "epochs, ref)\n"
        "شناسایی عصبی NARMA: شبکهٔ tanh یک‌لایهٔ پنهان با Adam روی "
        "رکورد ورودی/خروجی آموزش می‌بیند تا y(k+1) را از گذشتهٔ y و u "
        "پیش‌بینی کند، سپس کنترل یک‌گام‌جلو با حل نیوتنی u(k) برای "
        "نشاندن خروجی مدل روی ref اجرا می‌شود؛ info.rmse خطای پیش‌بینی "
        "و info.ySim ردیابی شبیه‌سازی‌شده است.\n"
        "مثال: u = sin(0.3*(1:200))'; y = filter(0.5, [1 -0.5], u); "
        "[yhat, uSim, info] = neuralcontrol(u, y, 1, 1, 8, 500, "
        "0.5*ones(20, 1))",
        (7, 3), "کنترل و سیستم")}
