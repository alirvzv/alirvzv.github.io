"""Phase 312: pidtune by IMC/SIMC on an FOPDT fit.

The plant (tf struct) is reduced to first-order-plus-dead-time
K e^{-theta s}/(tau s + 1) by the two-point step-response
method (28.3% and 63.2% crossings), then Skogestad's SIMC
rules give Kp, Ti, Td from the desired closed-loop time
constant lambda (lambda = 1/wc when a crossover frequency is
given). The fit parameters are returned in the struct so the
approximation is auditable, never hidden.
"""
from scipy.linalg import expm


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def err(msg):
        raise EvalError(msg)

    def poly(v):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size == 0:
            err("pidtune: بردار ضرایب چندجمله‌ای است")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            err("pidtune: ضرایب حقیقی و متناهی‌اند")
        p = arr.ravel().astype(float)
        nz = np.nonzero(p)[0]
        return p[nz[0]:] if len(nz) else np.array([0.0])

    def step_response(num, den, t):
        n = len(den) - 1
        if n == 0:
            return np.full(len(t), num[0] / den[0])
        a = den / den[0]
        b = np.zeros(n + 1)
        b[n + 1 - len(num):] = num / den[0]
        D = b[0]
        A = np.zeros((n, n))
        A[0, :] = -a[1:]
        if n > 1:
            A[1:, :-1] = np.eye(n - 1)
        B = np.zeros(n)
        B[0] = 1.0
        C = b[1:] - D * a[1:]
        dt = t[1] - t[0]
        aug = np.zeros((n + 1, n + 1))
        aug[:n, :n] = A * dt
        aug[:n, n] = B * dt
        disc = expm(aug)
        x = np.zeros(n)
        y = np.empty(len(t))
        for k in range(len(t)):
            y[k] = C @ x + D
            x = disc[:n, :n] @ x + disc[:n, n]
        return y

    def pidtune(it, a):
        if not a:
            err("pidtune سامانه می‌خواهد: "
                "c = pidtune(sys, 'pid', wc)")
        if isinstance(a[0], StructArray):
            s = a[0]
            if s.size != 1 or "Numerator" not in s.fields \
                    or "Denominator" not in s.fields:
                err("pidtune: سامانه ساختار tf است: "
                    "sys = tf(num, den)")
            d = s.data[0][0]
            num = poly(d["Numerator"])
            den = poly(d["Denominator"])
            rest = list(a[1:])
        elif len(a) >= 2 and text_of(a[1]) is None \
                and not isinstance(a[1], StructArray):
            # pidtune(num, den, ...) -- only when second arg is
            # a coefficient vector, not a type string.
            arr = H["as_array"](a[1])
            if isinstance(arr, np.ndarray) and arr.size > 1:
                num, den, rest = poly(a[0]), poly(a[1]), list(a[2:])
            else:
                err("pidtune: سامانه ساختار tf است: "
                    "sys = tf(num, den)")
        else:
            err("pidtune: سامانه ساختار tf است: "
                "sys = tf(num, den)")
        if np.all(den == 0):
            err("pidtune: مخرج صفر است")
        if len(num) > len(den):
            err("pidtune: سامانه ناسره است")
        ctype, wc = "pid", None
        for opt in rest:
            t = text_of(opt)
            if t is not None:
                t = t.strip().lower()
                if t not in ("p", "pi", "pd", "pid"):
                    err("pidtune: نوع کنترل یکی از 'p' و 'pi' "
                        "و 'pd' و 'pid' است")
                ctype = t
            else:
                if wc is not None:
                    err("pidtune: wc یک بار داده می‌شود")
                wc = float(H["scalar"](opt))
                if not wc > 0:
                    err("pidtune: wc فرکانس گذر مثبت است "
                        "(rad/s)")
        poles = np.roots(den) if len(den) > 1 else np.array([])
        if len(poles) and np.any(poles.real >= 0):
            err("pidtune: سامانه باید پایدار باشد (قطب‌ها در "
                "نیم‌صفحهٔ چپ)؛ برای انتگرال‌گیر/ناپایدار "
                "روش IMC این فاز نیست")
        if den[-1] == 0:
            err("pidtune: بهرهٔ DC بی‌نهایت است")
        K = float(num[-1] / den[-1]) if num[-1] != 0 else 0.0
        if K == 0:
            err("pidtune: بهرهٔ DC صفر است و تنظیم معنا ندارد")
        # FOPDT fit from the step response.
        decay = [abs(p.real) for p in poles if p.real < 0]
        t_end = 15.0 / min(decay) if decay else 15.0
        t = np.linspace(0, t_end, 8001)
        y = step_response(num, den, t) / K
        y0 = y[0]

        def crossing(level):
            target = y0 + level * (1.0 - y0)
            idx = np.nonzero(y >= target)[0] if 1.0 > y0 \
                else np.nonzero(y <= target)[0]
            if not len(idx):
                err("pidtune: پاسخ پله به سطح لازم نمی‌رسد؛ "
                    "برازش FOPDT شدنی نیست")
            i = idx[0]
            if i == 0:
                return float(t[0])
            frac = (target - y[i - 1]) / (y[i] - y[i - 1]) \
                if y[i] != y[i - 1] else 0.0
            return float(t[i - 1] + frac * (t[i] - t[i - 1]))

        t28 = crossing(0.283)
        t63 = crossing(0.632)
        tau = 1.5 * (t63 - t28)
        theta = t63 - tau
        if tau <= 0:
            err("pidtune: برازش FOPDT ثابت زمانی مثبت نداد")
        if theta < 0:
            theta = 0.0
            tau = t63
        lam = 1.0 / wc if wc is not None \
            else max(theta, 0.1 * tau)
        kp = (1.0 / K) * tau / (lam + theta)
        ti = min(tau, 4.0 * (lam + theta))
        td = theta / 2.0
        if ctype == "p":
            ti, td = np.inf, 0.0
        elif ctype == "pi":
            td = 0.0
        elif ctype == "pd":
            ti = np.inf
        ki = kp / ti if np.isfinite(ti) else 0.0
        kd = kp * td
        tf_ = td / 10.0 if td > 0 else 0.0

        def num1(v):
            return np.array([[float(v)]])

        fields = ["Kp", "Ki", "Kd", "Ti", "Td", "Tf",
                  "Lambda", "K", "Tau", "Theta", "Type"]
        row = {"Kp": num1(kp), "Ki": num1(ki), "Kd": num1(kd),
               "Ti": num1(ti), "Td": num1(td), "Tf": num1(tf_),
               "Lambda": num1(lam), "K": num1(K),
               "Tau": num1(tau), "Theta": num1(theta),
               "Type": ctype}
        info = StructArray(fields, [[row]])
        requested = it._nout_stack[-1]
        if requested >= 2:
            return H["multi_out"](it, [num1(kp), num1(ki),
                                       num1(kd), info])
        return info

    cat = "کنترل و سیستم"
    return {
        "pidtune": (pidtune,
                    "c = pidtune(sys, 'pid', wc)  یا  "
                    "[Kp, Ki, Kd, c] = pidtune(sys, 'pi')\n"
                    "تنظیم PID به روش IMC/SIMC: سامانهٔ پایدار "
                    "نخست با پاسخ پله به مدل درجه‌یک با تأخیر "
                    "K*exp(-Theta*s)/(Tau*s+1) برازش می‌شود "
                    "(گذرهای 28.3 و 63.2 درصد)، سپس "
                    "Kp=Tau/(K*(Lambda+Theta)) و "
                    "Ti=min(Tau, 4*(Lambda+Theta)) و "
                    "Td=Theta/2. Lambda=1/wc است و بی‌ wc "
                    "max(Theta, Tau/10). ساختار خروجی Kp و Ki "
                    "و Kd و Ti و Td و Tf=Td/10 و پارامترهای "
                    "برازش را دارد تا تقریب آشکار باشد.\n"
                    "مثال: c = pidtune(tf(2, [10 1]), 'pi', 0.5)",
                    (-1, 4), cat),
    }
