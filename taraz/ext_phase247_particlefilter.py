"""Phase 247: bootstrap particle filter for a scalar local-level model."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]

    def _scalar(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size != 1:
            raise EvalError(
                f"particlefilter: {name} باید اسکالر عددی حقیقی باشد")
        x = float(np.asarray(arr, dtype=float).ravel()[0])
        if not np.isfinite(x):
            raise EvalError(f"particlefilter: {name} نباید نامتناهی باشد")
        return x

    def particlefilter(it, a):
        if not 2 <= len(a) <= 6:
            raise EvalError(
                "particlefilter دو تا شش ورودی می‌خواهد: particlefilter"
                "(y, N [, seed, sigmaState, sigmaObs, x0])")
        y_arr = as_array(a[0])
        if not isinstance(y_arr, np.ndarray) or np.iscomplexobj(y_arr) \
                or y_arr.size == 0 or min(y_arr.shape) != 1:
            raise EvalError(
                "particlefilter: y باید بردار مشاهده‌های ناتهی باشد")
        y = np.asarray(y_arr, dtype=float).ravel()
        if not np.all(np.isfinite(y)):
            raise EvalError("particlefilter: y نباید نامتناهی باشد")
        n_real = _scalar(a[1], "N (شمار ذره‌ها)")
        if n_real != int(n_real) or n_real < 10 or n_real > 1000000:
            raise EvalError(
                "particlefilter: N شمار ذره‌هاست (عدد صحیح، دست‌کم 10)")
        N = int(n_real)
        seed = _scalar(a[2], "seed") if len(a) >= 3 else 0.0
        if seed != int(seed) or seed < 0:
            raise EvalError("particlefilter: seed عدد صحیح نامنفی است")
        sigma_state = _scalar(a[3], "sigmaState") if len(a) >= 4 else 1.0
        sigma_obs = _scalar(a[4], "sigmaObs") if len(a) >= 5 else 1.0
        x0 = _scalar(a[5], "x0") if len(a) >= 6 else 0.0
        if sigma_state <= 0:
            raise EvalError("particlefilter: sigmaState باید مثبت باشد")
        if sigma_obs <= 0:
            raise EvalError("particlefilter: sigmaObs باید مثبت باشد")
        rng = np.random.default_rng(int(seed))
        T = len(y)
        xhat = np.empty(T)
        ess = np.empty(T)
        particles = x0 + sigma_state * rng.standard_normal(N)
        for t in range(T):
            if t > 0:
                particles = particles + sigma_state * rng.standard_normal(N)
            log_w = -0.5 * ((y[t] - particles) / sigma_obs) ** 2
            log_w -= log_w.max()
            w = np.exp(log_w)
            w /= w.sum()
            ess[t] = 1.0 / np.sum(w ** 2)
            xhat[t] = float(np.sum(w * particles))
            # Systematic resampling every step (bootstrap filter).
            positions = (rng.random() + np.arange(N)) / N
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            idx = np.searchsorted(cdf, positions)
            particles = particles[idx]
        return multi_out(it, [xhat.reshape(1, -1), ess.reshape(1, -1)])

    help_text = (
        "[xhat, ess] = particlefilter(y, N [, seed, sigmaState, "
        "sigmaObs, x0])\n"
        "فیلتر ذره‌ای بوت‌استرپ با بازنمونه‌گیری سیستماتیک برای مدل "
        "سطح محلی اسکالر x(t+1)=x(t)+sigmaState*eps و "
        "y(t)=x(t)+sigmaObs*eta. xhat میانگین پسین حالت در هر زمان و "
        "ess اندازهٔ نمونهٔ مؤثر پیش از بازنمونه‌گیری است (میان 1 و N). "
        "seed نتیجه را تکرارپذیر می‌کند.\n"
        "مثال: [xh, ess] = particlefilter([1 1.2 0.9 1.1], 500, 42, 0.3, 0.5)")
    return {"particlefilter": (particlefilter, help_text, (-1, 2),
                               "پردازش سیگنال و تصویر")}
