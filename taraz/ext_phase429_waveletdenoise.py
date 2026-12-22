"""Phase 429: waveletdenoise - wavelet shrinkage denoising.

Orthogonal periodised DWT with Haar, db2, db4 or sym4 filters;
detail coefficients are thresholded (soft or hard) with a
universal, SURE, or BayesShrink threshold, or a fixed numeric
threshold, or 'none' (exact reconstruction).  Noise sigma is
estimated by MAD of the finest detail level.  The signal is
reflection-padded to a multiple of 2^Level and trimmed back, so
any length works and 'none' returns the input exactly.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

    FILTERS = {
        "haar": [1 / math.sqrt(2), 1 / math.sqrt(2)],
        "db2": [0.4829629131445341, 0.8365163037378079,
                0.2241438680420134, -0.12940952255126037],
        "db4": [0.2303778133088964, 0.7148465705529154,
                0.6308807679398587, -0.027983769416859854,
                -0.18703481171909309, 0.030841381835560764,
                0.0328830116668852, -0.010597401785069032],
        "sym4": [0.03222310060407815, -0.012603967262037833,
                 -0.09921954357693522, 0.29785779560527736,
                 0.8037387518059161, 0.49761866763201545,
                 -0.02963552764599851, -0.07576571478927333],
    }

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def dwt_step(x, h, g):
        n = len(x)
        half = n // 2
        idx = (2 * np.arange(half)[:, None]
               + np.arange(len(h))[None, :]) % n
        return x[idx] @ h, x[idx] @ g

    def idwt_step(a, d, h, g):
        half = len(a)
        n = 2 * half
        x = np.zeros(n)
        idx = (2 * np.arange(half)[:, None]
               + np.arange(len(h))[None, :]) % n
        np.add.at(x, idx.ravel(),
                  (np.outer(a, h) + np.outer(d, g)).ravel())
        return x

    def waveletdenoise(it, a):
        if not a:
            err("waveletdenoise یک ورودی می‌خواهد: [xd, info] = "
                "waveletdenoise(x)")
        if text_of(a[0]) is not None:
            err("waveletdenoise: x بردار عددی است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err("waveletdenoise: x بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err("waveletdenoise: x باید حقیقی باشد")
            arr = arr.real
        x = arr.ravel().astype(float)
        if not np.all(np.isfinite(x)):
            err("waveletdenoise: x باید متناهی باشد")
        n = len(x)
        if n < 8:
            err("waveletdenoise: دست‌کم 8 نمونه لازم است")
        opts = name_value("waveletdenoise", list(a[1:]),
                          ["Wavelet", "Level", "Threshold",
                           "Mode"])
        wavelet = "db4"
        if "Wavelet" in opts:
            wv = text_of(opts["Wavelet"])
            if wv is None or wv.strip().lower() not in FILTERS:
                err("waveletdenoise: Wavelet یکی از 'haar' و "
                    "'db2' و 'db4' و 'sym4' است")
            wavelet = wv.strip().lower()
        max_level = int(math.floor(math.log2(n)))
        level = min(4, max_level)
        if "Level" in opts:
            try:
                lf = float(scalar(opts["Level"]))
            except EvalError:
                err("waveletdenoise: Level عدد صحیح مثبت است")
            if lf != int(lf) or lf < 1 or lf > max_level:
                err("waveletdenoise: Level عدد صحیح مثبت و "
                    "حداکثر log2 طول سیگنال است")
            level = int(lf)
        mode = "soft"
        if "Mode" in opts:
            mv = text_of(opts["Mode"])
            if mv is None or mv.strip().lower() not in (
                    "soft", "hard"):
                err("waveletdenoise: Mode یکی از 'soft' و "
                    "'hard' است")
            mode = mv.strip().lower()
        thr_kind = "bayes"
        thr_value = None
        if "Threshold" in opts:
            tv = opts["Threshold"]
            tt = text_of(tv)
            if tt is not None:
                if tt.strip().lower() not in (
                        "universal", "sure", "bayes", "none"):
                    err("waveletdenoise: Threshold یکی از "
                        "'universal' و 'sure' و 'bayes' و "
                        "'none' یا عدد نامنفی است")
                thr_kind = tt.strip().lower()
            else:
                try:
                    thr_value = float(scalar(tv))
                except EvalError:
                    err("waveletdenoise: Threshold یکی از "
                        "'universal' و 'sure' و 'bayes' و "
                        "'none' یا عدد نامنفی است")
                if thr_value < 0 or not np.isfinite(thr_value):
                    err("waveletdenoise: آستانهٔ عددی نامنفی است")
                thr_kind = "fixed"
        h = np.array(FILTERS[wavelet])
        g = np.array([((-1) ** j) * h[len(h) - 1 - j]
                      for j in range(len(h))])
        # Reflection-pad to a multiple of 2^level.
        block = 2 ** level
        n_pad = int(math.ceil(n / block)) * block
        if n_pad > n:
            pad = n_pad - n
            x_pad = np.concatenate(
                [x, x[-2:-2 - pad:-1] if pad <= n - 1
                 else np.resize(x[::-1], pad)])
        else:
            x_pad = x.copy()
        details = []
        approx = x_pad
        for _ in range(level):
            approx, d = dwt_step(approx, h, g)
            details.append(d)
        sigma = float(np.median(np.abs(details[0])) / 0.6745) \
            if len(details[0]) else 0.0
        thresholds = np.zeros(level)
        new_details = []
        for j, d in enumerate(details):
            if thr_kind == "none":
                thr = 0.0
            elif thr_kind == "fixed":
                thr = thr_value
            elif thr_kind == "universal":
                thr = sigma * math.sqrt(2 * math.log(n))
            elif thr_kind == "bayes":
                var_d = float(np.var(d))
                var_x = max(var_d - sigma ** 2, 0.0)
                thr = sigma ** 2 / math.sqrt(var_x) \
                    if var_x > 0 else float(np.max(np.abs(d))) \
                    if len(d) else 0.0
            else:  # sure
                if sigma == 0 or len(d) == 0:
                    thr = 0.0
                else:
                    z = np.sort(np.abs(d) / sigma)
                    m = len(z)
                    # SURE for soft thresholding (Donoho-Johnstone).
                    risks = (m - 2 * np.arange(1, m + 1)
                             + np.cumsum(z ** 2)
                             + (m - np.arange(1, m + 1)) * z ** 2)
                    # Hybrid SURE: cap at the universal
                    # threshold (SURE is unreliable on the
                    # few coarse-level coefficients).
                    thr = min(sigma * float(
                        z[int(np.argmin(risks))]),
                        sigma * math.sqrt(2 * math.log(n)))
            thresholds[j] = thr
            if mode == "soft":
                new_details.append(np.sign(d)
                                   * np.maximum(np.abs(d) - thr, 0))
            else:
                new_details.append(d * (np.abs(d) > thr))
        rec = approx
        for j in range(level - 1, -1, -1):
            rec = idwt_step(rec, new_details[j], h, g)
        xd = rec[:n]
        energy_in = float(x @ x)
        energy_out = float(xd @ xd)
        info = StructArray(
            ["wavelet", "level", "mode", "thresholdKind",
             "thresholds", "sigma", "energyRatio"],
            [[{"wavelet": wavelet, "level": num(level),
               "mode": mode, "thresholdKind": thr_kind,
               "thresholds": thresholds.reshape(-1, 1),
               "sigma": num(sigma),
               "energyRatio": num(energy_out / energy_in
                                  if energy_in > 0 else 0.0)}]])
        return multi_out(it, [xd.reshape(-1, 1), info])

    return {"waveletdenoise": (
        waveletdenoise,
        "[xd, info] = waveletdenoise(x, 'Wavelet', 'db4')\n"
        "حذف نویز موجکی با تبدیل موجک گسستهٔ متعامد دوره‌ای و "
        "آستانه‌گذاری ضرایب جزئیات: 'Wavelet' یکی از 'haar' و "
        "'db2' و 'db4' (پیش‌فرض) و 'sym4'، 'Level' ژرفای تجزیه، "
        "'Threshold' یکی از 'bayes' (پیش‌فرض، BayesShrink "
        "سطح‌به‌سطح) و 'universal' و 'sure' (با سقف universal) "
        "و 'none' (بازسازی دقیق) یا عدد ثابت و 'Mode' "
        "آستانهٔ 'soft' یا 'hard' است. سیگمای نویز از MAD "
        "ریزترین سطح برآورد می‌شود و طول‌های نامضرب با بازتاب "
        "لبه کامل می‌شوند. info آستانه‌های هر سطح و سیگما را دارد.\n"
        "مثال: t = (1:512)'; [xd, info] = waveletdenoise("
        "sin(2*pi*t/64) + 0.3*sin(13*t))",
        (-1, 2), "پردازش سیگنال")}
