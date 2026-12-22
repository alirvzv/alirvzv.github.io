"""Phase 250: 2-opt improvement of a travelling-salesman tour."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]

    def tsp2opt(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "tsp2opt یک یا دو ورودی می‌خواهد: tsp2opt(coords [, tour])")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
            raise EvalError(
                "tsp2opt: coords باید ماتریس n×2 مختصات شهرها باشد (n>=3)")
        coords = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(coords)):
            raise EvalError("tsp2opt: coords نباید نامتناهی باشد")
        n = coords.shape[0]
        if len(a) == 2:
            t = as_array(a[1])
            if not isinstance(t, np.ndarray) or np.iscomplexobj(t) \
                    or t.size != n or min(t.shape) != 1:
                raise EvalError(
                    "tsp2opt: tour باید جایگشتی از 1 تا n باشد")
            tour = np.asarray(t, dtype=float).ravel()
            if not np.all(np.isfinite(tour)) \
                    or np.any(tour != np.round(tour)) \
                    or sorted(tour.astype(int).tolist()) != list(range(1, n + 1)):
                raise EvalError(
                    "tsp2opt: tour باید جایگشتی از 1 تا n باشد؛ "
                    "هر شهر دقیقاً یک بار")
            tour = tour.astype(int) - 1
        else:
            tour = np.arange(n)
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=2))

        def tour_length(t):
            return float(np.sum(dist[t, np.roll(t, -1)]))

        # Best-improvement 2-opt until no reversal shortens the tour.
        improved = True
        guard = 0
        while improved:
            improved = False
            guard += 1
            if guard > 10000:
                raise EvalError("tsp2opt: بهبود 2-opt همگرا نشد")
            best_gain = 1e-12
            best_pair = None
            for i in range(n - 1):
                a_city, b_city = tour[i], tour[i + 1]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c_city, d_city = tour[j], tour[(j + 1) % n]
                    gain = (dist[a_city, b_city] + dist[c_city, d_city]
                            - dist[a_city, c_city] - dist[b_city, d_city])
                    if gain > best_gain:
                        best_gain = gain
                        best_pair = (i, j)
            if best_pair is not None:
                i, j = best_pair
                tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                improved = True
        length = tour_length(tour)
        return multi_out(it, [(tour + 1).astype(float).reshape(1, -1),
                              np.array([[length]])])

    help_text = (
        "[tour, length] = tsp2opt(coords [, tour0])\n"
        "بهبود 2-opt مسیر فروشندهٔ دوره‌گرد: coords مختصات n×2 شهرها و "
        "tour0 مسیر آغازین (جایگشت 1..n، پیش‌فرض 1:n) است. وارون‌سازی "
        "بخش‌ها تا جایی ادامه می‌یابد که هیچ 2-optای مسیر بسته را "
        "کوتاه‌تر نکند (بهینهٔ محلی)؛ length طول کل مسیر بسته است.\n"
        "مثال: [t, L] = tsp2opt([0 0; 0 1; 1 1; 1 0], [1 3 2 4])")
    return {"tsp2opt": (tsp2opt, help_text, (-1, 2),
                        "گراف و بهینه‌سازی")}
