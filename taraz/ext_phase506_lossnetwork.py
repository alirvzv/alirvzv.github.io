"""Phase 506: Erlang loss network (lossnetwork).

Routes r offer rho_r Erlangs and seize A(l,r) units of link l with
capacity C(l); a call that cannot seize every unit is lost.  The
product-form stationary law is evaluated exactly: by the
Kaufman-Roberts recursion for a single link (any capacity), and by
pruned state enumeration for several links.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"lossnetwork: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"lossnetwork: {what} باید ماتریس ناتهی حقیقی باشد")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"lossnetwork: {what} نباید NaN یا Inf داشته باشد")
        return a

    def _vec(v, what):
        a = _mat(v, what)
        if min(a.shape) != 1:
            raise EvalError(f"lossnetwork: {what} باید بردار باشد")
        return a.ravel()

    def lossnetwork(it, a):
        if len(a) != 3:
            raise EvalError(
                "lossnetwork سه ورودی می‌خواهد: "
                "[blocking, summary, table] = lossnetwork(A, C, rho)")
        amat = _mat(a[0], "A (ماتریس پیوند-مسیر)")
        cap = _vec(a[1], "C (گنجایش هر پیوند)")
        rho = _vec(a[2], "rho (بار عرضه‌شدهٔ هر مسیر، ارلانگ)")
        n_links, n_routes = amat.shape
        if cap.size != n_links or rho.size != n_routes:
            raise EvalError(
                "lossnetwork: A باید پیوند×مسیر باشد و C و rho "
                "به‌ترتیب هم‌اندازهٔ سطرها و ستون‌های آن")
        if n_links > 16 or n_routes > 16:
            raise EvalError(
                "lossnetwork: شمار پیوند و مسیر هر یک حداکثر 16 است")
        if np.any(amat != np.round(amat)) or np.any(amat < 0):
            raise EvalError(
                "lossnetwork: درایه‌های A واحدهای صحیح نامنفی‌اند")
        if np.any(cap != np.round(cap)) or np.any(cap < 0) \
                or np.any(cap > 100000):
            raise EvalError(
                "lossnetwork: C گنجایش‌های صحیح میان 0 و 100000 است")
        if np.any(rho < 0):
            raise EvalError("lossnetwork: rho نامنفی است (ارلانگ)")
        if np.any(amat.sum(axis=0) == 0):
            raise EvalError(
                "lossnetwork: هر مسیر دست‌کم یک واحد از یک پیوند "
                "می‌خواهد")
        amat_i = amat.astype(int)
        cap_i = cap.astype(int)
        if n_links == 1:
            blocking, mean_n, util, n_states, log_norm = _single_link(
                amat_i[0], int(cap_i[0]), rho, np)
        else:
            blocking, mean_n, util, n_states, log_norm = _enumerate(
                amat_i, cap_i, rho, np, EvalError)
        carried = rho * (1.0 - blocking)
        table = np.column_stack([
            np.arange(1, n_routes + 1, dtype=float), rho, blocking,
            carried, mean_n])
        fields = ["linkUtilization", "totalCarried", "numStates",
                  "logNorm", "numLinks", "numRoutes"]
        summary = H["StructArray"](fields, [[{
            "linkUtilization": util.reshape(1, -1),
            "totalCarried": np.array([[float(carried.sum())]]),
            "numStates": np.array([[float(n_states)]]),
            "logNorm": np.array([[float(log_norm)]]),
            "numLinks": np.array([[float(n_links)]]),
            "numRoutes": np.array([[float(n_routes)]]),
        }]])
        return H["multi_out"](it, [blocking.reshape(1, -1), summary, table])

    def _single_link(band, capacity, rho, np):
        # Kaufman-Roberts: q(x) unnormalised occupancy weights,
        # x*q(x) = sum_r rho_r*b_r*q(x-b_r).
        q = np.zeros(capacity + 1)
        q[0] = 1.0
        log_scale = 0.0
        for x in range(1, capacity + 1):
            total = 0.0
            for r in range(rho.size):
                b = int(band[r])
                if 0 < b <= x:
                    total += rho[r] * b * q[x - b]
            q[x] = total / x
            if q[x] > 1e100:            # rescale to avoid overflow
                q[:x + 1] *= 1e-100
                log_scale += 100.0 * math.log(10.0)
        norm = q.sum()
        p = q / norm
        blocking = np.empty(rho.size)
        for r in range(rho.size):
            b = int(band[r])
            if b == 0:
                blocking[r] = 0.0
            elif b > capacity:
                blocking[r] = 1.0
            else:
                blocking[r] = float(p[capacity - b + 1:].sum())
        mean_n = rho * (1.0 - blocking)
        mean_occ = float(np.sum(np.arange(capacity + 1) * p))
        util = np.array([mean_occ / capacity if capacity else 0.0])
        return blocking, mean_n, util, capacity + 1, \
            float(math.log(norm) + log_scale)

    def _enumerate(amat, cap, rho, np, EvalError):
        n_links, n_routes = amat.shape
        states = []
        log_w = []
        usage = np.zeros(n_links, dtype=int)
        current = np.zeros(n_routes, dtype=int)

        def recurse(r, lw):
            if len(states) > 2000000:
                raise EvalError(
                    "lossnetwork: فضای حالت از دو میلیون بزرگ‌تر شد؛ "
                    "گنجایش یا شمار مسیر را کم کنید")
            if r == n_routes:
                states.append(current.copy())
                log_w.append(lw)
                return
            n = 0
            while True:
                if n > 0:
                    usage[:] += amat[:, r]
                    if np.any(usage > cap):
                        usage[:] -= amat[:, r]
                        break
                    current[r] = n
                if rho[r] == 0 and n > 0:
                    break
                w = lw + (n * math.log(rho[r]) - math.lgamma(n + 1)
                          if n > 0 else 0.0)
                recurse(r + 1, w)
                if rho[r] == 0:
                    break
                n += 1
            if current[r] > 0:
                usage[:] -= current[r] * amat[:, r]
                current[r] = 0

        recurse(0, 0.0)
        s_mat = np.asarray(states, dtype=float)
        lw = np.asarray(log_w)
        w = np.exp(lw - lw.max())
        p = w / w.sum()
        log_norm = float(lw.max() + math.log(w.sum()))
        occ = s_mat @ amat.T.astype(float)
        blocking = np.empty(n_routes)
        for r in range(n_routes):
            full = np.any(occ + amat[:, r] > cap, axis=1)
            blocking[r] = float(p[full].sum())
        mean_n = np.sum(s_mat * p[:, None], axis=0)
        mean_occ = np.sum(occ * p[:, None], axis=0)
        util = np.where(cap > 0, mean_occ / np.maximum(cap, 1), 0.0)
        return blocking, mean_n, util, len(states), log_norm

    help_text = (
        "[blocking, summary, table] = lossnetwork(A, C, rho)\n"
        "شبکهٔ اتلاف ارلانگ: مسیر r بار rho(r) ارلانگ عرضه می‌کند و "
        "از پیوند l به‌اندازهٔ A(l,r) واحد می‌گیرد؛ تماسی که همهٔ "
        "واحدها را نگیرد از دست می‌رود. blocking احتمال اتلاف هر مسیر "
        "از قانون ضرب‌فرم دقیق است: تک‌پیوند با بازگشت کافمن-رابرتس "
        "در هر گنجایشی و چندپیوند با شمارش هرس‌شدهٔ حالت‌ها. table "
        "ستون‌های [مسیر، rho، اتلاف، بار حمل‌شده، میانگین شمار تماس] "
        "و summary بهره‌برداری هر پیوند و بار حمل‌شدهٔ کل را دارد.\n"
        "مثال: [b, s] = lossnetwork([1 1; 1 0], [2 1], [1.5 0.5])")
    return {"lossnetwork": (lossnetwork, help_text, (-1, 3),
                            "جعبه‌ابزار مهندسی صنایع")}
