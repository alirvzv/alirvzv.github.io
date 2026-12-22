"""Phase 847: glicko2 -- Glicko-2 rating period update.

Implements Glickman's Glicko-2 exactly: ratings, rating
deviations (RD) and volatilities for all players are updated
simultaneously over one rating period from matches [i j score].
The new volatility is found with the Illinois algorithm on
Glickman's f(x); idle players keep rating and volatility and
their RD grows to sqrt(RD^2 + (173.7178*sigma)^2).  The scale
factor 173.7178 = 400/ln(10) converts between the Glicko and
internal scales.  info gives the conservative rating r-2*RD,
95% intervals and per-player game counts.
"""
import math

Q = 173.7178


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name, n=None):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"glicko2: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"glicko2: {name} بردار ناتهی است")
        if n is not None and arr.size != n:
            raise EvalError(f"glicko2: {name} باید {n} عضو داشته "
                            "باشد")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"glicko2: {name} عدد متناهی می‌خواهد")
        return [float(x) for x in arr.ravel()]

    def g(phi):
        return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi
                               / (math.pi * math.pi))

    def new_volatility(sigma, phi, v, delta, tau):
        a = math.log(sigma * sigma)
        eps = 1e-6

        def f(x):
            ex = math.exp(x)
            num_ = ex * (delta * delta - phi * phi - v - ex)
            den = 2.0 * (phi * phi + v + ex) ** 2
            return num_ / den - (x - a) / (tau * tau)

        A = a
        if delta * delta > phi * phi + v:
            B = math.log(delta * delta - phi * phi - v)
        else:
            k = 1
            while f(a - k * tau) < 0:
                k += 1
                if k > 10000:
                    raise EvalError("glicko2: نوسان تازه یافت نشد")
            B = a - k * tau
        fA, fB = f(A), f(B)
        for _ in range(1000):
            if abs(B - A) <= eps:
                break
            C = A + (A - B) * fA / (fB - fA)
            fC = f(C)
            if fC * fB <= 0:
                A, fA = B, fB
            else:
                fA /= 2.0
            B, fB = C, fC
        return math.exp(A / 2.0)

    def glicko2(it, a):
        if not 4 <= len(a) <= 5:
            raise EvalError(
                "glicko2 چهار یا پنج ورودی می‌خواهد: "
                "[ratings, info] = glicko2(ratings, RDs, vols, "
                "matches, tau) که matches سطرهای [i j score] است")
        ratings = vec(a[0], "رتبه‌ها")
        n = len(ratings)
        if n < 2 or n > 10000:
            raise EvalError("glicko2: شمار بازیکنان میان ۲ و "
                            "۱۰۰۰۰ است")
        rds = vec(a[1], "انحراف‌های رتبه", n)
        vols = vec(a[2], "نوسان‌ها", n)
        if any(r <= 0 or r > 1000 for r in rds):
            raise EvalError("glicko2: هر RD میان ۰ و ۱۰۰۰ است")
        if any(s <= 0 or s > 1 for s in vols):
            raise EvalError("glicko2: هر نوسان میان ۰ و ۱ است")
        tau = 0.5
        if len(a) == 5:
            try:
                tau = float(H["scalar"](a[4]))
            except Exception:
                raise EvalError("glicko2: tau عدد اسکالر است") \
                    from None
            if not 0 < tau <= 2:
                raise EvalError("glicko2: tau میان ۰ و ۲ است")
        try:
            m = np.asarray(H["as_array"](a[3]), dtype=float)
        except Exception:
            raise EvalError("glicko2: matches ماتریس عددی است") \
                from None
        if m.size == 0:
            games = [[] for _ in range(n)]
        else:
            if m.ndim != 2 or m.shape[1] != 3:
                raise EvalError("glicko2: matches ماتریس Mx3 با "
                                "سطرهای [i j score] است")
            if m.shape[0] > 1000000:
                raise EvalError("glicko2: بیش از یک میلیون مسابقه "
                                "پذیرفته نمی‌شود")
            games = [[] for _ in range(n)]
            for row in m:
                i, j, s = float(row[0]), float(row[1]), float(row[2])
                if i != int(i) or j != int(j) or not 1 <= i <= n \
                        or not 1 <= j <= n or i == j:
                    raise EvalError(
                        "glicko2: اندیس بازیکنان عدد صحیح میان ۱ و "
                        "شمار بازیکنان و i نابرابر j است")
                if s not in (0.0, 0.5, 1.0):
                    raise EvalError("glicko2: score یکی از ۰، ۰٫۵ و "
                                    "۱ است")
                games[int(i) - 1].append((int(j) - 1, s))
                games[int(j) - 1].append((int(i) - 1, 1.0 - s))
        mu = [(r - 1500.0) / Q for r in ratings]
        phi = [r / Q for r in rds]
        out_r, out_rd, out_vol = [], [], []
        for i in range(n):
            if not games[i]:
                phi_new = math.sqrt(phi[i] ** 2 + vols[i] ** 2)
                out_r.append(ratings[i])
                out_rd.append(Q * phi_new)
                out_vol.append(vols[i])
                continue
            v_inv = 0.0
            d_sum = 0.0
            for j, s in games[i]:
                gj = g(phi[j])
                e = 1.0 / (1.0 + math.exp(-gj * (mu[i] - mu[j])))
                v_inv += gj * gj * e * (1.0 - e)
                d_sum += gj * (s - e)
            v = 1.0 / v_inv
            delta = v * d_sum
            sigma_new = new_volatility(vols[i], phi[i], v, delta,
                                       tau)
            phi_star = math.sqrt(phi[i] ** 2 + sigma_new ** 2)
            phi_new = 1.0 / math.sqrt(1.0 / phi_star ** 2 + 1.0 / v)
            mu_new = mu[i] + phi_new ** 2 * d_sum
            out_r.append(Q * mu_new + 1500.0)
            out_rd.append(Q * phi_new)
            out_vol.append(sigma_new)
        fields = ["ratings", "ratingDeviations", "volatilities",
                  "conservativeRating", "interval95", "gamesPlayed",
                  "tau"]
        info = StructArray(fields, [[{
            "ratings": np.array([out_r], dtype=float),
            "ratingDeviations": np.array([out_rd], dtype=float),
            "volatilities": np.array([out_vol], dtype=float),
            "conservativeRating": np.array(
                [[r - 2 * d for r, d in zip(out_r, out_rd)]],
                dtype=float),
            "interval95": np.array(
                [[r - 2 * d for r, d in zip(out_r, out_rd)],
                 [r + 2 * d for r, d in zip(out_r, out_rd)]],
                dtype=float),
            "gamesPlayed": np.array(
                [[len(g) for g in games]], dtype=float),
            "tau": num(tau),
        }]])
        return multi_out(it, [np.array([out_r], dtype=float), info])

    return {"glicko2": (
        glicko2,
        "[ratings, info] = glicko2(ratings, RDs, vols, matches, "
        "tau)\n"
        "رتبه‌بندی Glicko-2 گلیکمن برای یک دورهٔ رتبه‌بندی: "
        "matches سطرهای [i j score] است و رتبه، انحراف رتبه RD و "
        "نوسان هر سه هم‌زمان و بر پایهٔ مقادیر آغاز دوره به‌روز "
        "می‌شوند؛ نوسان تازه با الگوریتم ایلینوی روی تابع گلیکمن "
        "یافت می‌شود و tau (پیش‌فرض ۰٫۵) شتاب تغییر نوسان را "
        "مهار می‌کند. بازیکن بی‌بازی رتبه و نوسانش را نگه می‌دارد "
        "و RD او sqrt(RD^2+(173.7178*sigma)^2) می‌شود. info "
        "رتبه‌های تازه، RD و نوسان تازه، رتبهٔ محافظه‌کارانهٔ "
        "r-2*RD و بازهٔ ۹۵ درصدی را می‌دهد.\n"
        "مثال: [ratings, info] = glicko2([1500 1400 1550 1700], "
        "[200 30 100 300], [0.06 0.06 0.06 0.06], "
        "[1 2 1; 1 3 0; 1 4 0], 0.5)",
        (-1, 2), "ورزش و بازی")}
