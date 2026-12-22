"""Phase 862: exact Shapley value of a coalitional game.

v(S) is given for every coalition as a vector of length 2^n,
indexed by bitmask + 1 (bit i-1 set <=> player i in S), with
v(empty) = 0.  Exact subset formula, n <= 12.  info also
reports the core slack of the Shapley allocation itself:
min over S of sum_{i in S} phi_i - v(S), negative exactly when
the Shapley value lies outside the core.
"""
import math
from math import factorial


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def shapleyvalue(it, a):
        if len(a) != 1:
            raise EvalError(
                "shapleyvalue یک ورودی می‌خواهد: "
                "[phi, info] = shapleyvalue(v)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("shapleyvalue: v بردار عددی است، نه رشته")
        arr = H["as_array"](a[0])
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError("shapleyvalue: v مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size < 2:
            raise EvalError(
                "shapleyvalue: v برداری با طول 2^n و n دست‌کم ۱ است")
        v = arr.ravel()
        if not np.all(np.isfinite(v)):
            raise EvalError("shapleyvalue: همهٔ ارزش ائتلاف‌ها متناهی‌اند")
        n = int(round(math.log2(v.size)))
        if (1 << n) != v.size:
            raise EvalError(
                "shapleyvalue: طول v باید توان ۲ باشد (ارزش همهٔ ائتلاف‌ها)")
        if n > 12:
            raise EvalError(
                "shapleyvalue: شمار بازیکنان حداکثر ۱۲ است (محاسبهٔ دقیق)")
        if abs(v[0]) > 1e-9 * max(1.0, abs(v[-1])):
            raise EvalError(
                "shapleyvalue: ارزش ائتلاف تهی v(1) باید صفر باشد")
        popcount = [bin(s).count("1") for s in range(1 << n)]
        weight = [factorial(k) * factorial(n - k - 1) / factorial(n)
                  for k in range(n)]
        phi = np.zeros(n)
        for i in range(n):
            bit = 1 << i
            total = 0.0
            for s in range(1 << n):
                if s & bit:
                    continue
                total += weight[popcount[s]] * (v[s | bit] - v[s])
            phi[i] = total
        # Core slack of phi and dummy players.
        min_slack = math.inf
        for s in range(1, 1 << n):
            got = sum(phi[i] for i in range(n) if s & (1 << i))
            min_slack = min(min_slack, got - v[s])
        dummy = []
        for i in range(n):
            bit = 1 << i
            if all(abs(v[s | bit] - v[s]) <= 1e-12
                   for s in range(1 << n) if not s & bit):
                dummy.append(i + 1)
        fields = ["n", "totalValue", "efficiencyGap", "coreMinSlack",
                  "inCore", "dummyPlayers"]
        row = {
            "n": num(n),
            "totalValue": num(v[-1]),
            "efficiencyGap": num(phi.sum() - v[-1]),
            "coreMinSlack": num(min_slack),
            "inCore": num(1 if min_slack >= -1e-9 else 0),
            "dummyPlayers": (np.array([dummy], dtype=float)
                             if dummy else np.zeros((1, 0))),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([phi]), info])

    return {
        "shapleyvalue": (
            shapleyvalue,
            "[phi, info] = shapleyvalue(v)\n"
            "مقدار شپلی دقیق بازی ائتلافی: v ارزش همهٔ ائتلاف‌هاست، "
            "برداری با طول 2^n که خانهٔ mask+1 ارزش ائتلافی است که "
            "بیت i-1 ماسکش عضویت بازیکن i را نشان می‌دهد و v(1) "
            "ارزش ائتلاف تهی و صفر است؛ n حداکثر ۱۲. phi سهم هر "
            "بازیکن است و جمعش دقیقاً ارزش ائتلاف بزرگ است. info "
            "شکاف کارایی، کمینهٔ شلختگی هستهٔ خود تخصیص شپلی "
            "(منفی یعنی بیرون هسته) و بازیکنان بی‌اثر را می‌دهد.\n"
            "مثال: [phi, info] = shapleyvalue([0 0 0 1 0 1 0 1])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
