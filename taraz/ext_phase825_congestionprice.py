"""Phase 825: Pigouvian congestion pricing on a single link.
Travel time follows BPR, t(q) = t0*(1+alpha*(q/C)^beta); demand
is linear in generalised cost, q = A - B*(vot*t(q) + toll).  The
untolled equilibrium and the social optimum (toll equal to the
marginal external cost vot*q*dt/dq) are both solved by bisection
on q, which is monotone; welfare is gross benefit minus time
cost, toll revenue being a transfer.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def congestionprice(it, a):
        if len(a) != 7:
            raise EvalError(
                "congestionprice هفت ورودی می‌خواهد: "
                "[toll, info] = congestionprice(A, B, t0, alpha, "
                "beta, C, vot)")
        names = ("A", "B", "t0", "alpha", "beta", "C", "vot")
        vals = []
        for name, v in zip(names, a):
            try:
                vals.append(float(H["scalar"](v)))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    f"congestionprice: {name} عدد است") from None
        demand_a, demand_b, t0, alpha, beta, capacity, vot = vals
        if not all(np.isfinite(vals)):
            raise EvalError(
                "congestionprice: همهٔ ورودی‌ها متناهی‌اند")
        if demand_a <= 0 or demand_b <= 0 or t0 <= 0 \
                or capacity <= 0 or vot <= 0:
            raise EvalError(
                "congestionprice: A و B و t0 و C و vot مثبت‌اند")
        if alpha < 0 or beta <= 0:
            raise EvalError(
                "congestionprice: alpha نامنفی و beta مثبت است")

        def travel(q):
            return t0 * (1.0 + alpha * (q / capacity) ** beta)

        def marginal(q):
            # vot * q * dt/dq, the marginal external cost.
            if q == 0:
                return 0.0
            return (vot * t0 * alpha * beta
                    * (q / capacity) ** beta)

        def solve(extra):
            # q = A - B*(vot*t(q) + extra(q)); RHS decreasing in
            # q, so bisection on [0, A] is exact and bounded.
            lo, hi = 0.0, demand_a
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                rhs = demand_a - demand_b * (
                    vot * travel(mid) + extra(mid))
                if rhs > mid:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)

        if demand_a <= demand_b * vot * t0:
            raise EvalError(
                "congestionprice: حتی بی‌عوارض هم تقاضایی نیست؛ "
                "A نسبت به هزینهٔ سفر آزاد کوچک است")
        q_free = solve(lambda q: 0.0)
        q_opt = solve(marginal)
        toll = marginal(q_opt)

        def welfare(q):
            # Gross benefit int_0^q (A-s)/B ds minus time cost.
            return ((demand_a * q - 0.5 * q * q) / demand_b
                    - vot * travel(q) * q)

        fields = ["qFree", "qOpt", "tFree", "tOpt",
                  "marginalExternalCost", "revenue",
                  "welfareFree", "welfareOpt", "welfareGain"]
        row = {
            "qFree": np.array([[q_free]]),
            "qOpt": np.array([[q_opt]]),
            "tFree": np.array([[travel(q_free)]]),
            "tOpt": np.array([[travel(q_opt)]]),
            "marginalExternalCost": np.array([[toll]]),
            "revenue": np.array([[toll * q_opt]]),
            "welfareFree": np.array([[welfare(q_free)]]),
            "welfareOpt": np.array([[welfare(q_opt)]]),
            "welfareGain": np.array(
                [[welfare(q_opt) - welfare(q_free)]]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([[toll]]), info])

    help_text = (
        "[toll, info] = congestionprice(A, B, t0, alpha, beta, "
        "C, vot)\n"
        "قیمت‌گذاری ازدحام پیگویی روی یک پیوند: زمان سفر BPR "
        "است t=t0*(1+alpha*(q/C)^beta) و تقاضا در هزینهٔ "
        "تعمیم‌یافته خطی است q=A-B*(vot*t+toll)؛ vot ارزش زمان "
        "است و واحد پول عوارض و vot یکی است. عوارض بهینه برابر "
        "هزینهٔ خارجی نهایی vot*q*dt/dq در جریان بهینهٔ اجتماعی "
        "است و هر دو تعادل بی‌عوارض و بهینه با نصف‌کردن روی q "
        "حل می‌شوند. info جریان و زمان سفر هر دو حالت، درآمد "
        "عوارض و رفاه هر دو حالت و سود رفاهی عوارض را می‌دهد؛ "
        "درآمد عوارض انتقال است و در رفاه شمرده نمی‌شود. "
        "alpha=0 یعنی بی‌ازدحامی و عوارض صفر.\n"
        "مثال: [toll, info] = congestionprice(4000, 50, 0.5, "
        "0.15, 4, 2000, 20)")
    return {"congestionprice": (congestionprice, help_text, (7, 2),
                                "جعبه‌ابزار مهندسی صنایع")}
