"""Phase 451: agent-based SIR epidemic simulation.

Synchronous discrete steps.  Well-mixed (no adjacency): a susceptible
is infected with probability 1 - exp(-beta * I / N), so beta is the
transmission rate and beta/gamma approximates R0.  With an adjacency
matrix, infection travels along edges: probability
1 - (1 - beta)^k for k infected neighbours, beta in [0, 1].  An
infected agent recovers each step with probability gamma.  The first
initialInfected agents start infected, which makes network runs
reproducible and hand-checkable.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"epidemicsim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"epidemicsim: {what} ماتریس عددی ناتهی و "
                            "متناهی است")
        return a

    def sc(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"epidemicsim: {what} اسکالر است")
        return float(a.ravel()[0])

    def epidemicsim(it, a):
        if not 4 <= len(a) <= 7:
            raise EvalError("epidemicsim چهار تا هفت ورودی می‌خواهد: "
                            "[traj, info] = epidemicsim(N, beta, "
                            "gamma, initialInfected, steps, seed, "
                            "adjacency)")
        N = sc(a[0], "N")
        beta = sc(a[1], "beta")
        gamma = sc(a[2], "gamma")
        i0 = sc(a[3], "initialInfected")
        steps = sc(a[4], "steps") if len(a) >= 5 else 100.0
        seed = sc(a[5], "seed") if len(a) >= 6 else 1.0
        if N < 2 or N != int(N) or N > 200000:
            raise EvalError("epidemicsim: N عدد صحیح میان 2 و 200000 "
                            "است")
        N = int(N)
        if beta < 0:
            raise EvalError("epidemicsim: beta منفی نمی‌شود")
        if not 0 <= gamma <= 1:
            raise EvalError("epidemicsim: gamma احتمال بهبود در هر "
                            "گام، میان 0 و 1 است")
        if i0 < 0 or i0 != int(i0) or i0 > N:
            raise EvalError("epidemicsim: initialInfected عدد صحیح "
                            "میان 0 و N است")
        i0 = int(i0)
        if steps < 1 or steps != int(steps) or steps > 100000:
            raise EvalError("epidemicsim: steps عدد صحیح میان 1 و "
                            "100000 است")
        steps = int(steps)
        if seed < 0 or seed != int(seed):
            raise EvalError("epidemicsim: seed عدد صحیح نامنفی است")
        adj = None
        if len(a) == 7:
            adj = mat(a[6], "adjacency")
            if adj.shape != (N, N):
                raise EvalError("epidemicsim: adjacency ماتریس N×N "
                                "است")
            if np.any(adj < 0):
                raise EvalError("epidemicsim: وزن یال منفی نمی‌شود")
            if beta > 1:
                raise EvalError("epidemicsim: با شبکه، beta احتمال "
                                "سرایت از هر یال و میان 0 و 1 است")
            adj = adj.copy()
            np.fill_diagonal(adj, 0.0)
        rng = np.random.default_rng(int(seed))

        state = np.zeros(N, dtype=int)       # 0 S, 1 I, 2 R
        state[:i0] = 1
        traj = np.zeros((steps + 1, 4))
        traj[0] = [0, N - i0, i0, 0]
        for s in range(1, steps + 1):
            infected = state == 1
            susc = state == 0
            n_inf = int(np.sum(infected))
            if adj is not None:
                k = adj @ infected.astype(float)
                p_inf = 1.0 - (1.0 - beta) ** k
            elif n_inf > 0:
                p_inf = np.full(N, 1.0 - np.exp(-beta * n_inf / N))
            else:
                p_inf = np.zeros(N)
            new_inf = susc & (rng.random(N) < p_inf)
            recover = infected & (rng.random(N) < gamma)
            state[new_inf] = 1
            state[recover] = 2
            traj[s] = [s, np.sum(state == 0), np.sum(state == 1),
                       np.sum(state == 2)]
        peak_i = float(np.max(traj[:, 2]))
        peak_t = float(np.argmax(traj[:, 2]))
        if gamma > 0:
            if adj is not None:
                mean_deg = float(np.mean(np.sum(adj > 0, axis=1)))
                r0 = beta * mean_deg / gamma
            else:
                r0 = beta / gamma
        else:
            r0 = np.inf if beta > 0 else 0.0
        fields = ["peakInfected", "peakTime", "finalSize",
                  "attackRate", "finalS", "finalI", "finalR",
                  "approxR0"]
        row = {
            "peakInfected": num(peak_i),
            "peakTime": num(peak_t),
            "finalSize": num(N - traj[-1, 1]),
            "attackRate": num((N - traj[-1, 1]) / N),
            "finalS": num(traj[-1, 1]),
            "finalI": num(traj[-1, 2]),
            "finalR": num(traj[-1, 3]),
            "approxR0": num(r0),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [traj, info])

    return {"epidemicsim": (
        epidemicsim,
        "[traj, info] = epidemicsim(N, beta, gamma, initialInfected, "
        "steps, seed, adjacency)\n"
        "اپیدمی عامل‌محور SIR با گام هم‌زمان: بی‌شبکه، هر مستعد با "
        "احتمال 1-exp(-beta*I/N) مبتلا می‌شود و beta/gamma تقریب R0 "
        "است؛ با ماتریس مجاورت، سرایت از یال‌ها می‌گذرد و احتمال ابتلا "
        "1-(1-beta)^k برای k همسایهٔ مبتلا است. هر مبتلا در هر گام با "
        "احتمال gamma بهبود می‌یابد و نخستین initialInfected عامل "
        "مبتلا آغاز می‌کنند. traj ستون‌های [گام، S، I، R] و info اوج "
        "مبتلا و زمانش، اندازهٔ نهایی و نرخ حمله و R0 تقریبی را "
        "می‌دهد.\n"
        "مثال: [traj, info] = epidemicsim(1000, 0.3, 0.1, 5, 100, 7)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
