"""Phase 327: assembly line balancing SALBP-1 (RPW + COMSOAL).

Given task times t, a precedence matrix Prec (Prec(i,j)=1 means
task i must finish before j starts) and cycle time C, assign
tasks to the fewest stations with load <= C respecting
precedence.  Two classical heuristics run and the better wins:

  RPW (ranked positional weight): weight_i = t_i + sum of t over
  all successors of i; stations are filled greedily with the
  highest-weight eligible task that fits.
  COMSOAL: randomised greedy -- at each step pick uniformly among
  eligible tasks that fit the open station -- repeated 2000 times
  with a fixed seed (deterministic output), keeping the best.

info.lowerBound = ceil(sum t / C) certifies optimality when the
heuristic meets it; info.efficiency and station loads report
balance quality.  SALBP-1 is NP-hard, so beyond the bound this
is a heuristic result and the help text says so.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"assemblyline: {name} باید عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"assemblyline: {name} باید عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(
                f"assemblyline: {name} ماتریس دوبعدی ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"assemblyline: {name} مقدار نامتناهی یا NaN دارد")
        return a

    def assemblyline(it, a):
        if len(a) != 3:
            raise EvalError(
                "assemblyline سه ورودی می‌خواهد: "
                "[assign, nStations, info] = "
                "assemblyline(t, Prec, C)")
        t = mat("t", a[0]).ravel()
        Prec = mat("Prec", a[1])
        C = H["scalar"](a[2])
        n = t.size
        if Prec.shape != (n, n):
            raise EvalError(
                f"assemblyline: Prec ماتریس تقدم {n}x{n} است؛ "
                "Prec(i,j)=1 یعنی کار i پیش از j")
        if np.any(t <= 0):
            raise EvalError(
                "assemblyline: t زمان هر کار و مثبت است")
        if not np.isfinite(C) or C <= 0:
            raise EvalError(
                "assemblyline: C زمان چرخه و مثبت است")
        if np.any(t > C):
            bad = int(np.argmax(t > C)) + 1
            raise EvalError(
                f"assemblyline: زمان کار {bad} از زمان چرخه "
                "بیشتر است؛ مسئله شدنی نیست")
        if np.any((Prec != 0) & (Prec != 1)):
            raise EvalError(
                "assemblyline: Prec فقط صفر و یک می‌گیرد")
        if np.any(np.diag(Prec) != 0):
            raise EvalError(
                "assemblyline: قطر Prec باید صفر باشد")
        preds = [set(np.where(Prec[:, j] == 1)[0].tolist())
                 for j in range(n)]
        succs = [set(np.where(Prec[i, :] == 1)[0].tolist())
                 for i in range(n)]
        # Transitive successors + cycle check via Kahn.
        indeg = [len(preds[j]) for j in range(n)]
        topo, stack = [], [j for j in range(n) if indeg[j] == 0]
        indeg_tmp = indeg[:]
        while stack:
            u = stack.pop()
            topo.append(u)
            for v in succs[u]:
                indeg_tmp[v] -= 1
                if indeg_tmp[v] == 0:
                    stack.append(v)
        if len(topo) != n:
            raise EvalError(
                "assemblyline: گراف تقدم چرخه دارد؛ تقدم‌ها باید "
                "DAG باشند")
        all_succ = [set() for _ in range(n)]
        for u in reversed(topo):
            for v in succs[u]:
                all_succ[u].add(v)
                all_succ[u] |= all_succ[v]
        rpw = np.array([t[i] + sum(t[j] for j in all_succ[i])
                        for i in range(n)])

        def greedy(choose):
            assign = np.zeros(n, dtype=int)
            done = set()
            station = 0
            while len(done) < n:
                station += 1
                load = 0.0
                while True:
                    eligible = [j for j in range(n)
                                if j not in done
                                and preds[j] <= done
                                and load + t[j] <= C + 1e-12]
                    if not eligible:
                        break
                    j = choose(eligible)
                    assign[j] = station
                    done.add(j)
                    load += t[j]
            return assign, station

        assign_rpw, n_rpw = greedy(
            lambda e: max(e, key=lambda j: (rpw[j], -j)))
        rng = np.random.default_rng(327)
        assign_best, n_best = assign_rpw, n_rpw
        for _ in range(2000):
            cand, nc = greedy(
                lambda e: e[int(rng.integers(len(e)))])
            if nc < n_best:
                assign_best, n_best = cand, nc
                if n_best == int(np.ceil(t.sum() / C - 1e-12)):
                    break
        loads = np.array([t[assign_best == s].sum()
                          for s in range(1, n_best + 1)])
        lb = int(np.ceil(t.sum() / C - 1e-12))
        info = H["StructArray"](
            ["rpwStations", "comsoalStations", "lowerBound",
             "loads", "efficiency", "rpw", "optimal"],
            [[{"rpwStations": np.array([[float(n_rpw)]]),
               "comsoalStations": np.array([[float(n_best)]]),
               "lowerBound": np.array([[float(lb)]]),
               "loads": loads.reshape(1, -1),
               "efficiency": np.array(
                   [[float(t.sum() / (n_best * C))]]),
               "rpw": rpw.reshape(1, -1),
               "optimal": H["logical_scalar"](n_best == lb)}]])
        return H["multi_out"](
            it, [assign_best.astype(float).reshape(-1, 1),
                 np.array([[float(n_best)]]), info])

    help_text = (
        "[assign, nStations, info] = assemblyline(t, Prec, C)\n"
        "بالانس خط مونتاژ SALBP-1: t(i) زمان کار i، Prec ماتریس "
        "تقدم است (Prec(i,j)=1 یعنی کار i باید پیش از j تمام "
        "شود) و C زمان چرخه؛ کارها به کمترین ایستگاه با بار "
        "حداکثر C و رعایت تقدم چیده می‌شوند. دو ابتکار کلاسیک "
        "اجرا و بهترشان برگزیده می‌شود: RPW با وزن موقعیتی هر کار "
        "(زمان خودش به‌علاوهٔ مجموع زمان همهٔ جانشینانش) و "
        "COMSOAL با انتخاب تصادفی میان کارهای واجد شرایط، 2000 "
        "تکرار با بذر ثابت تا خروجی قطعی باشد. assign(i) ایستگاه "
        "کار i است؛ info.lowerBound کران ceil(sum(t)/C) است و "
        "رسیدن به آن بهینگی را اثبات می‌کند (info.optimal)، و "
        "info.loads بار هر ایستگاه و info.efficiency کارایی خط "
        "است. مسئله NP-hard است و فراتر از کران، نتیجه ابتکاری "
        "است. خروجی تکی همان assign است.\n"
        "مثال: [assign, nSt, info] = assemblyline([3 2 4 2], "
        "[0 1 1 0; 0 0 0 1; 0 0 0 1; 0 0 0 0], 6)")
    return {"assemblyline": (assemblyline, help_text, (3, 3),
                              "جعبه‌ابزار مهندسی صنایع")}
