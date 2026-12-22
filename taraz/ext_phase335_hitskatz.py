"""Phase 335: HITS, Katz and harmonic centrality.

centrality (phase 192) covers degree/closeness/betweenness/
eigenvector/pagerank.  This phase adds the three standard directed
measures it lacks: HITS hub/authority scores (Kleinberg), Katz
centrality with attenuation alpha (solved exactly as a linear
system, with the spectral-radius condition checked), and harmonic
centrality, which stays meaningful on disconnected graphs where
closeness collapses.

A(i,j) ~= 0 is a directed edge i -> j with weight A(i,j).

[hub, auth, info] = hits(A)
x = katzCentrality(A, 'Alpha', 0.1, 'Beta', 1)
h = harmonicCentrality(A, 'Direction', 'out', 'Weighted', false)
"""
import heapq


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def adj(name, v):
        if H["text_of"](v) is not None:
            raise EvalError(f"{name}: ماتریس مجاورت باید عددی باشد، نه رشته")
        try:
            A = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ماتریس مجاورت باید عددی باشد") from None
        if not isinstance(A, np.ndarray) or A.ndim != 2 \
                or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise EvalError(f"{name}: ماتریس مجاورت باید مربعی و ناتهی باشد")
        if np.iscomplexobj(A):
            if np.any(A.imag != 0):
                raise EvalError(f"{name}: وزن‌ها باید حقیقی باشند")
            A = A.real
        A = np.asarray(A, dtype=float)
        if not np.all(np.isfinite(A)):
            raise EvalError(f"{name}: وزن‌های مجاورت باید متناهی باشند")
        if np.any(A < 0):
            raise EvalError(f"{name}: وزن منفی در مجاورت نمی‌شود")
        return A

    def opts(name, rest, allowed):
        return H["name_value"](name, list(rest), allowed)

    def flag(name, o, key, default=False):
        if key not in o:
            return default
        t = H["text_of"](o[key])
        if t is not None:
            if t.strip().lower() in ("true", "on", "yes"):
                return True
            if t.strip().lower() in ("false", "off", "no"):
                return False
            raise EvalError(f"{name}: {key} باید true یا false باشد")
        return H["scalar"](o[key]) != 0

    def hits(it, a):
        if len(a) != 1:
            raise EvalError("hits یک ورودی می‌خواهد: "
                            "[hub, auth, info] = hits(A)")
        A = adj("hits", a[0])
        n = len(A)
        if not A.any():
            raise EvalError("hits: گراف بی‌یال امتیاز هاب و مرجع ندارد")
        hub = np.ones(n) / np.sqrt(n)
        auth = np.ones(n) / np.sqrt(n)
        iters = 0
        for iters in range(1, 10001):
            auth_new = A.T @ hub
            hub_new = A @ auth_new
            na, nh = np.linalg.norm(auth_new), np.linalg.norm(hub_new)
            if na == 0 or nh == 0:
                raise EvalError("hits: گراف بی‌یال امتیاز ندارد")
            auth_new, hub_new = auth_new / na, hub_new / nh
            delta = max(np.linalg.norm(auth_new - auth),
                        np.linalg.norm(hub_new - hub))
            auth, hub = auth_new, hub_new
            if delta < 1e-14:
                break
        num = lambda x: np.array([[float(x)]])
        info = StructArray(["Iterations", "NumNodes", "NumEdges"],
                           [[{"Iterations": num(iters),
                              "NumNodes": num(n),
                              "NumEdges": num(np.count_nonzero(A))}]])
        return multi_out(it, [hub.reshape(-1, 1), auth.reshape(-1, 1),
                              info])

    def katz(it, a):
        if len(a) < 1:
            raise EvalError("katzCentrality: katzCentrality(A, 'Alpha', "
                            "0.1, 'Beta', 1)")
        A = adj("katzCentrality", a[0])
        o = opts("katzCentrality", a[1:], ["Alpha", "Beta"])
        alpha = float(H["scalar"](o["Alpha"])) if "Alpha" in o else 0.1
        beta = float(H["scalar"](o["Beta"])) if "Beta" in o else 1.0
        if not np.isfinite(alpha) or alpha <= 0:
            raise EvalError("katzCentrality: Alpha باید مثبت و متناهی باشد")
        if not np.isfinite(beta) or beta == 0:
            raise EvalError("katzCentrality: Beta باید ناصفر و متناهی باشد")
        n = len(A)
        rho = float(np.max(np.abs(np.linalg.eigvals(A)))) if n else 0.0
        if rho > 0 and alpha >= 1.0 / rho:
            raise EvalError(
                f"katzCentrality: Alpha باید کمتر از 1/rho باشد؛ "
                f"rho={rho:.6g} پس Alpha < {1.0 / rho:.6g}")
        # x = alpha * A' x + beta * 1  (importance flows along
        # in-edges, attenuated by alpha per hop).
        try:
            x = np.linalg.solve(np.eye(n) - alpha * A.T,
                                beta * np.ones(n))
        except np.linalg.LinAlgError:
            raise EvalError("katzCentrality: دستگاه تکین است؛ Alpha را "
                            "کوچک‌تر کن") from None
        return x.reshape(-1, 1)

    def harmonic(it, a):
        if len(a) < 1:
            raise EvalError("harmonicCentrality: harmonicCentrality(A, "
                            "'Direction', 'out')")
        A = adj("harmonicCentrality", a[0])
        o = opts("harmonicCentrality", a[1:], ["Direction", "Weighted"])
        direction = "out"
        if "Direction" in o:
            t = H["text_of"](o["Direction"])
            if t is None or t.strip().lower() not in ("out", "in"):
                raise EvalError("harmonicCentrality: Direction یکی از "
                                "'out' و 'in' است")
            direction = t.strip().lower()
        weighted = flag("harmonicCentrality", o, "Weighted", False)
        n = len(A)
        if n == 1:
            return np.zeros((1, 1))
        M = A if direction == "out" else A.T
        adjl = [[(j, M[i, j] if weighted else 1.0)
                 for j in range(n) if i != j and M[i, j] > 0]
                for i in range(n)]
        out = np.zeros(n)
        for s in range(n):
            dist = [float("inf")] * n
            dist[s] = 0.0
            pq = [(0.0, s)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u]:
                    continue
                for w, wt in adjl[u]:
                    if d + wt < dist[w]:
                        dist[w] = d + wt
                        heapq.heappush(pq, (dist[w], w))
            out[s] = sum(1.0 / dist[j] for j in range(n)
                         if j != s and np.isfinite(dist[j])
                         and dist[j] > 0) / (n - 1)
        return out.reshape(-1, 1)

    cat = "گراف و بهینه‌سازی"
    return {
        "hits": (
            hits,
            "[hub, auth, info] = hits(A)\n"
            "امتیاز هاب و مرجع HITS گراف جهت‌دار A (A(i,j) یال i به j): "
            "هاب خوب به مرجع‌های خوب اشاره می‌کند و برعکس؛ هر دو بردار "
            "با نرم L2 یک نرمال شده‌اند و تکرار تا همگرایی ادامه دارد.\n"
            "مثال: [hub, auth] = hits([0 1 1; 0 0 1; 0 0 0])",
            (-1, 3), cat),
        "katzCentrality": (
            katz,
            "x = katzCentrality(A, 'Alpha', 0.1, 'Beta', 1)\n"
            "مرکزیت کاتز گراف جهت‌دار A: x = Alpha*A'*x + Beta، یعنی "
            "اهمیت از یال‌های ورودی با تضعیف Alpha در هر گام می‌آید؛ "
            "دقیق با حل دستگاه خطی. شرط Alpha < 1/rho (شعاع طیفی A) "
            "بررسی می‌شود و نقضش خطاست.\n"
            "مثال: x = katzCentrality([0 1; 0 0], 'Alpha', 0.5)",
            (-1, 1), cat),
        "harmonicCentrality": (
            harmonic,
            "h = harmonicCentrality(A, 'Direction', 'out', 'Weighted', false)\n"
            "مرکزیت هارمونیک: میانگین وارون فاصله تا گره‌های دسترس‌پذیر "
            "(تقسیم بر n-1)؛ برخلاف نزدیکی در گراف ناهمبند هم معنا دارد. "
            "'out' فاصله‌های خروجی و 'in' ورودی است و 'Weighted' وزن "
            "یال را طول می‌گیرد وگرنه فاصله شمار گام است.\n"
            "مثال: h = harmonicCentrality([0 1 0; 0 0 1; 0 0 0])",
            (-1, 1), cat),
    }
