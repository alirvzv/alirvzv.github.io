"""Phase 700: matrixfactor -- biased ALS matrix factorisation.

[P, Q, info] = matrixfactor(R, rank, 'Lambda', lam, ...
    'Iterations', n, 'Seed', k)
Factorises the user x item rating matrix R (0 or NaN = missing) as
mu + bu + bi + P*Q' with alternating least squares: each user factor
and bias is solved exactly given the item side and vice versa, with
ridge regularisation Lambda.  Initialisation is the truncated SVD of
the mean-filled matrix plus a small seeded jitter, so convergence is
fast and deterministic.  info carries the completed prediction
matrix, the training RMSE per iteration, and mu / bu / bi.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrixfactor(it, a):
        if len(a) < 2:
            raise EvalError("matrixfactor دو ورودی می‌خواهد: "
                            "[P, Q, info] = matrixfactor(R, 2)")
        R = np.asarray(H["as_array"](a[0]), dtype=float)
        if R.ndim != 2 or R.size == 0 or np.any(np.isinf(R)):
            raise EvalError("matrixfactor: R ماتریس امتیاز است "
                            "(0 یا NaN یعنی گمشده)")
        users, items = R.shape
        rf = float(H["scalar"](a[1]))
        if rf != int(rf) or not 1 <= rf <= min(users, items):
            raise EvalError("matrixfactor: rank عدد صحیح میان 1 و "
                            "کمینهٔ ابعاد R است")
        rank = int(rf)
        opts = H["name_value"]("matrixfactor", a[2:], [
            "Lambda", "Iterations", "Seed"])
        lam = float(H["scalar"](opts["Lambda"])) if "Lambda" in opts \
            else 0.1
        iterations = int(float(H["scalar"](opts["Iterations"]))) \
            if "Iterations" in opts else 50
        seed = int(float(H["scalar"](opts["Seed"]))) \
            if "Seed" in opts else 0
        if lam < 0 or not 1 <= iterations <= 10000 or seed < 0:
            raise EvalError("matrixfactor: گزینه‌ای بیرون دامنه است")

        observed = ~np.isnan(R) & (R != 0)
        if not observed.any():
            raise EvalError("matrixfactor: هیچ امتیازی در R نیست")
        mu = float(R[observed].mean())
        rng = np.random.default_rng(seed)
        filled = np.where(observed, R - mu, 0.0)
        U, S, Vt = np.linalg.svd(filled, full_matrices=False)
        root = np.sqrt(np.maximum(S[:rank], 0))
        P = U[:, :rank] * root + rng.normal(0, 1e-3, (users, rank))
        Q = Vt[:rank].T * root + rng.normal(0, 1e-3, (items, rank))
        bu = np.zeros(users)
        bi = np.zeros(items)
        user_items = [np.where(observed[u])[0] for u in range(users)]
        item_users = [np.where(observed[:, i])[0]
                      for i in range(items)]
        rmse_curve = np.zeros(iterations)
        for itn in range(iterations):
            for u in range(users):
                idx = user_items[u]
                if len(idx) == 0:
                    continue
                A = np.column_stack([Q[idx], np.ones(len(idx))])
                target = R[u, idx] - mu - bi[idx]
                sol = np.linalg.solve(
                    A.T @ A + lam * np.eye(rank + 1), A.T @ target)
                P[u], bu[u] = sol[:rank], sol[rank]
            for i in range(items):
                idx = item_users[i]
                if len(idx) == 0:
                    continue
                A = np.column_stack([P[idx], np.ones(len(idx))])
                target = R[idx, i] - mu - bu[idx]
                sol = np.linalg.solve(
                    A.T @ A + lam * np.eye(rank + 1), A.T @ target)
                Q[i], bi[i] = sol[:rank], sol[rank]
            pred = mu + bu[:, None] + bi[None, :] + P @ Q.T
            rmse_curve[itn] = np.sqrt(
                np.mean((pred[observed] - R[observed]) ** 2))
        pred = mu + bu[:, None] + bi[None, :] + P @ Q.T
        fields = ["pred", "rmse", "rmseCurve", "mu", "userBias",
                  "itemBias", "rank", "iterations"]
        row = {"pred": pred, "rmse": num(rmse_curve[-1]),
               "rmseCurve": rmse_curve.reshape(1, -1), "mu": num(mu),
               "userBias": bu.reshape(-1, 1),
               "itemBias": bi.reshape(1, -1), "rank": num(rank),
               "iterations": num(iterations)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [P, Q, info])

    return {"matrixfactor": (
        matrixfactor,
        "[P, Q, info] = matrixfactor(R, rank, 'Lambda', 0.1)\n"
        "تجزیهٔ ماتریس امتیاز با کمترین مربعات متناوب و بایاس: "
        "R تقریب mu+bu+bi+P*Q' می‌شود (0 یا NaN گمشده است)؛ هر سو "
        "با سوی دیگر ثابت دقیق و با منظم‌سازی ریج حل می‌شود و آغاز از "
        "SVD بریدهٔ ماتریس میانگین‌پر است. info ماتریس پیش‌بینی کامل، "
        "RMSE آموزش در هر تکرار و بایاس‌ها را دارد. بذر ثابت، نتیجهٔ "
        "قطعی می‌دهد.\n"
        "مثال: R = [5 3 0; 4 0 2; 1 1 5]; [P, Q, info] = "
        "matrixfactor(R, 2, 'Seed', 1)",
        (-1, 3), "یادگیری ماشین")}
