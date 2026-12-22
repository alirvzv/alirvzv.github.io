"""Phase 733: dictionarylearn (K-SVD dictionary learning).

Alternates OMP sparse coding of the training signals (columns of Y)
with rank-1 SVD updates of each atom on the signals that use it
(Aharon-Elad-Bruckstein K-SVD).  Initial atoms are the training
columns of largest norm, spread evenly, so the run is deterministic.
Unused atoms are replaced by the worst-reconstructed signal.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def mat(name, v):
        if text_of(v) is not None:
            raise EvalError(f"dictionarylearn: {name} ماتریس عددی است، نه رشته")
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"dictionarylearn: {name} ماتریس عددی ناتهی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                raise EvalError(f"dictionarylearn: {name} باید حقیقی باشد")
            a = a.real
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"dictionarylearn: {name} باید متناهی باشد")
        return a

    def omp_all(Y, D, k):
        Dn = D / np.linalg.norm(D, axis=0)
        X = np.zeros((D.shape[1], Y.shape[1]))
        for j in range(Y.shape[1]):
            y = Y[:, j]
            support, resid, coef = [], y.copy(), np.zeros(0)
            for _ in range(k):
                corr = np.abs(Dn.T @ resid)
                corr[support] = -1.0
                support.append(int(np.argmax(corr)))
                coef, *_ = np.linalg.lstsq(D[:, support], y, rcond=None)
                resid = y - D[:, support] @ coef
                if np.linalg.norm(resid) <= 1e-12 * max(np.linalg.norm(y), 1.0):
                    break
            X[support, j] = coef
        return X

    def dictionarylearn(it, a):
        if len(a) not in (3, 4):
            raise EvalError("dictionarylearn سه یا چهار ورودی می‌خواهد: "
                            "[D, X, info] = dictionarylearn(Y, nAtoms, k, iters)")
        Y = mat("Y", a[0])
        if Y.shape[1] < 2 or max(Y.shape) > 2000:
            raise EvalError("dictionarylearn: Y دست‌کم دو ستون آموزشی و ابعاد حداکثر 2000 می‌خواهد")
        na = H["scalar"](a[1])
        if na != int(na) or na < 1 or na > Y.shape[1]:
            raise EvalError("dictionarylearn: nAtoms عدد صحیح میان 1 و شمار ستون‌های Y است")
        kv = H["scalar"](a[2])
        if kv != int(kv) or kv < 1 or kv > min(Y.shape[0], int(na)):
            raise EvalError("dictionarylearn: k عدد صحیح میان 1 و کمینهٔ بعد سیگنال و nAtoms است")
        iters = 30
        if len(a) == 4:
            iv = H["scalar"](a[3])
            if iv != int(iv) or iv < 1 or iv > 500:
                raise EvalError("dictionarylearn: iters عدد صحیح میان 1 و 500 است")
            iters = int(iv)
        n_atoms, k = int(na), int(kv)
        if np.all(Y == 0):
            raise EvalError("dictionarylearn: Y همه صفر است")
        yn = max(np.linalg.norm(Y), 1e-300)

        def run_once(seed):
            rng = np.random.default_rng(seed)
            pick = rng.choice(Y.shape[1], n_atoms, replace=False)
            D = Y[:, pick].astype(float)
            nrm = np.linalg.norm(D, axis=0)
            nrm[nrm == 0] = 1.0
            D = D / nrm
            X = omp_all(Y, D, k)
            history = [float(np.linalg.norm(Y - D @ X) / yn)]
            for _ in range(iters):
                for atom in range(n_atoms):
                    users = np.nonzero(X[atom])[0]
                    if len(users) == 0:
                        worst = int(np.argmax(
                            np.linalg.norm(Y - D @ X, axis=0)))
                        v = Y[:, worst] - D @ X[:, worst]
                        nv = np.linalg.norm(v)
                        if nv > 0:
                            D[:, atom] = v / nv
                        continue
                    E = Y[:, users] - D @ X[:, users] \
                        + np.outer(D[:, atom], X[atom, users])
                    U, sv, Vt = np.linalg.svd(E, full_matrices=False)
                    D[:, atom] = U[:, 0]
                    X[atom, users] = sv[0] * Vt[0]
                X = omp_all(Y, D, k)
                history.append(float(np.linalg.norm(Y - D @ X) / yn))
                if history[-1] < 1e-10:
                    break
            return D, X, history

        # K-SVD has local minima; deterministic multi-restart with
        # fixed seeds, keeping the best final error, is far more
        # reliable than any single start.  Restart count shrinks
        # for large problems to bound the work.
        work = Y.size * n_atoms * iters
        restarts = 5 if work <= 5e7 else (3 if work <= 2e8 else 1)
        best = None
        for seed in range(restarts):
            D, X, history = run_once(seed)
            if best is None or history[-1] < best[2][-1]:
                best = (D, X, history)
            if best[2][-1] < 1e-10:
                break
        D, X, history = best
        fields = ["errorHistory", "relError", "iterations", "atomNorms",
                  "restarts"]
        row = {
            "errorHistory": np.array([history]),
            "relError": num(history[-1]),
            "iterations": num(len(history) - 1),
            "atomNorms": np.linalg.norm(D, axis=0).reshape(1, -1),
            "restarts": num(restarts),
        }
        return multi_out(it, [D, X, StructArray(fields, [[row]])])

    return {"dictionarylearn": (
        dictionarylearn,
        "[D, X, info] = dictionarylearn(Y, nAtoms, k, iters)\n"
        "یادگیری فرهنگ K-SVD: سیگنال‌های آموزشی ستون‌های Y‌اند؛ به‌تناوب "
        "کدگذاری تنک OMP با تنکی k و به‌روزرسانی رتبه‌یک SVD هر اتم روی "
        "سیگنال‌های کاربرش انجام می‌شود. آغاز چندگانهٔ قطعی با بذر ثابت و نگه‌داشتن بهترین خطای پایانی است "
        "و اتم بی‌کاربرد با بدبازسازی‌ترین سیگنال جایگزین می‌شود. "
        "info تاریخچهٔ خطای نسبی را دارد.\n"
        "مثال: t = (0:31)/32; Y = sin(2*pi*(1:8)'*t); "
        "[D, X, info] = dictionarylearn(Y, 4, 2, 10)",
        (-1, 3), "پردازش سیگنال و تصویر")}
