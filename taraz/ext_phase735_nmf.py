"""Phase 735: nmf (nonnegative matrix factorisation).

ANLS (exact active-set NNLS block solves; HALS for large
sizes) for the Frobenius objective
||V - W H||_F with W, H >= 0, started from the deterministic
NNDSVD initialisation (Boutsidis-Gallopoulos) so runs repeat
exactly.  Columns of W are normalised to unit norm at the end,
with the scale folded into H.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def nmf(it, a):
        if len(a) not in (2, 3):
            raise EvalError("nmf دو یا سه ورودی می‌خواهد: [W, H, info] = nmf(V, k, iters)")
        if text_of(a[0]) is not None:
            raise EvalError("nmf: V ماتریس عددی است، نه رشته")
        V = H["as_array"](a[0])
        if not isinstance(V, np.ndarray) or V.ndim != 2 or V.size == 0:
            raise EvalError("nmf: V ماتریس عددی ناتهی است")
        if np.iscomplexobj(V):
            if np.any(V.imag != 0):
                raise EvalError("nmf: V باید حقیقی باشد")
            V = V.real
        V = V.astype(float)
        if not np.all(np.isfinite(V)):
            raise EvalError("nmf: V باید متناهی باشد")
        if np.any(V < 0):
            raise EvalError("nmf: V باید نامنفی باشد")
        if max(V.shape) > 4000:
            raise EvalError("nmf: ابعاد V بیش از 4000 پشتیبانی نمی‌شود")
        kv = H["scalar"](a[1])
        if kv != int(kv) or kv < 1 or kv > min(V.shape):
            raise EvalError("nmf: k عدد صحیح میان 1 و کمینهٔ ابعاد V است")
        k = int(kv)
        iters = 500
        if len(a) == 3:
            iv = H["scalar"](a[2])
            if iv != int(iv) or iv < 1 or iv > 10000:
                raise EvalError("nmf: iters عدد صحیح میان 1 و 10000 است")
            iters = int(iv)
        m, n = V.shape
        # NNDSVD initialisation.
        U, s, Vt = np.linalg.svd(V, full_matrices=False)
        W = np.zeros((m, k))
        Hm = np.zeros((k, n))
        W[:, 0] = np.sqrt(s[0]) * np.abs(U[:, 0])
        Hm[0, :] = np.sqrt(s[0]) * np.abs(Vt[0, :])
        for j in range(1, k):
            u, v = U[:, j], Vt[j, :]
            up, un = np.maximum(u, 0), np.maximum(-u, 0)
            vp, vn = np.maximum(v, 0), np.maximum(-v, 0)
            if np.linalg.norm(up) * np.linalg.norm(vp) >= \
                    np.linalg.norm(un) * np.linalg.norm(vn):
                W[:, j] = np.sqrt(s[j]) * up
                Hm[j, :] = np.sqrt(s[j]) * vp
            else:
                W[:, j] = np.sqrt(s[j]) * un
                Hm[j, :] = np.sqrt(s[j]) * vn
        avg = float(np.mean(V)) if V.size else 0.0
        W[W == 0] = 0.01 * avg + 1e-12
        Hm[Hm == 0] = 0.01 * avg + 1e-12
        vn = max(np.linalg.norm(V), 1e-300)
        history = [float(np.linalg.norm(V - W @ Hm) / vn)]
        done = 0

        def nnls_gram(G, c):
            # Lawson-Hanson NNLS on normal equations: min x'Gx/2 - c'x.
            nn = len(c)
            x = np.zeros(nn)
            passive = np.zeros(nn, dtype=bool)
            w = c.copy()
            for _ in range(3 * nn + 3):
                if passive.all() or \
                        np.max(np.where(passive, -np.inf, w)) <= 1e-12:
                    break
                passive[int(np.argmax(
                    np.where(passive, -np.inf, w)))] = True
                while True:
                    sol = np.zeros(nn)
                    idx = np.nonzero(passive)[0]
                    sol[idx] = np.linalg.solve(
                        G[np.ix_(idx, idx)] + 1e-14 * np.eye(len(idx)),
                        c[idx])
                    if np.all(sol[idx] > 0):
                        x = sol
                        break
                    neg = passive & (sol <= 0)
                    alpha = np.min(x[neg] / (x[neg] - sol[neg]))
                    x = x + alpha * (sol - x)
                    passive[x <= 1e-14] = False
                    x[x <= 1e-14] = 0.0
                w = c - G @ x
            return x

        # ANLS (exact NNLS block solves) for moderate sizes, HALS
        # coordinate sweeps for large ones; same Frobenius objective.
        use_anls = k <= 64 and (m + n) <= 4000
        for done in range(1, iters + 1):
            if use_anls:
                G, C = W.T @ W, W.T @ V
                for j in range(n):
                    Hm[:, j] = nnls_gram(G, C[:, j])
                G, C = Hm @ Hm.T, Hm @ V.T
                for i in range(m):
                    W[i] = nnls_gram(G, C[:, i])
            else:
                for j in range(k):
                    denom = max(float(Hm[j] @ Hm[j]), 1e-300)
                    W[:, j] = np.maximum(
                        0.0, W[:, j] + (V - W @ Hm) @ Hm[j] / denom)
                    denom = max(float(W[:, j] @ W[:, j]), 1e-300)
                    Hm[j] = np.maximum(
                        0.0, Hm[j] + W[:, j] @ (V - W @ Hm) / denom)
            if done % 10 == 0 or done == iters:
                history.append(float(np.linalg.norm(V - W @ Hm) / vn))
                if history[-1] < 1e-12:
                    break
        scale = np.linalg.norm(W, axis=0)
        scale[scale == 0] = 1.0
        W = W / scale
        Hm = Hm * scale[:, None]
        rel = float(np.linalg.norm(V - W @ Hm) / vn)
        fields = ["relError", "iterations", "errorHistory", "sparsityW"]
        row = {
            "relError": num(rel),
            "iterations": num(done),
            "errorHistory": np.array([history]),
            "sparsityW": num(float(np.mean(W < 1e-10))),
        }
        return multi_out(it, [W, Hm, StructArray(fields, [[row]])])

    return {"nmf": (
        nmf,
        "[W, H, info] = nmf(V, k, iters)\n"
        "تجزیهٔ نامنفی ماتریس: V نامنفی به W و H نامنفی با رتبهٔ درونی k "
        "شکسته می‌شود؛ کمترین مربعات متناوب نامنفی ANLS با حل دقیق NNLS مجموعه‌فعال برای نرم فروبنیوس با "
        "آغاز قطعی NNDSVD، پس اجرا تکرارپذیر است. ستون‌های W در پایان "
        "نرم واحد دارند و مقیاسشان در H نشسته است. info خطای نسبی و "
        "تاریخچهٔ آن را دارد.\n"
        "مثال: V = [3 1 0; 0 2 2; 1 0 3; 2 2 0]; "
        "[W, H, info] = nmf(V, 2, 300)",
        (-1, 3), "پردازش سیگنال و تصویر")}
