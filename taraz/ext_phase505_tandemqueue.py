"""Phase 505: two-node tandem queue with blocking (tandemqueue).

Manufacturing blocking: a customer finished at node 1 whose node-2
buffer (capacity K2, including service) is full stays on server 1,
blocking it.  Node 1 has capacity K1 (infinite by default, truncated
adaptively).  The saturated throughput of the blocked pair is
computed first, so an unstable infinite-buffer input is rejected
with the true capacity rather than a divergent truncation.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _scalar(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"tandemqueue: {what} باید عددی باشد")
        a = np.asarray(a)
        if a.size != 1 or np.iscomplexobj(a):
            raise EvalError(f"tandemqueue: {what} باید اسکالر حقیقی باشد")
        return float(a.ravel()[0])

    def _solve(states, transitions):
        from scipy import sparse
        from scipy.sparse.linalg import spsolve
        index = {s: i for i, s in enumerate(states)}
        rows, cols, vals = [], [], []
        for src, dst, rate in transitions:
            i, j = index[src], index[dst]
            rows.extend((i, i))
            cols.extend((j, i))
            vals.extend((rate, -rate))
        m = len(states)
        q = sparse.coo_matrix((vals, (rows, cols)), shape=(m, m)).tocsc()
        a_mat = q.T.tolil()
        a_mat[-1, :] = np.ones(m)
        rhs = np.zeros(m)
        rhs[-1] = 1.0
        pi = spsolve(a_mat.tocsc(), rhs)
        if not np.all(np.isfinite(pi)):
            raise EvalError("tandemqueue: حل توزیع پایا ناموفق بود")
        pi = np.maximum(np.asarray(pi, dtype=float), 0.0)
        return pi / pi.sum()

    def _capacity(mu1, mu2, k2):
        # Saturated chain: server 1 always holds a customer.
        states = [(n2, 0) for n2 in range(k2 + 1)] + [(k2, 1)]
        tr = []
        for n2, blocked in states:
            if not blocked:
                if n2 < k2:
                    tr.append(((n2, 0), (n2 + 1, 0), mu1))
                else:
                    tr.append(((n2, 0), (k2, 1), mu1))
            if n2 > 0:
                if blocked:
                    tr.append(((k2, 1), (k2, 0), mu2))
                else:
                    tr.append(((n2, 0), (n2 - 1, 0), mu2))
        pi = _solve(states, tr)
        return float(mu2 * sum(p for (n2, _), p in zip(states, pi)
                               if n2 > 0))

    def tandemqueue(it, a):
        if len(a) not in (4, 5):
            raise EvalError(
                "tandemqueue چهار یا پنج ورودی می‌خواهد: "
                "[p1, p2, summary] = tandemqueue(lambda, mu1, mu2, K2, K1)")
        lam = _scalar(a[0], "lambda (نرخ ورود)")
        mu1 = _scalar(a[1], "mu1 (نرخ خدمت گره یک)")
        mu2 = _scalar(a[2], "mu2 (نرخ خدمت گره دو)")
        k2_real = _scalar(a[3], "K2 (گنجایش گره دو)")
        for name, v in (("lambda", lam), ("mu1", mu1), ("mu2", mu2)):
            if not (math.isfinite(v) and v > 0):
                raise EvalError(
                    f"tandemqueue: {name} باید مثبت و متناهی باشد")
        if k2_real != round(k2_real) or not 1 <= k2_real <= 1000:
            raise EvalError(
                "tandemqueue: K2 عدد صحیح میان 1 و 1000 است")
        k2 = int(k2_real)
        k1 = math.inf
        if len(a) == 5:
            k1_real = _scalar(a[4], "K1 (گنجایش گره یک)")
            if math.isfinite(k1_real):
                if k1_real != round(k1_real) \
                        or not 1 <= k1_real <= 100000:
                    raise EvalError(
                        "tandemqueue: K1 عدد صحیح میان 1 و 100000 یا "
                        "Inf است")
                k1 = int(k1_real)
        capacity = _capacity(mu1, mu2, k2)
        if k1 == math.inf and lam >= capacity:
            raise EvalError(
                "tandemqueue: صف گره یک ناپایدار است؛ lambda از توان "
                "عملیاتی اشباع زوج مسدودشونده کمتر باید باشد")
        n1_max = int(k1) if k1 != math.inf else max(
            40, int(math.ceil(30.0 / max(1e-9, 1.0 - lam / capacity))))
        while True:
            states = [(n1, n2, b)
                      for n1 in range(n1_max + 1)
                      for n2 in range(k2 + 1)
                      for b in (0, 1)
                      if b == 0 or (n2 == k2 and n1 >= 1)]
            if len(states) > 80000:
                raise EvalError(
                    "tandemqueue: فضای حالت از 80000 بزرگ‌تر شد")
            tr = []
            for n1, n2, blocked in states:
                if n1 < n1_max:
                    tr.append(((n1, n2, blocked),
                               (n1 + 1, n2, blocked), lam))
                if n1 > 0 and not blocked:
                    if n2 < k2:
                        tr.append(((n1, n2, 0), (n1 - 1, n2 + 1, 0), mu1))
                    else:
                        tr.append(((n1, n2, 0), (n1, n2, 1), mu1))
                if n2 > 0:
                    if blocked:
                        tr.append(((n1, n2, 1), (n1 - 1, n2, 0), mu2))
                    else:
                        tr.append(((n1, n2, 0), (n1, n2 - 1, 0), mu2))
            pi = _solve(states, tr)
            if k1 != math.inf:
                break
            boundary = float(sum(p for (n1, _, _), p in zip(states, pi)
                                 if n1 >= n1_max - 2))
            if boundary < 1e-12:
                break
            n1_max *= 2
        p1 = np.zeros(n1_max + 1)
        p2 = np.zeros(k2 + 1)
        mean1 = mean2 = prob_blocked = busy1 = busy2 = 0.0
        for (n1, n2, blocked), p in zip(states, pi):
            p1[n1] += p
            p2[n2] += p
            mean1 += n1 * p
            mean2 += n2 * p
            prob_blocked += blocked * p
            busy1 += p if (n1 > 0 and not blocked) else 0.0
            busy2 += p if n2 > 0 else 0.0
        loss = float(p1[-1]) if k1 != math.inf else 0.0
        throughput = lam * (1.0 - loss)
        fields = ["L1", "L2", "L", "W1", "W2", "W", "throughput",
                  "probBlocked", "lossProb", "util1", "util2",
                  "capacity"]
        vals = [mean1, mean2, mean1 + mean2, mean1 / throughput,
                mean2 / throughput, (mean1 + mean2) / throughput,
                throughput, prob_blocked, loss, busy1, busy2, capacity]
        summary = H["StructArray"](
            fields, [[{f: np.array([[v]]) for f, v in zip(fields, vals)}]])
        return H["multi_out"](it, [p1.reshape(1, -1), p2.reshape(1, -1),
                                   summary])

    help_text = (
        "[p1, p2, summary] = tandemqueue(lambda, mu1, mu2, K2, K1)\n"
        "صف سری دونودی با انسداد ساخت: مشتری تمام‌شده در گره یک اگر "
        "گنجایش K2 گره دو (شامل در خدمت) پر باشد روی خدمت‌دهندهٔ یک "
        "می‌ماند و آن را مسدود می‌کند. K1 گنجایش گره یک است و حذف آن "
        "یا Inf یعنی صف نامتناهی با برش تطبیقی؛ پایداری با توان "
        "عملیاتی اشباع زوج مسدودشونده سنجیده می‌شود، نه فقط "
        "min(mu1,mu2). p1 و p2 توزیع حاشیه‌ای شمار هر گره و summary "
        "میانگین شمار و زمان ماندن هر گره و کل، توان عملیاتی، احتمال "
        "مسدودبودن خدمت‌دهندهٔ یک، احتمال از دست رفتن ورود (با K1 "
        "متناهی)، بهره‌برداری‌ها و capacity اشباع را دارد.\n"
        "مثال: [p1, p2, s] = tandemqueue(0.8, 1.2, 1, 3)")
    return {"tandemqueue": (tandemqueue, help_text, (-1, 3),
                            "جعبه‌ابزار مهندسی صنایع")}
