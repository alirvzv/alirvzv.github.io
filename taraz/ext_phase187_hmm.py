"""Phase 187: hidden Markov models (hmmviterbi, hmmdecode, hmmtrain).

Discrete-emission HMM: trans(i,j) = P(state j | state i),
emis(i,k) = P(symbol k | state i), sequences hold integer symbols
1..size(emis,2). The initial state distribution is uniform (documented
choice, as in MATLAB's hmm* family which takes no pi argument).

states = hmmviterbi(seq, trans, emis)      most likely state path (log DP)
[pstates, loglik] = hmmdecode(seq, trans, emis)
    posterior state probabilities (scaled forward-backward), log P(seq)
[trans, emis, loglik] = hmmtrain(seq, trans0, emis0, ...)
    Baum-Welch EM from the given start; seq may be one sequence or a
    cell array of sequences. Options: 'Maxiterations' (default 100),
    'Tolerance' (default 1e-6, relative loglik change).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد")
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: درایهٔ نامتناهی پذیرفته نیست")
        return a

    def stochastic(name, v, what, cols=None):
        M = mat(name, v)
        if cols is not None and M.shape[1] != cols:
            raise EvalError(f"{name}: {what} باید {cols} ستون داشته باشد")
        if np.any(M < -1e-12):
            raise EvalError(f"{name}: {what} درایهٔ منفی دارد")
        M = np.maximum(M, 0)
        rs = M.sum(axis=1)
        if np.any(np.abs(rs - 1) > 1e-6):
            raise EvalError(f"{name}: سطرهای {what} باید جمع 1 داشته باشند")
        return M / rs[:, None]

    def model(name, a, i0=1):
        trans = stochastic(name, a[i0], "trans")
        if trans.shape[0] != trans.shape[1]:
            raise EvalError(f"{name}: trans مربعی است")
        emis = stochastic(name, a[i0 + 1], "emis")
        if emis.shape[0] != trans.shape[0]:
            raise EvalError(f"{name}: emis و trans شمار حالت یکسان "
                            "می‌خواهند")
        return trans, emis

    def sequence(name, v, nsym):
        s = mat(name, v)
        if min(s.shape) != 1:
            raise EvalError(f"{name}: دنباله بردار نمادهاست")
        s = s.ravel()
        if np.any(s != np.round(s)) or np.any(s < 1) or np.any(s > nsym):
            raise EvalError(f"{name}: نمادها عدد صحیح میان 1 و {nsym} اند")
        return s.astype(int) - 1

    def sequences(name, v, nsym):
        if isinstance(v, CellArray):
            seqs = [sequence(name, c, nsym) for c in v.flat_column_major()]
            if not seqs:
                raise EvalError(f"{name}: سلول دنباله‌ها خالی است")
            return seqs
        return [sequence(name, v, nsym)]

    def forward(seq, trans, emis):
        """Scaled forward pass; returns alpha (T x N), scale, loglik."""
        T, N = len(seq), trans.shape[0]
        alpha = np.empty((T, N))
        scale = np.empty(T)
        alpha[0] = emis[:, seq[0]] / N
        scale[0] = alpha[0].sum()
        if scale[0] == 0:
            return alpha, scale, -np.inf
        alpha[0] /= scale[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ trans) * emis[:, seq[t]]
            scale[t] = alpha[t].sum()
            if scale[t] == 0:
                return alpha, scale, -np.inf
            alpha[t] /= scale[t]
        return alpha, scale, float(np.sum(np.log(scale)))

    def backward(seq, trans, emis, scale):
        T, N = len(seq), trans.shape[0]
        beta = np.empty((T, N))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = trans @ (emis[:, seq[t + 1]] * beta[t + 1])
            beta[t] /= scale[t + 1]
        return beta

    # ------------------------------------------------------- viterbi
    def hmmviterbi(it, a):
        if len(a) != 3:
            raise EvalError("hmmviterbi سه ورودی می‌خواهد: states = "
                            "hmmviterbi(seq, trans, emis)")
        trans, emis = model("hmmviterbi", a)
        seq = sequence("hmmviterbi", a[0], emis.shape[1])
        T, N = len(seq), trans.shape[0]
        with np.errstate(divide="ignore"):
            logA = np.log(trans)
            logB = np.log(emis)
        delta = -np.log(N) + logB[:, seq[0]]
        psi = np.zeros((T, N), dtype=int)
        for t in range(1, T):
            cand = delta[:, None] + logA        # cand[i, j]
            psi[t] = np.argmax(cand, axis=0)
            delta = cand[psi[t], np.arange(N)] + logB[:, seq[t]]
        if not np.any(np.isfinite(delta)):
            raise EvalError("hmmviterbi: دنباله زیر این مدل احتمال صفر "
                            "دارد")
        states = np.empty(T, dtype=int)
        states[-1] = int(np.argmax(delta))
        for t in range(T - 2, -1, -1):
            states[t] = psi[t + 1, states[t + 1]]
        return (states + 1).reshape(1, -1).astype(float)

    # -------------------------------------------------------- decode
    def hmmdecode(it, a):
        if len(a) != 3:
            raise EvalError("hmmdecode سه ورودی می‌خواهد: [pstates, "
                            "loglik] = hmmdecode(seq, trans, emis)")
        trans, emis = model("hmmdecode", a)
        seq = sequence("hmmdecode", a[0], emis.shape[1])
        alpha, scale, loglik = forward(seq, trans, emis)
        if not np.isfinite(loglik):
            raise EvalError("hmmdecode: دنباله زیر این مدل احتمال صفر دارد")
        beta = backward(seq, trans, emis, scale)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        return multi_out(it, [gamma.T, np.array([[loglik]])])

    # --------------------------------------------------------- train
    def hmmtrain(it, a):
        if len(a) < 3:
            raise EvalError("hmmtrain سه ورودی می‌خواهد: [trans, emis, "
                            "loglik] = hmmtrain(seq, trans0, emis0)")
        trans, emis = model("hmmtrain", a)
        N, M = emis.shape
        seqs = sequences("hmmtrain", a[0], M)
        opts = H["name_value"]("hmmtrain", list(a[3:]),
                               ["Maxiterations", "Tolerance"])
        maxiter = int(H["scalar"](opts["Maxiterations"])) \
            if "Maxiterations" in opts else 100
        tol = float(H["scalar"](opts["Tolerance"])) \
            if "Tolerance" in opts else 1e-6
        if maxiter < 1 or tol <= 0:
            raise EvalError("hmmtrain: Maxiterations و Tolerance مثبت‌اند")

        def e_step(trans, emis):
            trans_num = np.zeros_like(trans)
            emis_num = np.zeros_like(emis)
            gamma_sum = np.zeros(N)
            loglik = 0.0
            for seq in seqs:
                alpha, scale, ll = forward(seq, trans, emis)
                if not np.isfinite(ll):
                    raise EvalError("hmmtrain: دنباله زیر مدل آغازین "
                                    "احتمال صفر دارد؛ trans0 و emis0 "
                                    "بدون صفر بده")
                loglik += ll
                beta = backward(seq, trans, emis, scale)
                gamma = alpha * beta
                gamma /= gamma.sum(axis=1, keepdims=True)
                gamma_sum += gamma.sum(axis=0)
                for k in range(M):
                    emis_num[:, k] += gamma[seq == k].sum(axis=0)
                for t in range(len(seq) - 1):
                    xi = (alpha[t][:, None] * trans
                          * (emis[:, seq[t + 1]] * beta[t + 1])[None, :])
                    xi /= xi.sum()
                    trans_num += xi
            return trans_num, emis_num, gamma_sum, loglik

        prev_ll = -np.inf
        loglik = -np.inf
        for _ in range(maxiter):
            trans_num, emis_num, gamma_sum, loglik = e_step(trans, emis)
            if abs(loglik - prev_ll) <= tol * (1 + abs(loglik)):
                break
            prev_ll = loglik
            # M step; a state never visited keeps its old row
            for i in range(N):
                if trans_num[i].sum() > 0:
                    trans[i] = trans_num[i] / trans_num[i].sum()
                if emis_num[i].sum() > 0:
                    emis[i] = emis_num[i] / emis_num[i].sum()
        else:
            _, _, _, loglik = e_step(trans, emis)
        return multi_out(it, [trans, emis, np.array([[loglik]])])

    cat = "آمار و احتمال"
    return {
        "hmmviterbi": (hmmviterbi,
                       "states = hmmviterbi(seq, trans, emis)\n"
                       "محتمل‌ترین مسیر حالت‌های پنهان برای دنبالهٔ نمادهای "
                       "seq زیر مدل مارکوف پنهان با ماتریس گذار trans و "
                       "ماتریس گسیل emis (توزیع آغازین یکنواخت).\n"
                       "مثال: states = hmmviterbi([1 1 2 2], [0.9 0.1; 0.1 0.9], [0.9 0.1; 0.1 0.9])",
                       (3, 1), cat),
        "hmmdecode": (hmmdecode,
                      "[pstates, loglik] = hmmdecode(seq, trans, emis)\n"
                      "احتمال پسین هر حالت در هر گام (pstates، ستون‌ها گام‌ها) "
                      "و لگاریتم درست‌نمایی دنباله، با الگوریتم پیش‌رو-پس‌رو "
                      "مقیاس‌شده.\n"
                      "مثال: [pstates, loglik] = hmmdecode([1 1 2 2], [0.9 0.1; 0.1 0.9], [0.9 0.1; 0.1 0.9])",
                      (3, 2), cat),
        "hmmtrain": (hmmtrain,
                     "[trans, emis, loglik] = hmmtrain(seq, trans0, emis0)\n"
                     "برآورد مدل مارکوف پنهان با الگوریتم باوم-ولش (EM) از "
                     "نقطهٔ آغاز trans0 و emis0؛ seq یک دنباله یا سلولی از "
                     "دنباله‌هاست و گزینه‌های 'Maxiterations' و 'Tolerance' "
                     "پذیرفته می‌شوند.\n"
                     "مثال: [trans, emis] = hmmtrain([1 1 1 2 2 2 1 1 2 2 1 2], [0.8 0.2; 0.2 0.8], [0.7 0.3; 0.3 0.7])",
                     (7, 3), cat),
    }
