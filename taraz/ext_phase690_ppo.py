"""Phase 690: ppo -- proximal policy optimization with GAE.

[probs, V, info] = ppo(nStates, 'Iterations', n, 'BatchSteps', b, ...
    'Epochs', e, 'Clip', c, 'Gamma', g, 'Lambda', lam, ...
    'ActorRate', a, 'CriticRate', b2, 'Entropy', ent, 'Seed', k)
Chain world as in dqn: last cell is the goal (+1, terminal), each
step costs 0.01, actions 1=left, 2=right.  Each iteration collects
BatchSteps on-policy steps, forms generalized advantage estimates
(GAE-lambda), normalizes them, then runs Epochs passes of the
clipped surrogate objective min(r*A, clip(r,1-c,1+c)*A) plus a value
MSE and an entropy bonus, all with exact gradients through the
softmax preference table and value table.  info carries the mean
clip fraction and approximate KL of the last iteration.
Deterministic for a fixed Seed.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def ppo(it, a):
        if not a:
            raise EvalError("ppo شمار حالت می‌خواهد: [p, V] = ppo(6)")
        nf = float(H["scalar"](a[0]))
        if nf != int(nf) or not 2 <= nf <= 500:
            raise EvalError("ppo: nStates عدد صحیح میان 2 و 500 است")
        n = int(nf)
        opts = H["name_value"]("ppo", a[1:], [
            "Iterations", "BatchSteps", "Epochs", "Clip", "Gamma",
            "Lambda", "ActorRate", "CriticRate", "Entropy", "Seed"])

        def opt(name, default):
            return float(H["scalar"](opts[name])) if name in opts \
                else default

        iters = int(opt("Iterations", 60))
        batch = int(opt("BatchSteps", 256))
        epochs = int(opt("Epochs", 8))
        clip = opt("Clip", 0.2)
        gamma = opt("Gamma", 0.95)
        lam = opt("Lambda", 0.95)
        alpha = opt("ActorRate", 0.1)
        beta = opt("CriticRate", 0.05)
        ent_c = opt("Entropy", 0.01)
        seed = int(opt("Seed", 0))
        if not 1 <= iters <= 10000 or not 8 <= batch <= 100000 \
                or not 1 <= epochs <= 100:
            raise EvalError("ppo: Iterations و BatchSteps و Epochs "
                            "بیرون دامنه‌اند")
        if not 0 < clip < 1 or not 0 <= gamma < 1 \
                or not 0 <= lam <= 1 or not 0 < alpha <= 10 \
                or not 0 < beta <= 10 or ent_c < 0 or seed < 0:
            raise EvalError("ppo: گزینه‌ای بیرون دامنه است")

        rng = np.random.default_rng(seed)
        theta = np.zeros((n, 2))
        V = np.zeros(n)

        def probs_of(s):
            z = theta[s] - theta[s].max()
            e = np.exp(z)
            return e / e.sum()

        ep_returns = []
        clip_frac = 0.0
        approx_kl = 0.0
        for _ in range(iters):
            S, A, R, D, LP = [], [], [], [], []
            s = int(rng.integers(n - 1))
            ep_ret, disc, steps = 0.0, 1.0, 0
            while len(S) < batch:
                p = probs_of(s)
                act = int(rng.random() >= p[0])
                ns = min(n - 1, max(0, s + (1 if act else -1)))
                done = ns == n - 1
                rew = 1.0 if done else -0.01
                S.append(s); A.append(act); R.append(rew)
                D.append(done); LP.append(np.log(max(p[act], 1e-12)))
                ep_ret += disc * rew
                disc *= gamma
                steps += 1
                s = ns
                if done or steps >= 10 * n:
                    ep_returns.append(ep_ret)
                    s = int(rng.integers(n - 1))
                    ep_ret, disc, steps = 0.0, 1.0, 0
            S = np.array(S); A = np.array(A); R = np.array(R)
            D = np.array(D, dtype=float); LP = np.array(LP)
            # GAE backwards; bootstrap with V of the successor state
            # (the chain successor is known in closed form).
            adv = np.zeros(batch)
            gae = 0.0
            for t in range(batch - 1, -1, -1):
                ns = min(n - 1, max(0, S[t] + (1 if A[t] else -1)))
                delta = R[t] + gamma * (1 - D[t]) * V[ns] - V[S[t]]
                gae = delta + gamma * lam * (1 - D[t]) * gae
                adv[t] = gae
            ret = adv + V[S]
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
            for _ep in range(epochs):
                gtheta = np.zeros_like(theta)
                gV = np.zeros(n)
                clipped = 0
                log_ratios = []
                for t in range(batch):
                    p = probs_of(S[t])
                    logp = np.log(max(p[A[t]], 1e-12))
                    ratio = np.exp(logp - LP[t])
                    log_ratios.append(logp - LP[t])
                    if (adv_n[t] > 0 and ratio > 1 + clip) or \
                            (adv_n[t] < 0 and ratio < 1 - clip):
                        clipped += 1
                    else:
                        grad = -p
                        grad[A[t]] += 1.0
                        gtheta[S[t]] += ratio * adv_n[t] * grad
                    if ent_c > 0:
                        ent = -np.sum(p * np.log(np.maximum(p, 1e-12)))
                        gtheta[S[t]] += ent_c * (
                            -p * (np.log(np.maximum(p, 1e-12)) + ent))
                    gV[S[t]] += 2.0 * (V[S[t]] - ret[t])
                theta += alpha * gtheta / batch
                V -= beta * gV / batch
                clip_frac = clipped / batch
                approx_kl = float(-np.mean(log_ratios))
        z = theta - theta.max(axis=1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        rets = np.array(ep_returns) if ep_returns else np.zeros(1)
        tail = rets[-max(1, len(rets) // 10):]
        head = rets[:max(1, len(rets) // 10)]
        fields = ["iterations", "episodes", "meanReturnHead",
                  "meanReturnTail", "clipFraction", "approxKL",
                  "clip", "gamma", "lambda", "seed"]
        row = {"iterations": num(iters), "episodes": num(len(rets)),
               "meanReturnHead": num(head.mean()),
               "meanReturnTail": num(tail.mean()),
               "clipFraction": num(clip_frac),
               "approxKL": num(approx_kl), "clip": num(clip),
               "gamma": num(gamma), "lambda": num(lam),
               "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [probs, V.reshape(-1, 1), info])

    return {"ppo": (
        ppo,
        "[probs, V, info] = ppo(nStates, 'Iterations', 60, 'Clip', 0.2)\n"
        "بهینه‌سازی سیاست نزدیک (PPO) روی دنیای زنجیره‌ای (خانهٔ "
        "واپسین هدف با پاداش ‎+1‎، هر گام ‎0.01‎ هزینه): هر تکرار "
        "دسته‌ای روی‌سیاست گرد می‌آید، مزیت تعمیم‌یافته GAE با لامبدا "
        "ساخته و نرمال می‌شود و چند گذر روی هدف جانشین بریده‌شده "
        "min(r*A, clip(r)*A) با خطای مربعی منتقد و پاداش آنتروپی، با "
        "گرادیان دقیق، اجرا می‌شود. info کسر برش و KL تقریبی تکرار "
        "واپسین را دارد. بذر ثابت، نتیجهٔ قطعی می‌دهد.\n"
        "مثال: [p, V] = ppo(6, 'Iterations', 80, 'Seed', 1)",
        (-1, 3), "یادگیری ماشین")}
