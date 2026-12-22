"""Phase 688: policygradient -- REINFORCE with a learned baseline.

[probs, theta, info] = policygradient(nStates, 'Episodes', n, ...
    'Gamma', g, 'LearnRate', a, 'BaselineRate', b, 'Seed', k)
Chain world as in dqn: last cell is the goal (+1, terminal), each
step costs 0.01, actions 1=left, 2=right.  The policy is a softmax
over a per-state preference table theta; each episode is collected
on-policy and theta moves along grad log pi(a|s) weighted by the
advantage G_t - V(s_t), where the linear baseline V is itself fitted
to the observed returns.  probs is nStates x 2.  Deterministic for
a fixed Seed.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def policygradient(it, a):
        if not a:
            raise EvalError("policygradient شمار حالت می‌خواهد: "
                            "[p, th] = policygradient(6)")
        nf = float(H["scalar"](a[0]))
        if nf != int(nf) or not 2 <= nf <= 500:
            raise EvalError("policygradient: nStates عدد صحیح میان "
                            "2 و 500 است")
        n = int(nf)
        opts = H["name_value"]("policygradient", a[1:], [
            "Episodes", "Gamma", "LearnRate", "BaselineRate", "Seed",
            "MaxSteps"])

        def opt(name, default):
            return float(H["scalar"](opts[name])) if name in opts \
                else default

        episodes = int(opt("Episodes", 1000))
        gamma = opt("Gamma", 0.95)
        alpha = opt("LearnRate", 0.05)
        beta = opt("BaselineRate", 0.05)
        seed = int(opt("Seed", 0))
        max_steps = int(opt("MaxSteps", 10 * n))
        if not 1 <= episodes <= 100000:
            raise EvalError("policygradient: Episodes میان 1 و "
                            "100000 است")
        if not 0 <= gamma < 1 or not 0 < alpha <= 10 \
                or not 0 < beta <= 10 or seed < 0 \
                or not 1 <= max_steps <= 10000:
            raise EvalError("policygradient: گزینه‌ای بیرون دامنه است")

        rng = np.random.default_rng(seed)
        theta = np.zeros((n, 2))
        V = np.zeros(n)
        returns = np.zeros(episodes)
        for ep in range(episodes):
            s = int(rng.integers(n - 1))
            traj = []
            for _ in range(max_steps):
                z = theta[s] - theta[s].max()
                p = np.exp(z) / np.exp(z).sum()
                act = int(rng.random() >= p[0])
                ns = min(n - 1, max(0, s + (1 if act else -1)))
                done = ns == n - 1
                rew = 1.0 if done else -0.01
                traj.append((s, act, rew, p.copy()))
                s = ns
                if done:
                    break
            G = 0.0
            total = 0.0
            for t in range(len(traj) - 1, -1, -1):
                s_t, act, rew, p = traj[t]
                G = rew + gamma * G
                total += (gamma ** t) * rew
                adv = G - V[s_t]
                grad = -p
                grad[act] += 1.0
                theta[s_t] += alpha * adv * grad
                V[s_t] += beta * adv
            returns[ep] = total
        z = theta - theta.max(axis=1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        tail = returns[-max(1, episodes // 10):]
        head = returns[:max(1, episodes // 10)]
        fields = ["episodes", "gamma", "meanReturnHead",
                  "meanReturnTail", "baseline", "seed"]
        row = {"episodes": num(episodes), "gamma": num(gamma),
               "meanReturnHead": num(head.mean()),
               "meanReturnTail": num(tail.mean()),
               "baseline": V.reshape(-1, 1), "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [probs, theta, info])

    return {"policygradient": (
        policygradient,
        "[probs, theta, info] = policygradient(nStates, 'Episodes', 1000)\n"
        "گرادیان سیاست REINFORCE با خط پایهٔ آموخته‌شده روی دنیای "
        "زنجیره‌ای (خانهٔ واپسین هدف با پاداش ‎+1‎، هر گام ‎0.01‎ "
        "هزینه، کنش‌ها چپ و راست): سیاست softmax روی جدول ترجیح هر "
        "حالت است و هر اپیزود روی‌سیاست گرد می‌آید؛ theta در راستای "
        "grad log pi با وزن مزیت G منهای V حرکت می‌کند و خط پایهٔ V "
        "از بازده‌های دیده‌شده برازش می‌شود. بذر ثابت، نتیجهٔ قطعی "
        "می‌دهد.\n"
        "مثال: [p, th] = policygradient(6, 'Episodes', 1200, 'Seed', 1)",
        (-1, 3), "یادگیری ماشین")}
