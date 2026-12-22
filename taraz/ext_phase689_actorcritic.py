"""Phase 689: actorcritic -- one-step TD actor-critic (A2C style).

[probs, V, info] = actorcritic(nStates, 'Episodes', n, ...
    'Gamma', g, 'ActorRate', a, 'CriticRate', b, 'Seed', k)
Chain world as in dqn: last cell is the goal (+1, terminal), each
step costs 0.01, actions 1=left, 2=right.  Unlike REINFORCE the
update is online after every step: the critic V(s) chases the TD
target r + gamma*V(s') and the softmax actor moves along
grad log pi(a|s) weighted by the TD error delta, which is the
one-step advantage estimate.  probs is nStates x 2, V is nStates x 1.
Deterministic for a fixed Seed.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def actorcritic(it, a):
        if not a:
            raise EvalError("actorcritic شمار حالت می‌خواهد: "
                            "[p, V] = actorcritic(6)")
        nf = float(H["scalar"](a[0]))
        if nf != int(nf) or not 2 <= nf <= 500:
            raise EvalError("actorcritic: nStates عدد صحیح میان 2 و "
                            "500 است")
        n = int(nf)
        opts = H["name_value"]("actorcritic", a[1:], [
            "Episodes", "Gamma", "ActorRate", "CriticRate", "Seed",
            "MaxSteps"])

        def opt(name, default):
            return float(H["scalar"](opts[name])) if name in opts \
                else default

        episodes = int(opt("Episodes", 1500))
        gamma = opt("Gamma", 0.95)
        alpha = opt("ActorRate", 0.05)
        beta = opt("CriticRate", 0.1)
        seed = int(opt("Seed", 0))
        max_steps = int(opt("MaxSteps", 10 * n))
        if not 1 <= episodes <= 100000:
            raise EvalError("actorcritic: Episodes میان 1 و 100000 است")
        if not 0 <= gamma < 1 or not 0 < alpha <= 10 \
                or not 0 < beta <= 10 or seed < 0 \
                or not 1 <= max_steps <= 10000:
            raise EvalError("actorcritic: گزینه‌ای بیرون دامنه است")

        rng = np.random.default_rng(seed)
        theta = np.zeros((n, 2))
        V = np.zeros(n)
        returns = np.zeros(episodes)
        td_abs = []
        for ep in range(episodes):
            s = int(rng.integers(n - 1))
            total, disc = 0.0, 1.0
            for _ in range(max_steps):
                z = theta[s] - theta[s].max()
                p = np.exp(z) / np.exp(z).sum()
                act = int(rng.random() >= p[0])
                ns = min(n - 1, max(0, s + (1 if act else -1)))
                done = ns == n - 1
                rew = 1.0 if done else -0.01
                delta = rew + (0.0 if done else gamma * V[ns]) - V[s]
                grad = -p
                grad[act] += 1.0
                theta[s] += alpha * delta * grad
                V[s] += beta * delta
                td_abs.append(abs(delta))
                total += disc * rew
                disc *= gamma
                s = ns
                if done:
                    break
            returns[ep] = total
        z = theta - theta.max(axis=1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        tail = returns[-max(1, episodes // 10):]
        head = returns[:max(1, episodes // 10)]
        fields = ["episodes", "gamma", "meanReturnHead",
                  "meanReturnTail", "meanAbsTdTail", "theta", "seed"]
        row = {"episodes": num(episodes), "gamma": num(gamma),
               "meanReturnHead": num(head.mean()),
               "meanReturnTail": num(tail.mean()),
               "meanAbsTdTail":
                   num(np.mean(td_abs[-max(1, len(td_abs) // 10):])),
               "theta": theta, "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [probs, V.reshape(-1, 1), info])

    return {"actorcritic": (
        actorcritic,
        "[probs, V, info] = actorcritic(nStates, 'Episodes', 1500)\n"
        "بازیگر-منتقد با اختلاف زمانی یک‌گامی روی دنیای زنجیره‌ای "
        "(خانهٔ واپسین هدف با پاداش ‎+1‎، هر گام ‎0.01‎ هزینه): "
        "برخلاف REINFORCE به‌روزرسانی پس از هر گام و برخط است؛ منتقد "
        "V هدف TD یعنی r+gamma*V(s') را دنبال می‌کند و بازیگر softmax "
        "با وزن خطای TD، که برآورد مزیت یک‌گامی است، حرکت می‌کند. "
        "بذر ثابت، نتیجهٔ قطعی می‌دهد.\n"
        "مثال: [p, V] = actorcritic(6, 'Episodes', 2000, 'Seed', 1)",
        (-1, 3), "یادگیری ماشین")}
