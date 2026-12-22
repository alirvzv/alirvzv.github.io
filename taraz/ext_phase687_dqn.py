"""Phase 687: dqn -- deep Q-network on a chain world.

[Q, policy, info] = dqn(nStates, 'Episodes', n, 'Hidden', h, ...
    'Gamma', g, 'LearnRate', lr, 'BatchSize', b, 'BufferSize', m, ...
    'TargetSync', t, 'Epsilon', e, 'Seed', k)
The world is a chain of nStates cells; actions are 1=left, 2=right,
the last cell is the goal (reward +1, terminal) and every step costs
0.01.  A one-hidden-layer tanh network (manual backprop, Adam) maps
the one-hot state to the two action values, trained from a replay
buffer against a periodically synced target network with
epsilon-greedy exploration decaying to 0.05.  Q is nStates x 2 and
policy the greedy action per state.  Deterministic for a fixed Seed.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def dqn(it, a):
        if not a:
            raise EvalError("dqn شمار حالت می‌خواهد: "
                            "[Q, pol] = dqn(6)")
        nf = float(H["scalar"](a[0]))
        if nf != int(nf) or not 2 <= nf <= 200:
            raise EvalError("dqn: nStates عدد صحیح میان 2 و 200 است")
        n = int(nf)
        opts = H["name_value"]("dqn", a[1:], [
            "Episodes", "Hidden", "Gamma", "LearnRate", "BatchSize",
            "BufferSize", "TargetSync", "Epsilon", "Seed", "MaxSteps"])

        def opt(name, default):
            return float(H["scalar"](opts[name])) if name in opts \
                else default

        episodes = int(opt("Episodes", 400))
        hidden = int(opt("Hidden", 32))
        gamma = opt("Gamma", 0.95)
        lr = opt("LearnRate", 0.005)
        batch = int(opt("BatchSize", 32))
        bufsize = int(opt("BufferSize", 5000))
        sync = int(opt("TargetSync", 100))
        eps0 = opt("Epsilon", 1.0)
        seed = int(opt("Seed", 0))
        max_steps = int(opt("MaxSteps", 10 * n))
        if not 1 <= episodes <= 20000:
            raise EvalError("dqn: Episodes میان 1 و 20000 است")
        if not 2 <= hidden <= 512:
            raise EvalError("dqn: Hidden میان 2 و 512 است")
        if not 0 <= gamma < 1:
            raise EvalError("dqn: Gamma در [0,1) است")
        if not 0 < lr <= 1:
            raise EvalError("dqn: LearnRate در (0,1] است")
        if not 1 <= batch <= 1024 or not batch <= bufsize <= 200000:
            raise EvalError("dqn: BatchSize و BufferSize ناسازگارند")
        if sync < 1 or not 0 <= eps0 <= 1 or seed < 0 \
                or not 1 <= max_steps <= 10000:
            raise EvalError("dqn: گزینه‌ای بیرون دامنه است")

        rng = np.random.default_rng(seed)
        W1 = rng.normal(0, np.sqrt(2.0 / n), (n, hidden))
        b1 = np.zeros(hidden)
        W2 = rng.normal(0, np.sqrt(2.0 / hidden), (hidden, 2))
        b2 = np.zeros(2)
        tW1, tb1, tW2, tb2 = W1.copy(), b1.copy(), W2.copy(), b2.copy()
        params = [W1, b1, W2, b2]
        adam_m = [np.zeros_like(p) for p in params]
        adam_v = [np.zeros_like(p) for p in params]
        step_no = [0]

        def forward(S, ws):
            X = np.zeros((len(S), n))
            X[np.arange(len(S)), S] = 1.0
            hpre = X @ ws[0] + ws[1]
            h = np.tanh(hpre)
            return X, h, h @ ws[2] + ws[3]

        def qvals(s):
            return forward([s], params)[2][0]

        buffer = []
        grad_steps = 0
        returns = np.zeros(episodes)
        for ep in range(episodes):
            frac = ep / max(1, episodes - 1)
            eps = max(0.05, eps0 * (1 - frac) + 0.05 * frac)
            s = int(rng.integers(n - 1))
            total, disc = 0.0, 1.0
            for _ in range(max_steps):
                if rng.random() < eps:
                    act = int(rng.integers(2))
                else:
                    act = int(np.argmax(qvals(s)))
                ns = min(n - 1, max(0, s + (1 if act else -1)))
                done = ns == n - 1
                rew = 1.0 if done else -0.01
                buffer.append((s, act, rew, ns, done))
                if len(buffer) > bufsize:
                    buffer.pop(0)
                total += disc * rew
                disc *= gamma
                s = ns
                if len(buffer) >= batch:
                    idx = rng.integers(len(buffer), size=batch)
                    bs = np.array([buffer[i][0] for i in idx])
                    ba = np.array([buffer[i][1] for i in idx])
                    br = np.array([buffer[i][2] for i in idx])
                    bns = np.array([buffer[i][3] for i in idx])
                    bd = np.array([buffer[i][4] for i in idx],
                                  dtype=float)
                    tq = forward(bns, [tW1, tb1, tW2, tb2])[2].max(1)
                    target = br + gamma * (1 - bd) * tq
                    X, h, out = forward(bs, params)
                    err = out[np.arange(batch), ba] - target
                    dout = np.zeros_like(out)
                    dout[np.arange(batch), ba] = 2 * err / batch
                    gW2 = h.T @ dout
                    gb2 = dout.sum(0)
                    dh = (dout @ W2.T) * (1 - h ** 2)
                    gW1 = X.T @ dh
                    gb1 = dh.sum(0)
                    step_no[0] += 1
                    t = step_no[0]
                    for i, g in enumerate([gW1, gb1, gW2, gb2]):
                        adam_m[i] = 0.9 * adam_m[i] + 0.1 * g
                        adam_v[i] = 0.999 * adam_v[i] + 0.001 * g ** 2
                        mh = adam_m[i] / (1 - 0.9 ** t)
                        vh = adam_v[i] / (1 - 0.999 ** t)
                        params[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
                    W1, b1, W2, b2 = params
                    grad_steps += 1
                    if grad_steps % sync == 0:
                        tW1, tb1 = W1.copy(), b1.copy()
                        tW2, tb2 = W2.copy(), b2.copy()
                if done:
                    break
            returns[ep] = total
        Q = forward(np.arange(n), params)[2]
        policy = (np.argmax(Q, axis=1) + 1).reshape(-1, 1).astype(float)
        tail = returns[-max(1, episodes // 10):]
        fields = ["episodes", "hidden", "gamma", "meanReturnTail",
                  "gradSteps", "bufferSize", "seed"]
        row = {"episodes": num(episodes), "hidden": num(hidden),
               "gamma": num(gamma),
               "meanReturnTail": num(tail.mean()),
               "gradSteps": num(grad_steps),
               "bufferSize": num(len(buffer)), "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [Q, policy, info])

    return {"dqn": (
        dqn,
        "[Q, policy, info] = dqn(nStates, 'Episodes', 400, 'Hidden', 32)\n"
        "شبکهٔ کیوی ژرف روی دنیای زنجیره‌ای: خانهٔ واپسین هدف است "
        "(پاداش ‎+1‎ و پایانی)، هر گام ‎0.01‎ هزینه دارد و کنش‌ها چپ و "
        "راست‌اند. شبکهٔ یک‌لایهٔ پنهان tanh با پس‌انتشار دستی و Adam، "
        "بافر بازپخش و شبکهٔ هدف با همگام‌سازی دوره‌ای آموزش می‌بیند؛ "
        "اکتشاف اپسیلون‌حریصانه تا 0.05 واپاشی می‌کند. بذر ثابت، "
        "نتیجهٔ قطعی می‌دهد.\n"
        "مثال: [Q, pol] = dqn(6, 'Episodes', 500, 'Seed', 1)",
        (-1, 3), "یادگیری ماشین")}
