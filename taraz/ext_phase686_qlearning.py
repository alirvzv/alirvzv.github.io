"""Phase 686: qlearning -- tabular Q-learning on a grid world.

[Q, policy, info] = qlearning(R, 'Gamma', g, 'Alpha', a, ...
    'Episodes', n, 'Epsilon', e, 'Terminals', mask, ...
    'Start', [r c], 'StepReward', s, 'Seed', k)
R is the reward grid: entering a cell pays R(cell) plus StepReward.
Actions are 1=up, 2=down, 3=left, 4=right; walls keep the agent in
place.  Terminal cells (mask, default: cells with R ~= 0) end the
episode with no bootstrap.  Epsilon-greedy exploration decays
linearly to a tenth of its start.  Q is (rows*cols) x 4 in
column-major state order, policy is the greedy action grid.
Deterministic for a fixed Seed.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def qlearning(it, a):
        if not a:
            raise EvalError("qlearning شبکهٔ پاداش می‌خواهد: "
                            "[Q, pol] = qlearning([0 0 10])")
        R = H["as_array"](a[0])
        if not isinstance(R, np.ndarray) or R.ndim != 2 \
                or R.size == 0 or np.iscomplexobj(R) \
                or not np.all(np.isfinite(R)):
            raise EvalError("qlearning: R ماتریس حقیقی متناهی است")
        R = np.asarray(R, dtype=float)
        rows, cols = R.shape
        if rows * cols > 10000:
            raise EvalError("qlearning: شبکه بیش از 10000 خانه است")
        opts = H["name_value"]("qlearning", a[1:], [
            "Gamma", "Alpha", "Episodes", "Epsilon", "Terminals",
            "Start", "StepReward", "Seed", "MaxSteps"])

        def opt(name, default):
            return float(H["scalar"](opts[name])) if name in opts \
                else default

        gamma = opt("Gamma", 0.95)
        alpha = opt("Alpha", 0.2)
        episodes = int(opt("Episodes", 3000))
        eps0 = opt("Epsilon", 0.3)
        step_r = opt("StepReward", 0.0)
        seed = int(opt("Seed", 0))
        max_steps = int(opt("MaxSteps", 10 * rows * cols))
        if not 0 <= gamma < 1:
            raise EvalError("qlearning: Gamma در [0,1) است")
        if not 0 < alpha <= 1:
            raise EvalError("qlearning: Alpha در (0,1] است")
        if not 1 <= episodes <= 200000:
            raise EvalError("qlearning: Episodes میان 1 و 200000 است")
        if not 0 <= eps0 <= 1:
            raise EvalError("qlearning: Epsilon در [0,1] است")
        if seed < 0 or not 1 <= max_steps <= 100000:
            raise EvalError("qlearning: Seed نامنفی و MaxSteps "
                            "میان 1 و 100000 است")
        if "Terminals" in opts:
            T = H["as_array"](opts["Terminals"])
            if not isinstance(T, np.ndarray) or T.shape != R.shape:
                raise EvalError("qlearning: Terminals هم‌اندازهٔ R است")
            terminal = np.asarray(T, dtype=float) != 0
        else:
            terminal = R != 0
        if terminal.all():
            raise EvalError("qlearning: همهٔ خانه‌ها پایانی‌اند")
        start = (0, 0)
        if "Start" in opts:
            sv = np.asarray(H["as_array"](opts["Start"]),
                            dtype=float).ravel()
            if sv.size != 2 or np.any(sv != np.round(sv)):
                raise EvalError("qlearning: Start بردار [سطر ستون] است")
            start = (int(sv[0]) - 1, int(sv[1]) - 1)
            if not (0 <= start[0] < rows and 0 <= start[1] < cols):
                raise EvalError("qlearning: Start بیرون شبکه است")
            if terminal[start]:
                raise EvalError("qlearning: Start خانهٔ پایانی است")

        rng = np.random.default_rng(seed)
        Q = np.zeros((rows * cols, 4))
        delta = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        free = [(r, c) for r in range(rows) for c in range(cols)
                if not terminal[r, c]]
        returns = np.zeros(episodes)
        for ep in range(episodes):
            eps = eps0 * (1 - 0.9 * ep / max(1, episodes - 1)) \
                if episodes > 1 else eps0
            # Alternate the named start with uniform free starts so
            # every region of the grid is learned, not just one path.
            r, c = start if ep % 2 == 0 else \
                free[rng.integers(len(free))]
            total, disc = 0.0, 1.0
            for _ in range(max_steps):
                s = c * rows + r
                if rng.random() < eps:
                    act = int(rng.integers(4))
                else:
                    act = int(np.argmax(Q[s]))
                nr = min(rows - 1, max(0, r + delta[act][0]))
                nc = min(cols - 1, max(0, c + delta[act][1]))
                rew = R[nr, nc] + step_r
                ns = nc * rows + nr
                target = rew if terminal[nr, nc] else \
                    rew + gamma * Q[ns].max()
                Q[s, act] += alpha * (target - Q[s, act])
                total += disc * rew
                disc *= gamma
                r, c = nr, nc
                if terminal[r, c]:
                    break
            returns[ep] = total
        policy = (np.argmax(Q, axis=1) + 1).reshape(cols, rows).T \
            .astype(float)
        value = Q.max(axis=1).reshape(cols, rows).T
        tail = returns[-max(1, episodes // 10):]
        fields = ["episodes", "gamma", "alpha", "meanReturnTail",
                  "startValue", "value", "seed"]
        row = {"episodes": num(episodes), "gamma": num(gamma),
               "alpha": num(alpha),
               "meanReturnTail": num(tail.mean()),
               "startValue": num(value[start]),
               "value": value, "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [Q, policy, info])

    return {"qlearning": (
        qlearning,
        "[Q, policy, info] = qlearning(R, 'Gamma', 0.95, 'Episodes', 3000)\n"
        "یادگیری کیوی جدولی روی دنیای شبکه‌ای: ورود به هر خانه پاداش "
        "R همان خانه را می‌دهد، کنش‌ها 1 بالا 2 پایین 3 چپ 4 راست‌اند "
        "و خانه‌های ناصفر پایانی‌اند (با 'Terminals' عوض می‌شود). "
        "اکتشاف اپسیلون‌حریصانه با واپاشی خطی، آغاز متناوب از 'Start' "
        "و خانه‌های آزاد، و Q با سطرهای حالت ستون‌محور. بذر ثابت، "
        "نتیجهٔ قطعی می‌دهد.\n"
        "مثال: [Q, pol] = qlearning([0 0 10], 'Gamma', 0.9, "
        "'Episodes', 4000)",
        (-1, 3), "یادگیری ماشین")}
