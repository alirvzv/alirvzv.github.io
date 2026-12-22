"""Phase 692: bandit -- multi-armed bandit strategies.

[counts, means, info] = bandit(mu, pulls, 'Strategy', s, ...
    'Reward', r, 'Sigma', sig, 'Epsilon', e, 'Seed', k)
mu holds the true arm means.  Rewards are Bernoulli(mu) by default
(mu in [0,1]) or Gaussian(mu, Sigma) with 'Reward', 'gaussian'.
Strategies: 'ucb' (UCB1), 'thompson' (Beta posterior for Bernoulli,
normal posterior for Gaussian), 'epsilongreedy' (decaying epsilon)
and 'softmax' (Boltzmann over empirical means, temperature
'Epsilon').  info carries the cumulative expected regret
sum(max(mu) - mu(chosen)), total reward, best arm and the regret
curve sampled every pull.  Deterministic for a fixed Seed.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def bandit(it, a):
        if len(a) < 2:
            raise EvalError("bandit دو ورودی می‌خواهد: "
                            "[c, m] = bandit([0.2 0.8], 500)")
        mu = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
        if mu.size == 0 or not np.all(np.isfinite(mu)):
            raise EvalError("bandit: mu بردار متناهی است")
        pf = float(H["scalar"](a[1]))
        if pf != int(pf) or not 1 <= pf <= 1000000:
            raise EvalError("bandit: pulls عدد صحیح میان 1 و "
                            "1000000 است")
        pulls = int(pf)
        opts = H["name_value"]("bandit", a[2:], [
            "Strategy", "Reward", "Sigma", "Epsilon", "Seed"])
        strategy = H["text_of"](opts["Strategy"]).lower() \
            if "Strategy" in opts else "ucb"
        if strategy not in ("ucb", "thompson", "epsilongreedy",
                            "softmax"):
            raise EvalError("bandit: Strategy یکی از ucb و thompson "
                            "و epsilongreedy و softmax است")
        reward_kind = H["text_of"](opts["Reward"]).lower() \
            if "Reward" in opts else "bernoulli"
        if reward_kind not in ("bernoulli", "gaussian"):
            raise EvalError("bandit: Reward یا bernoulli یا "
                            "gaussian است")
        if reward_kind == "bernoulli" and \
                (np.any(mu < 0) or np.any(mu > 1)):
            raise EvalError("bandit: در پاداش برنولی mu در [0,1] است")
        sigma = float(H["scalar"](opts["Sigma"])) \
            if "Sigma" in opts else 1.0
        if sigma < 0:
            raise EvalError("bandit: Sigma نامنفی است")
        eps0 = float(H["scalar"](opts["Epsilon"])) \
            if "Epsilon" in opts else 0.1
        if eps0 <= 0:
            raise EvalError("bandit: Epsilon مثبت است")
        seed = int(float(H["scalar"](opts["Seed"]))) \
            if "Seed" in opts else 0
        if seed < 0:
            raise EvalError("bandit: Seed نامنفی است")

        rng = np.random.default_rng(seed)
        k = mu.size
        counts = np.zeros(k)
        sums = np.zeros(k)
        alpha_b = np.ones(k)   # Thompson Beta / normal prior state
        beta_b = np.ones(k)
        regret_curve = np.zeros(pulls)
        regret = 0.0
        total_reward = 0.0
        best = mu.max()
        for t in range(1, pulls + 1):
            means = np.where(counts > 0, sums / np.maximum(counts, 1),
                             0.0)
            if strategy == "ucb":
                if np.any(counts == 0):
                    arm = int(np.argmax(counts == 0))
                else:
                    bonus = np.sqrt(2 * math.log(t) / counts)
                    arm = int(np.argmax(means + bonus))
            elif strategy == "thompson":
                if reward_kind == "bernoulli":
                    draw = rng.beta(alpha_b, beta_b)
                else:
                    post_var = 1.0 / (1.0 + counts /
                                      max(sigma ** 2, 1e-12))
                    draw = rng.normal(means * (1 - post_var),
                                      np.sqrt(post_var))
                arm = int(np.argmax(draw))
            elif strategy == "epsilongreedy":
                eps = min(1.0, eps0 * k / t) if t > k else 1.0
                if np.any(counts == 0):
                    arm = int(np.argmax(counts == 0))
                elif rng.random() < eps:
                    arm = int(rng.integers(k))
                else:
                    arm = int(np.argmax(means))
            else:  # softmax
                z = means / eps0
                z = z - z.max()
                p = np.exp(z) / np.exp(z).sum()
                arm = int(rng.choice(k, p=p))
            if reward_kind == "bernoulli":
                rew = 1.0 if rng.random() < mu[arm] else 0.0
                alpha_b[arm] += rew
                beta_b[arm] += 1.0 - rew
            else:
                rew = float(rng.normal(mu[arm], sigma))
            counts[arm] += 1
            sums[arm] += rew
            total_reward += rew
            regret += best - mu[arm]
            regret_curve[t - 1] = regret
        means = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
        fields = ["regret", "totalReward", "bestArm", "pulls",
                  "regretCurve", "strategy", "seed"]
        row = {"regret": num(regret),
               "totalReward": num(total_reward),
               "bestArm": num(int(np.argmax(means)) + 1),
               "pulls": num(pulls),
               "regretCurve": regret_curve.reshape(1, -1),
               "strategy": strategy, "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [counts.reshape(1, -1),
                              means.reshape(1, -1), info])

    return {"bandit": (
        bandit,
        "[counts, means, info] = bandit(mu, pulls, 'Strategy', 'ucb')\n"
        "راهزن چنددست: mu میانگین راستین دست‌هاست و پاداش برنولی "
        "(یا گاوسی با 'Reward'، 'gaussian' و 'Sigma'). راهبردها UCB1، "
        "تامپسون (پسین بتا یا نرمال)، اپسیلون‌حریصانهٔ واپاشنده و "
        "softmax بولتزمانی‌اند. info پشیمانی انباشتهٔ موردانتظار، "
        "پاداش کل و منحنی پشیمانی را دارد. بذر ثابت، نتیجهٔ قطعی "
        "می‌دهد.\n"
        "مثال: [c, m, info] = bandit([0.2 0.5 0.8], 800, "
        "'Strategy', 'thompson', 'Seed', 1)",
        (-1, 3), "یادگیری ماشین")}
