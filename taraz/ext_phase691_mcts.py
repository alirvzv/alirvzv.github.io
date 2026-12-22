"""Phase 691: mcts -- UCT Monte Carlo tree search on a payoff tree.

[action, qvalues, info] = mcts(leafValues, iterations, ...
    'Explore', c, 'Adversarial', tf, 'Seed', k)
leafValues holds the payoffs of a complete binary tree (length a
power of two); at each internal node action 1 goes left, 2 right.
UCT selection (mean + c*sqrt(ln N / n)), uniform random rollouts to
a leaf, and mean backpropagation.  With 'Adversarial', true the
levels alternate max/min (a two-player zero-sum tree) and selection
at min nodes minimises the same UCB score.  qvalues are the root
action means, info carries root visits, the greedy best path, the
tree depth and node count.  Deterministic for a fixed Seed.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mcts(it, a):
        if len(a) < 2:
            raise EvalError("mcts دو ورودی می‌خواهد: "
                            "[act, q] = mcts([0 0 10 0], 2000)")
        leaves = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
        if leaves.size < 2 or leaves.size & (leaves.size - 1) \
                or not np.all(np.isfinite(leaves)):
            raise EvalError("mcts: leafValues بردار متناهی با طول "
                            "توانِ 2 است")
        depth = int(round(math.log2(leaves.size)))
        if depth > 20:
            raise EvalError("mcts: ژرفای درخت بیش از 20 است")
        itf = float(H["scalar"](a[1]))
        if itf != int(itf) or not 1 <= itf <= 1000000:
            raise EvalError("mcts: iterations عدد صحیح میان 1 و "
                            "1000000 است")
        iterations = int(itf)
        opts = H["name_value"]("mcts", a[2:], [
            "Explore", "Adversarial", "Seed"])
        explore = float(H["scalar"](opts["Explore"])) \
            if "Explore" in opts else math.sqrt(2.0)
        if explore < 0:
            raise EvalError("mcts: Explore نامنفی است")
        adversarial = bool(H["scalar"](opts["Adversarial"])) \
            if "Adversarial" in opts else False
        seed = int(float(H["scalar"](opts["Seed"]))) \
            if "Seed" in opts else 0
        if seed < 0:
            raise EvalError("mcts: Seed نامنفی است")

        rng = np.random.default_rng(seed)
        # Node id: heap order, root 0, children 2i+1 / 2i+2; leaves
        # start at leaves.size - 1.
        total_nodes = 2 * leaves.size - 1
        visits = np.zeros(total_nodes)
        value_sum = np.zeros(total_nodes)
        leaf0 = leaves.size - 1

        def is_max(node):
            lvl = int(math.floor(math.log2(node + 1)))
            return not adversarial or lvl % 2 == 0

        for _ in range(iterations):
            node = 0
            path = [0]
            while node < leaf0:
                left, right = 2 * node + 1, 2 * node + 2
                if visits[left] == 0 or visits[right] == 0:
                    node = left if visits[left] == 0 else right
                else:
                    log_n = math.log(visits[node])
                    scores = []
                    for ch in (left, right):
                        mean = value_sum[ch] / visits[ch]
                        bonus = explore * math.sqrt(log_n / visits[ch])
                        scores.append(mean + bonus if is_max(node)
                                      else mean - bonus)
                    if is_max(node):
                        node = left if scores[0] >= scores[1] else right
                    else:
                        node = left if scores[0] <= scores[1] else right
                path.append(node)
                if visits[node] == 0 and node < leaf0:
                    # Expand one fresh node, then roll out from it.
                    break
            # Uniform rollout from the reached node to a leaf.
            lo = node
            span = 1
            while lo < leaf0:
                lo = 2 * lo + 1
                span *= 2
            leaf = lo + int(rng.integers(span))
            payoff = leaves[leaf - leaf0]
            for nd in path:
                visits[nd] += 1
                value_sum[nd] += payoff
        root_q = np.array([
            value_sum[1] / visits[1] if visits[1] else 0.0,
            value_sum[2] / visits[2] if visits[2] else 0.0])
        action = int(np.argmax(root_q)) + 1
        # Greedy best path by child mean (min at adversarial levels).
        best_path = []
        node = 0
        while node < leaf0:
            left, right = 2 * node + 1, 2 * node + 2
            lm = value_sum[left] / visits[left] if visits[left] \
                else -np.inf
            rm = value_sum[right] / visits[right] if visits[right] \
                else -np.inf
            if is_max(node):
                go_left = lm >= rm
            else:
                go_left = lm <= rm
            best_path.append(1 if go_left else 2)
            node = left if go_left else right
        fields = ["visits", "bestPath", "depth", "nodes",
                  "iterations", "rootValue", "seed"]
        row = {"visits": np.array([[visits[1], visits[2]]]),
               "bestPath": np.array([best_path], dtype=float),
               "depth": num(depth), "nodes": num(total_nodes),
               "iterations": num(iterations),
               "rootValue": num(value_sum[0] / visits[0]),
               "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(action),
                              root_q.reshape(1, 2), info])

    return {"mcts": (
        mcts,
        "[action, qvalues, info] = mcts(leafValues, iterations, 'Seed', 1)\n"
        "جست‌وجوی درخت مونت‌کارلو (UCT) روی درخت دودویی کاملِ "
        "پاداش‌های برگ: کنش 1 چپ و 2 راست است، گزینش با میانگین به‌علاوهٔ "
        "c*sqrt(ln N/n)، شبیه‌سازی یکنواخت تا برگ و پس‌انتشار میانگین. "
        "با 'Adversarial'، true سطح‌ها یکی‌درمیان بیشینه و کمینه‌اند "
        "(بازی مجموع‌صفر دونفره). info دیدارهای ریشه و بهترین مسیر "
        "حریصانه را دارد. بذر ثابت، نتیجهٔ قطعی می‌دهد.\n"
        "مثال: [act, q] = mcts([0 0 10 0], 3000, 'Seed', 1)",
        (-1, 3), "یادگیری ماشین")}
