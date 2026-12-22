"""Phase 537: decision-tree rollback and value of information.

Two modes.  Payoff mode: decisiontree(payoffs, probs) evaluates
alternatives (rows) over states (columns) under risk and uncertainty
(EV, EVPI, maximin, maximax, Laplace, Hurwicz, minimax regret).
Tree mode: decisiontree(nodes) rolls back a tree whose rows are
[kind, parent, prob, payoff], kind 1 decision / 2 chance / 3
terminal, parent the 1-based index of an earlier row (0 for root).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"decisiontree: {name} باید ماتریس عددی "
                            "حقیقی باشد")
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"decisiontree: {name} باید ماتریس ناتهی "
                            "باشد")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"decisiontree: {name} نباید نامتناهی باشد")
        return arr

    def payoff_mode(it, a):
        payoffs = mat(a[0], "payoffs (جدول پیامدها)")
        parr = as_array(a[1])
        if not isinstance(parr, np.ndarray) or np.iscomplexobj(parr):
            raise EvalError("decisiontree: probs باید بردار عددی حقیقی "
                            "باشد")
        probs = np.asarray(parr, dtype=float)
        if probs.size == 0 or min(probs.shape) != 1:
            raise EvalError("decisiontree: probs بردار ناتهی است")
        probs = probs.ravel()
        if len(probs) != payoffs.shape[1]:
            raise EvalError("decisiontree: probs برای هر وضعیت (ستون "
                            "payoffs) یک احتمال دارد")
        if np.any(probs < 0) or not np.all(np.isfinite(probs)) \
                or abs(np.sum(probs) - 1) > 1e-9:
            raise EvalError("decisiontree: احتمال‌های probs نامنفی با "
                            "مجموع 1 هستند")
        rest = list(a[2:])
        if len(rest) % 2:
            raise EvalError("decisiontree: گزینه‌ها جفت نام-مقدارند: "
                            "'Alpha', 0.5")
        opts = name_value("decisiontree", rest, ["Alpha"])
        alpha = 0.5
        if "Alpha" in opts:
            arr = as_array(opts["Alpha"])
            if not isinstance(arr, np.ndarray) or arr.size != 1:
                raise EvalError("decisiontree: Alpha (ضریب خوش‌بینی "
                                "هورویتس) اسکالر است")
            alpha = float(np.asarray(arr, dtype=float).ravel()[0])
            if not 0 <= alpha <= 1:
                raise EvalError("decisiontree: Alpha میان 0 و 1 است")
        ev = payoffs @ probs
        best = int(np.argmax(ev)) + 1
        evwpi = float(np.max(payoffs, axis=0) @ probs)
        regret = np.max(payoffs, axis=0) - payoffs
        max_regret = np.max(regret, axis=1)
        hurwicz = alpha * np.max(payoffs, axis=1) \
            + (1 - alpha) * np.min(payoffs, axis=1)
        fields = ["expectedValues", "evWithPerfectInfo", "evpi",
                  "maximinChoice", "maximaxChoice", "laplaceChoice",
                  "hurwiczValues", "hurwiczChoice", "regret",
                  "maxRegret", "minimaxRegretChoice"]
        row = {
            "expectedValues": ev.reshape(-1, 1),
            "evWithPerfectInfo": np.array([[evwpi]]),
            "evpi": np.array([[evwpi - np.max(ev)]]),
            "maximinChoice": np.array(
                [[float(np.argmax(np.min(payoffs, axis=1)) + 1)]]),
            "maximaxChoice": np.array(
                [[float(np.argmax(np.max(payoffs, axis=1)) + 1)]]),
            "laplaceChoice": np.array(
                [[float(np.argmax(np.mean(payoffs, axis=1)) + 1)]]),
            "hurwiczValues": hurwicz.reshape(-1, 1),
            "hurwiczChoice": np.array(
                [[float(np.argmax(hurwicz) + 1)]]),
            "regret": regret,
            "maxRegret": max_regret.reshape(-1, 1),
            "minimaxRegretChoice": np.array(
                [[float(np.argmin(max_regret) + 1)]]),
        }
        return multi_out(it, [np.array([[float(best)]]),
                              StructArray(fields, [[row]])])

    def tree_mode(it, a):
        nodes = mat(a[0], "nodes (گره‌های درخت)")
        if nodes.shape[1] != 4:
            raise EvalError("decisiontree: هر سطر nodes چهار ستون دارد: "
                            "[kind, parent, prob, payoff] با kind "
                            "یک تصمیم و 2 شانس و 3 پایانی")
        n = nodes.shape[0]
        kind = nodes[:, 0]
        parent = nodes[:, 1]
        prob = nodes[:, 2]
        payoff = nodes[:, 3]
        if np.any(~np.isin(kind, [1, 2, 3])):
            raise EvalError("decisiontree: kind هر گره 1 (تصمیم) یا 2 "
                            "(شانس) یا 3 (پایانی) است")
        if np.any(parent != np.round(parent)) or np.any(parent < 0) \
                or np.any(parent > n):
            raise EvalError("decisiontree: parent اندیس والد است؛ صفر "
                            "فقط برای ریشه")
        roots = np.where(parent == 0)[0]
        if len(roots) != 1:
            raise EvalError("decisiontree: درخت دقیقاً یک ریشه "
                            "(parent صفر) دارد")
        for i in range(n):
            if parent[i] != 0 and parent[i] - 1 >= i:
                raise EvalError("decisiontree: والد هر گره باید در سطر "
                                "پیش‌تری باشد (ترتیب توپولوژیک)")
        children = [[] for _ in range(n)]
        for i in range(n):
            if parent[i] != 0:
                children[int(parent[i]) - 1].append(i)
        for i in range(n):
            if kind[i] == 3 and children[i]:
                raise EvalError("decisiontree: گرهٔ پایانی فرزند ندارد")
            if kind[i] in (1, 2) and not children[i]:
                raise EvalError("decisiontree: گرهٔ تصمیم و شانس دست‌کم "
                                "یک فرزند می‌خواهد")
            if kind[i] == 2:
                ps = prob[children[i]]
                if np.any(ps < 0) or abs(np.sum(ps) - 1) > 1e-9:
                    raise EvalError("decisiontree: احتمال فرزندان هر "
                                    "گرهٔ شانس نامنفی با مجموع 1 است")
        values = np.zeros(n)
        choice = np.zeros(n)
        for i in range(n - 1, -1, -1):
            if kind[i] == 3:
                values[i] = payoff[i]
            elif kind[i] == 2:
                values[i] = payoff[i] + float(
                    np.sum(prob[children[i]] * values[children[i]]))
            else:
                best_child = max(children[i], key=lambda c: values[c])
                choice[i] = best_child + 1
                values[i] = payoff[i] + values[best_child]
        root = int(roots[0])
        fields = ["nodeValues", "optimalChild", "rootValue"]
        row = {
            "nodeValues": values.reshape(1, -1),
            "optimalChild": choice.reshape(1, -1),
            "rootValue": np.array([[values[root]]]),
        }
        return multi_out(it, [np.array([[values[root]]]),
                              StructArray(fields, [[row]])])

    def decisiontree(it, a):
        if len(a) == 1:
            return tree_mode(it, a)
        if len(a) >= 2:
            return payoff_mode(it, a)
        raise EvalError("decisiontree یک یا دو ورودی می‌خواهد: "
                        "[best, info] = decisiontree(payoffs, probs) "
                        "یا [value, info] = decisiontree(nodes)")

    return {"decisiontree": (
        decisiontree,
        "[best, info] = decisiontree(payoffs, probs, 'Alpha', a) یا "
        "[value, info] = decisiontree(nodes)\n"
        "دو شیوه: با جدول پیامدها (سطر گزینه، ستون وضعیت) و احتمال "
        "وضعیت‌ها، گزینهٔ بیشترین ارزش مورد انتظار برمی‌گردد و info "
        "ارزش اطلاعات کامل EVPI، انتخاب‌های ماکسی‌مین و ماکسی‌ماکس و "
        "لاپلاس و هورویتس (ضریب خوش‌بینی a) و ماتریس پشیمانی و "
        "انتخاب کمینهٔ بیشینه‌پشیمانی را دارد. با nodes، درخت "
        "بازگردانی می‌شود: هر سطر [kind, parent, prob, payoff] با "
        "kind یک تصمیم (بیشینهٔ فرزندان) و 2 شانس (امید ریاضی با "
        "prob فرزندان) و 3 پایانی؛ parent اندیس سطر پیش‌تر و صفر "
        "ریشه است و payoff هر گره به ارزشش افزوده می‌شود؛ info ارزش "
        "هر گره و فرزند بهینهٔ هر تصمیم را دارد.\n"
        "مثال: [best, info] = decisiontree([100 -50; 30 30; 0 80], "
        "[0.6 0.4])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
