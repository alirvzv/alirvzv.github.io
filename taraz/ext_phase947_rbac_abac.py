"""Phase 947: access control -- RBAC (rbac) and ABAC (abac).

rbac works on binary matrices: U (users x roles) assignment,
H (roles x roles) inheritance where H(i,j)=1 means role i
inherits role j, and G (roles x permissions) grants.  The
effective permission matrix is U * closure(H) * G thresholded
at 1, with the reflexive transitive closure computed exactly;
a cycle in the hierarchy is an error, not a silent fixpoint.
'sod' reports separation-of-duty violations: users who
effectively hold both roles of a conflicting pair, inheritance
included -- the case naive direct-assignment checks miss.

abac evaluates attribute rules: attrs is a numeric row vector
of subject/resource/environment attributes and each rule row
[ruleId, effect, attrIdx, op, value] is one condition of a
rule (effect 1 = Permit, 0 = Deny; op 1..6 is ==, ~=, <, <=,
>, >=); a rule matches when all its conditions hold.  The
combining algorithm is 'deny-overrides' (default),
'permit-overrides' or 'first-applicable'; no matching rule is
NotApplicable, which callers must treat as deny.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what, fname):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"{fname}: {what} باید رشته باشد")
        return t

    def matrix(v, what, fname):
        if H["text_of"](v) is not None:
            raise EvalError(f"{fname}: {what} ماتریس عددی است")
        arr = H["as_array"](v)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"{fname}: {what} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"{fname}: {what} ماتریس ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{fname}: {what} متناهی است")
        return arr

    def binary(v, what):
        arr = matrix(v, what, "rbac")
        if not np.all((arr == 0) | (arr == 1)):
            raise EvalError(
                f"rbac: {what} ماتریس دودویی 0 و 1 است")
        return arr

    def closure(h):
        """Reflexive transitive closure; cycle -> EvalError."""
        n = h.shape[0]
        # Cycle check by DFS colouring (iterative, bounded).
        color = [0] * n
        for start in range(n):
            if color[start]:
                continue
            stack = [(start, iter(np.flatnonzero(h[start])))]
            color[start] = 1
            while stack:
                node, it = stack[-1]
                advanced = False
                for nxt in it:
                    nxt = int(nxt)
                    if nxt == node:
                        continue
                    if color[nxt] == 1:
                        raise EvalError(
                            "rbac: سلسله‌مراتب نقش‌ها چرخه دارد")
                    if color[nxt] == 0:
                        color[nxt] = 1
                        stack.append(
                            (nxt, iter(np.flatnonzero(h[nxt]))))
                        advanced = True
                        break
                if not advanced:
                    color[node] = 2
                    stack.pop()
        reach = (h > 0) | np.eye(n, dtype=bool)
        # Warshall, n bounded by the matrix the caller supplied.
        if n > 2000:
            raise EvalError("rbac: شمار نقش‌ها بیش از اندازه است")
        for k in range(n):
            reach |= reach[:, [k]] & reach[[k], :]
        return reach.astype(float)

    def rbac_inputs(a, need_grants):
        u = binary(a[1], "U")
        h = binary(a[2], "H")
        if h.shape[0] != h.shape[1]:
            raise EvalError("rbac: H مربعی است (نقش در نقش)")
        if u.shape[1] != h.shape[0]:
            raise EvalError(
                "rbac: ستون‌های U با نقش‌های H هم‌شمارند")
        g = None
        if need_grants:
            g = binary(a[3], "G")
            if g.shape[0] != h.shape[0]:
                raise EvalError(
                    "rbac: سطرهای G با نقش‌ها هم‌شمارند")
        return u, h, g

    def rbac(it, a):
        if not a:
            raise EvalError(
                "rbac عمل می‌خواهد: info = rbac('effective', "
                "U, H, G)")
        action = text(a[0], "عمل", "rbac").strip().lower()
        if action == "effective":
            if len(a) != 4:
                raise EvalError(
                    "rbac: effective سه ماتریس U و H و G "
                    "می‌خواهد")
            u, h, g = rbac_inputs(a, True)
            cl = closure(h)
            eff_roles = ((u @ cl) > 0).astype(float)
            perms = ((eff_roles @ g) > 0).astype(float)
            fields = ["perms", "effectiveRoles", "roleClosure",
                      "nUsers", "nRoles", "nPerms"]
            row = {"perms": perms, "effectiveRoles": eff_roles,
                   "roleClosure": cl, "nUsers": num(u.shape[0]),
                   "nRoles": num(h.shape[0]),
                   "nPerms": num(g.shape[1])}
            return StructArray(fields, [[row]])
        if action == "check":
            if len(a) != 6:
                raise EvalError(
                    "rbac: check ماتریس‌های U و H و G و نمایهٔ "
                    "کاربر و مجوز می‌خواهد")
            u, h, g = rbac_inputs(a, True)
            try:
                user = float(H["scalar"](a[4]))
                perm = float(H["scalar"](a[5]))
            except EvalError:
                raise EvalError(
                    "rbac: نمایه‌ها عدد صحیح‌اند") from None
            if user != int(user) or not 1 <= user <= u.shape[0] \
                    or perm != int(perm) \
                    or not 1 <= perm <= g.shape[1]:
                raise EvalError("rbac: نمایه بیرون از بازه است")
            eff = ((u @ closure(h)) > 0).astype(float)
            allowed = (eff @ g)[int(user) - 1, int(perm) - 1] > 0
            return H["logical_scalar"](bool(allowed))
        if action == "sod":
            if len(a) != 4:
                raise EvalError(
                    "rbac: sod ماتریس‌های U و H و جفت‌های "
                    "متعارض می‌خواهد")
            u, h, _ = rbac_inputs(a, False)
            pairs = matrix(a[3], "pairs", "rbac")
            if pairs.shape[1] != 2:
                raise EvalError(
                    "rbac: pairs ماتریس m در 2 نمایهٔ نقش است")
            n = h.shape[0]
            if np.any(pairs != np.round(pairs)) or \
                    np.any(pairs < 1) or np.any(pairs > n) or \
                    np.any(pairs[:, 0] == pairs[:, 1]):
                raise EvalError(
                    "rbac: هر جفت دو نقش متمایز در بازه است")
            eff = ((u @ closure(h)) > 0)
            violations = []
            for user in range(u.shape[0]):
                for r1, r2 in pairs:
                    if eff[user, int(r1) - 1] and \
                            eff[user, int(r2) - 1]:
                        violations.append(
                            [user + 1, int(r1), int(r2)])
            mat = np.array(violations, dtype=float) \
                if violations else np.zeros((0, 3))
            fields = ["violations", "count"]
            row = {"violations": mat,
                   "count": num(len(violations))}
            return StructArray(fields, [[row]])
        raise EvalError(
            "rbac: عمل یکی از 'effective' و 'check' و 'sod' است")

    _OPS = {
        1: lambda x, v: x == v,
        2: lambda x, v: x != v,
        3: lambda x, v: x < v,
        4: lambda x, v: x <= v,
        5: lambda x, v: x > v,
        6: lambda x, v: x >= v,
    }

    def abac(it, a):
        if not a:
            raise EvalError(
                "abac عمل می‌خواهد: info = abac('evaluate', "
                "attrs, rules)")
        action = text(a[0], "عمل", "abac").strip().lower()
        if action != "evaluate":
            raise EvalError("abac: تنها عمل 'evaluate' است")
        if not 3 <= len(a) <= 4:
            raise EvalError(
                "abac: evaluate ویژگی‌ها و قواعد و الگوریتم "
                "ترکیب اختیاری می‌خواهد")
        attrs = matrix(a[1], "attrs", "abac")
        if min(attrs.shape) != 1:
            raise EvalError("abac: attrs بردار ویژگی‌هاست")
        attrs = attrs.ravel()
        rules = matrix(a[2], "rules", "abac")
        if rules.shape[1] != 5:
            raise EvalError(
                "abac: هر سطر rules پنج ستون دارد: [ruleId, "
                "effect, attrIdx, op, value]")
        if rules.shape[0] > 100000:
            raise EvalError("abac: قواعد بیش از اندازه‌اند")
        combining = "deny-overrides"
        if len(a) == 4:
            combining = text(a[3], "combining", "abac") \
                .strip().lower()
            if combining not in ("deny-overrides",
                                 "permit-overrides",
                                 "first-applicable"):
                raise EvalError(
                    "abac: الگوریتم ترکیب یکی از "
                    "'deny-overrides' و 'permit-overrides' و "
                    "'first-applicable' است")
        # Group conditions by rule, preserving first-seen order.
        order = []
        grouped = {}
        for row in rules:
            rid, effect, attr_idx, op, value = row
            if rid != int(rid) or rid < 1:
                raise EvalError("abac: ruleId عدد صحیح مثبت است")
            if effect not in (0.0, 1.0):
                raise EvalError(
                    "abac: effect یک (Permit) یا صفر (Deny) است")
            if attr_idx != int(attr_idx) or \
                    not 1 <= attr_idx <= attrs.size:
                raise EvalError(
                    "abac: attrIdx نمایهٔ ویژگی در بازه است")
            if op != int(op) or int(op) not in _OPS:
                raise EvalError(
                    "abac: op میان 1 تا 6 است (== و ~= و < و "
                    "<= و > و >=)")
            rid = int(rid)
            if rid not in grouped:
                grouped[rid] = (effect, [])
                order.append(rid)
            elif grouped[rid][0] != effect:
                raise EvalError(
                    "abac: همهٔ شرط‌های یک قاعده effect یکسان "
                    "دارند")
            grouped[rid][1].append(
                (int(attr_idx) - 1, int(op), value))
        matched = []
        for rid in order:
            effect, conds = grouped[rid]
            if all(_OPS[op](attrs[i], v) for i, op, v in conds):
                matched.append((rid, effect))
        if not matched:
            decision, permit = "NotApplicable", 0
        elif combining == "deny-overrides":
            permit = 0 if any(e == 0 for _, e in matched) else 1
            decision = "Permit" if permit else "Deny"
        elif combining == "permit-overrides":
            permit = 1 if any(e == 1 for _, e in matched) else 0
            decision = "Permit" if permit else "Deny"
        else:
            permit = int(matched[0][1])
            decision = "Permit" if permit else "Deny"
        fields = ["decision", "permit", "matchedRules",
                  "combining"]
        row = {"decision": decision, "permit": num(permit),
               "matchedRules": np.array(
                   [[rid for rid, _ in matched]], dtype=float)
               if matched else np.zeros((1, 0)),
               "combining": combining}
        return StructArray(fields, [[row]])

    cat = "رمزنگاری و امنیت داده"
    return {
        "rbac": (
            rbac,
            "info = rbac('effective', U, H, G) / ok = "
            "rbac('check', U, H, G, user, perm) / info = "
            "rbac('sod', U, H, pairs)\n"
            "کنترل دسترسی نقش‌محور با ماتریس‌های دودویی: U تخصیص "
            "کاربر به نقش، H ارث‌بری نقش از نقش (H(i,j)=1 یعنی "
            "نقش i از j ارث می‌برد؛ چرخه خطاست) و G اعطای مجوز "
            "به نقش. مجوز مؤثر از بستار تراگذری ارث‌بری می‌گذرد "
            "و sod نقض تفکیک وظایف را با ارث‌بری هم می‌گیرد، "
            "همان جایی که وارسی تخصیص مستقیم نمی‌بیند.\n"
            "مثال: U = [1 0 0; 0 1 0]; H = [0 1 0; 0 0 1; "
            "0 0 0]; G = [0 0; 1 0; 0 1]; "
            "info = rbac('effective', U, H, G);",
            (-1, 1), cat),
        "abac": (
            abac,
            "info = abac('evaluate', attrs, rules, "
            "'deny-overrides')\n"
            "کنترل دسترسی ویژگی‌محور: attrs بردار ویژگی‌های "
            "فاعل و منبع و محیط است و هر سطر rules یک شرط "
            "[ruleId, effect, attrIdx, op, value] است (effect "
            "یک Permit و صفر Deny؛ op از 1 تا 6 برابر == و ~= "
            "و < و <= و > و >=)؛ قاعده وقتی می‌خورد که همهٔ "
            "شرط‌هایش برقرار باشند. ترکیب deny-overrides "
            "(پیش‌فرض) یا permit-overrides یا "
            "first-applicable است و نخوردن هیچ قاعده‌ای "
            "NotApplicable می‌دهد که باید رد شمرده شود.\n"
            "مثال: attrs = [3 9 1]; rules = [1 1 1 6 2; "
            "1 1 3 1 1; 2 0 2 5 17]; "
            "info = abac('evaluate', attrs, rules);",
            (-1, 1), cat),
    }
