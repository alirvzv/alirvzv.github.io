"""Phase 566: bom2 -- bill of materials explosion and cost rollup.

bom(i,j) = units of item j per unit of item i.  Gross requirements
for a demand vector are solved exactly as (I - B') gross = demand
(with scrap inflation per component), rolled-up unit costs as
(I - B) rolled = own cost, cumulative lead times by longest path,
where-used by the transposed structure, low-level codes by iterative
relaxation (cycles are an error, never a hang), and an indented
explosion tree (iterative DFS, row-capped) for reporting.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "جعبه‌ابزار مهندسی صنایع"
    OPTS = ["Demand", "UnitCost", "Scrap", "LeadTime"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"bom2: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"bom2: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"bom2: {what} ماتریس متناهی ناتهی است")
        return a

    def bom2(it, a):
        if len(a) < 1:
            raise EvalError("bom2: [gross, info] = bom2(bom, 'Demand', d, "
                            "'UnitCost', c)")
        bom = mat(a[0], "bom")
        n = bom.shape[0]
        if bom.shape != (n, n):
            raise EvalError("bom2: bom ماتریس مربعی است")
        if n > 500:
            raise EvalError("bom2: حداکثر 500 کالا")
        if np.any(bom < 0) or np.any(np.diag(bom) != 0):
            raise EvalError("bom2: ضرایب bom نامنفی و قطرش صفر است")
        opts = H["name_value"]("bom2", list(a[1:]), OPTS)

        def vec(name, default):
            if name not in opts:
                return np.full(n, float(default))
            v = mat(opts[name], name).ravel()
            if v.size == 1:
                return np.full(n, float(v[0]))
            if v.size != n:
                raise EvalError(f"bom2: {name} اسکالر یا بردار {n} کالایی است")
            return v

        demand = vec("Demand", 0.0)
        if "Demand" not in opts:
            demand = np.where(np.all(bom == 0, axis=0), 0.0, 0.0)
            roots = np.flatnonzero(~np.any(bom > 0, axis=0))
            demand[roots] = 1.0       # one unit of each end item
        own = vec("UnitCost", 0.0)
        scrap = vec("Scrap", 0.0)
        lead = vec("LeadTime", 0.0)
        if np.any(demand < 0) or np.any(own < 0) or np.any(lead < 0):
            raise EvalError("bom2: Demand و UnitCost و LeadTime نامنفی‌اند")
        if np.any((scrap < 0) | (scrap >= 1)):
            raise EvalError("bom2: Scrap کسر ضایعات میان 0 و کمتر از 1 است")

        # Low-level codes; a cycle keeps relaxing forever -> error.
        llc = np.zeros(n, dtype=int)
        for _ in range(n + 1):
            moved = False
            for i in range(n):
                for j in np.flatnonzero(bom[i] > 0):
                    if llc[j] < llc[i] + 1:
                        llc[j] = llc[i] + 1
                        moved = True
            if not moved:
                break
        if llc.max() >= n:
            raise EvalError("bom2: bom چرخه دارد؛ درخت محصول باید بی‌چرخه باشد")

        eff = bom / (1 - scrap)[None, :]     # scrap-inflated usage
        gross = np.linalg.solve(np.eye(n) - eff.T, demand)
        rolled = np.linalg.solve(np.eye(n) - eff, own)
        # Cumulative (longest-path) lead time, deepest items first.
        cum_lead = lead.copy()
        for i in np.argsort(-llc, kind="stable"):
            kids = np.flatnonzero(bom[i] > 0)
            if kids.size:
                cum_lead[i] = lead[i] + float(cum_lead[kids].max())
        where_used = (bom > 0).T.astype(float)
        parents = where_used.sum(axis=1)
        children = (bom > 0).sum(axis=1).astype(float)

        # Indented tree: iterative DFS from demanded roots.
        rows = []
        cap = 10000
        stack = [(int(r), 0, 0, 1.0, float(demand[r]))
                 for r in np.flatnonzero(demand > 0)[::-1]]
        while stack and len(rows) < cap:
            item, level, parent, qty_per, cum_qty = stack.pop()
            rows.append([item + 1, level + 1, parent, qty_per, cum_qty])
            for j in np.flatnonzero(bom[item] > 0)[::-1]:
                stack.append((int(j), level + 1, item + 1,
                              float(eff[item, j]),
                              cum_qty * float(eff[item, j])))
        tree = np.array(rows, dtype=float) if rows else np.zeros((0, 5))
        total_cost = float(np.dot(demand, rolled))
        fields = ["rolledCost", "lowLevel", "cumulativeLeadTime",
                  "whereUsed", "parentCount", "childCount", "tree",
                  "totalCost", "treeTruncated"]
        info = H["StructArray"](fields, [[{
            "rolledCost": rolled.reshape(1, -1),
            "lowLevel": (llc + 1).reshape(1, -1).astype(float),
            "cumulativeLeadTime": cum_lead.reshape(1, -1),
            "whereUsed": where_used,
            "parentCount": parents.reshape(1, -1),
            "childCount": children.reshape(1, -1),
            "tree": tree,
            "totalCost": np.array([[total_cost]]),
            "treeTruncated": H["logical_scalar"](bool(stack)),
        }]])
        return H["multi_out"](it, [gross.reshape(1, -1), info])

    help_text = (
        "[gross, info] = bom2(bom, 'Demand', d, 'UnitCost', c, 'Scrap', s, 'LeadTime', l)\n"
        "درخت محصول و انفجار نیاز: bom(i,j) شمار واحد کالای j در هر واحد کالای i است. gross نیاز "
        "ناخالص کل هر کالا برای تقاضای d است (حل دقیق (I-B')gross=d با بادکردن ضایعات Scrap هر جزء؛ "
        "بی Demand یک واحد از هر کالای نهایی خواسته می‌شود). info هزینهٔ انباشتهٔ هر واحد rolledCost "
        "(هزینهٔ خود کالا به‌علاوهٔ اجزا)، کد سطح پایین lowLevel، زمان پیشبرد انباشتهٔ طولانی‌ترین مسیر "
        "cumulativeLeadTime، ماتریس محل مصرف whereUsed و شمار والد و فرزند، درخت دندانه‌دار انفجار "
        "tree با سطرهای [item level parent qtyPer cumulativeQty] و هزینهٔ کل تقاضا totalCost است. "
        "چرخه در bom خطاست.\n"
        "مثال: [gross, info] = bom2([0 2 3; 0 0 4; 0 0 0], 'Demand', [10 0 0], 'UnitCost', [5 2 1], 'LeadTime', [1 2 3])")
    return {"bom2": (bom2, help_text, (-1, 2), CAT)}
