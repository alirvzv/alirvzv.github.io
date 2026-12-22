"""Phase 747: Spark-like lazy RDD pipeline (spark_like).

A numeric dataset is partitioned round-robin across partitions and
a chain of transformations is recorded as lineage (a DAG of stages)
without touching data; only the final action materialises it, stage
by stage, partition by partition.  Narrow transformations (map,
filter, flatMap) stay inside partitions; wide ones (distinct, sort)
force a shuffle whose moved element count is reported.  Stage
syntax: 'map:+1' 'map:*2' 'map:^2' 'map:abs' 'map:neg',
'filter:>0' 'filter:<=3' 'filter:even' 'filter:odd',
'flatmap:dup', 'distinct', 'sort', 'sort:desc', and a terminal
'reduce:sum' / 'reduce:prod' / 'reduce:min' / 'reduce:max' /
'count' action.  Without a terminal action the result is the
collected vector.
"""
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def rowvec(xs):
        return np.array([list(xs)], dtype=float) if xs else \
            np.empty((1, 0))

    def stages_of(v):
        if isinstance(v, CellArray):
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))] if v.data else []
            out = []
            for it in items:
                t = H["text_of"](it)
                if t is None:
                    raise EvalError("spark_like: هر مرحله رشته است")
                out.append(t.strip().lower())
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t.strip().lower()]
        raise EvalError("spark_like: مراحل آرایهٔ سلولی رشته‌ها "
                        "هستند: {'filter:>0', 'map:*2'}")

    NUM = r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"

    def parse_stage(s):
        m = re.fullmatch(r"map:([+\-*/^])(" + NUM + r")", s)
        if m:
            op, c = m.group(1), float(m.group(2))
            if op == "/" and c == 0:
                raise EvalError("spark_like: تقسیم بر صفر در map")
            fn = {"+": lambda x: x + c, "-": lambda x: x - c,
                  "*": lambda x: x * c, "/": lambda x: x / c,
                  "^": lambda x: x ** c}[op]
            return ("map", fn, False)
        if s in ("map:abs", "map:neg", "map:sqrt"):
            fn = {"map:abs": abs, "map:neg": lambda x: -x,
                  "map:sqrt": lambda x: x ** 0.5 if x >= 0
                  else float("nan")}[s]
            return ("map", fn, False)
        m = re.fullmatch(r"filter:(>=|<=|>|<|==|!=)(" + NUM + r")", s)
        if m:
            op, c = m.group(1), float(m.group(2))
            fn = {">": lambda x: x > c, "<": lambda x: x < c,
                  ">=": lambda x: x >= c, "<=": lambda x: x <= c,
                  "==": lambda x: x == c, "!=": lambda x: x != c}[op]
            return ("filter", fn, False)
        if s in ("filter:even", "filter:odd"):
            want = 0 if s.endswith("even") else 1
            return ("filter",
                    lambda x: float(x).is_integer()
                    and int(x) % 2 == want, False)
        if s == "flatmap:dup":
            return ("flatmap", lambda x: [x, x], False)
        if s == "distinct":
            return ("distinct", None, True)
        if s in ("sort", "sort:asc", "sort:desc"):
            return ("sort", s.endswith("desc"), True)
        if s in ("reduce:sum", "reduce:prod", "reduce:min",
                 "reduce:max", "count"):
            return ("action", s, False)
        raise EvalError(f"spark_like: مرحلهٔ ناشناخته '{s}'؛ نمونه‌ها: "
                        "'map:*2' و 'filter:>0' و 'distinct' و 'sort' "
                        "و 'reduce:sum'")

    def spark_like(it, a):
        if len(a) not in (2, 3):
            raise EvalError("spark_like داده، مراحل و شمار پارتیشن "
                            "می‌خواهد: out = spark_like([1 2 3 4], "
                            "{'filter:even', 'map:*10'}, 2)")
        try:
            arr = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("spark_like: داده بردار عددی است") \
                from None
        data = [float(x) for x in arr.ravel(order="F")]
        if not data:
            raise EvalError("spark_like: داده تهی است")
        if len(data) > 100000:
            raise EvalError("spark_like: بیش از 100000 عنصر پذیرفته "
                            "نمی‌شود")
        if not all(np.isfinite(data)):
            raise EvalError("spark_like: داده باید متناهی باشد")
        stage_txt = stages_of(a[1])
        if not stage_txt:
            raise EvalError("spark_like: دست‌کم یک مرحله لازم است")
        n_part = 2
        if len(a) == 3:
            try:
                n_part = float(H["scalar"](a[2]))
            except EvalError:
                raise EvalError("spark_like: شمار پارتیشن عدد صحیح "
                                "مثبت است") from None
            if n_part != int(n_part) or not 1 <= n_part <= 1024:
                raise EvalError("spark_like: شمار پارتیشن میان 1 و "
                                "1024 است")
            n_part = int(n_part)
        parsed = [parse_stage(s) for s in stage_txt]
        for i, (kind, _, _) in enumerate(parsed):
            if kind == "action" and i != len(parsed) - 1:
                raise EvalError("spark_like: کنش پایانی (reduce/count) "
                                "فقط مرحلهٔ آخر است")

        # Lineage is built first (lazy); execution follows.
        parts = [[] for _ in range(n_part)]
        for i, x in enumerate(data):
            parts[i % n_part].append(x)
        stage_counts = []
        shuffle_elems = 0
        shuffles = 0
        action = "collect"
        result = None
        for kind, fn, wide in parsed:
            if kind == "map":
                parts = [[fn(x) for x in p] for p in parts]
            elif kind == "filter":
                parts = [[x for x in p if fn(x)] for p in parts]
            elif kind == "flatmap":
                parts = [[y for x in p for y in fn(x)] for p in parts]
            elif kind == "distinct":
                flat = [x for p in parts for x in p]
                shuffle_elems += len(flat)
                shuffles += 1
                seen = sorted(set(flat))
                parts = [[] for _ in range(n_part)]
                for i, x in enumerate(seen):
                    parts[i % n_part].append(x)
            elif kind == "sort":
                flat = sorted((x for p in parts for x in p),
                              reverse=fn)
                shuffle_elems += len(flat)
                shuffles += 1
                # Range partitioning: contiguous sorted chunks.
                chunk = -(-len(flat) // n_part) if flat else 0
                parts = [flat[i * chunk:(i + 1) * chunk]
                         for i in range(n_part)]
            elif kind == "action":
                action = fn
                flat = [x for p in parts for x in p]
                if fn == "count":
                    result = float(len(flat))
                elif not flat:
                    raise EvalError("spark_like: reduce روی مجموعهٔ "
                                    "تهی تعریف نشده است")
                elif fn == "reduce:sum":
                    result = float(sum(flat))
                elif fn == "reduce:prod":
                    r = 1.0
                    for x in flat:
                        r *= x
                    result = r
                elif fn == "reduce:min":
                    result = float(min(flat))
                else:
                    result = float(max(flat))
            stage_counts.append(sum(len(p) for p in parts))

        collected = [x for p in parts for x in p]
        fields = ["result", "collected", "action", "lineage",
                  "stageCounts", "partitionSizes", "nPartitions",
                  "shuffles", "shuffleElements", "inputCount"]
        row = {
            "result": num(result) if result is not None
            else rowvec(collected),
            "collected": rowvec(collected),
            "action": action,
            "lineage": CellArray([[s for s in stage_txt]]),
            "stageCounts": rowvec(stage_counts),
            "partitionSizes": rowvec([len(p) for p in parts]),
            "nPartitions": num(n_part),
            "shuffles": num(shuffles),
            "shuffleElements": num(shuffle_elems),
            "inputCount": num(len(data)),
        }
        return StructArray(fields, [[row]])

    return {"spark_like": (
        spark_like,
        "out = spark_like(data, stages, nPartitions)\n"
        "خط لولهٔ تنبل به سبک Spark: داده گرداگرد پارتیشن‌ها پخش "
        "می‌شود، تبدیل‌ها نخست فقط به صورت تبار (lineage) ثبت و با "
        "کنش پایانی اجرا می‌شوند؛ تبدیل‌های باریک (map و filter و "
        "flatmap) درون پارتیشن می‌مانند و تبدیل‌های پهن (distinct و "
        "sort) شافل می‌خواهند که شمار عناصر جابه‌جاشده‌اش گزارش "
        "می‌شود. مرحله‌ها مانند 'map:*2' و 'filter:>0' و "
        "'filter:even' و 'sort:desc' و کنش پایانی 'reduce:sum' یا "
        "'count' هستند؛ بی کنش پایانی، نتیجه گردآوری (collect) است.\n"
        "مثال: out = spark_like([1 2 3 4 5 6], {'filter:even', "
        "'map:*10', 'reduce:sum'}, 2);",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
