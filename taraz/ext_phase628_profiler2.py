"""Phase 628: profiler analysis and function coverage.

The core profile records per-function calls/total/self time and
caller edges; this phase analyses that recording: a sorted report
(profileReport), the top self-time hotspots with cumulative share,
the call graph as plain structs, a timing-distribution benchmark,
and function-level coverage (which defined user functions actually
ran while profiling).
"""
import statistics
import time


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def cellstr(names):
        names = list(names)
        return CellArray([[n] for n in names]) if names \
            else CellArray([])

    def sorted_rows(it):
        data = it._profile_data
        total_self = sum(v[2] for v in data.values())
        rows = []
        for name, (calls, total, self_time) in data.items():
            rows.append({
                "FunctionName": name,
                "NumCalls": num(calls),
                "TotalTime": num(total),
                "SelfTime": num(self_time),
                "SelfPercent": num(100.0 * self_time / total_self
                                   if total_self > 0 else 0.0),
                "AvgTime": num(total / calls if calls else 0.0),
                "_self": self_time,
            })
        rows.sort(key=lambda r: -r["_self"])
        for r in rows:
            del r["_self"]
        return rows, total_self

    TABLE_FIELDS = ["FunctionName", "NumCalls", "TotalTime",
                    "SelfTime", "SelfPercent", "AvgTime"]

    def need_data(fname, it):
        if not it._profile_data:
            raise EvalError(
                f"{fname}: دادهٔ پروفایل نیست؛ نخست profile on و "
                "اجرای کد و profile off")

    def profile_report(it, a):
        if a:
            raise EvalError(
                "profileReport ورودی نمی‌گیرد: s = profileReport()")
        need_data("profileReport", it)
        rows, total_self = sorted_rows(it)
        fields = ["TotalCalls", "FunctionCount", "TotalSelfTime",
                  "TopFunction", "Table"]
        row = {
            "TotalCalls": num(sum(int(r["NumCalls"].ravel()[0])
                                  for r in rows)),
            "FunctionCount": num(len(rows)),
            "TotalSelfTime": num(total_self),
            "TopFunction": rows[0]["FunctionName"] if rows else "",
            "Table": StructArray(TABLE_FIELDS, [[r] for r in rows]),
        }
        return StructArray(fields, [[row]])

    def hotspots(it, a):
        if len(a) > 1:
            raise EvalError(
                "hotspots حداکثر یک ورودی می‌خواهد: t = hotspots(5)")
        need_data("hotspots", it)
        n = int(H["scalar"](a[0])) if a else 5
        if n < 1:
            raise EvalError("hotspots: n دست‌کم 1 است")
        rows, _ = sorted_rows(it)
        fields = ["Rank", "FunctionName", "NumCalls", "SelfTime",
                  "SelfPercent", "CumulativePercent"]
        out = []
        cumulative = 0.0
        for i, r in enumerate(rows[:n]):
            cumulative += float(r["SelfPercent"].ravel()[0])
            out.append({
                "Rank": num(i + 1),
                "FunctionName": r["FunctionName"],
                "NumCalls": r["NumCalls"],
                "SelfTime": r["SelfTime"],
                "SelfPercent": r["SelfPercent"],
                "CumulativePercent": num(min(cumulative, 100.0)),
            })
        return StructArray(fields, [[r] for r in out])

    def call_graph(it, a):
        if a:
            raise EvalError("callGraph ورودی نمی‌گیرد: g = callGraph()")
        need_data("callGraph", it)
        node_fields = ["Name", "NumCalls", "TotalTime", "SelfTime"]
        node_rows = [{
            "Name": name,
            "NumCalls": num(calls),
            "TotalTime": num(total),
            "SelfTime": num(self_time),
        } for name, (calls, total, self_time)
            in sorted(it._profile_data.items())]
        edge_fields = ["Caller", "Callee", "NumCalls", "TotalTime"]
        edge_rows = [{
            "Caller": parent if parent is not None else "<root>",
            "Callee": name,
            "NumCalls": num(calls),
            "TotalTime": num(total),
        } for (parent, name), (calls, total)
            in sorted(it._profile_edges.items(),
                      key=lambda kv: (str(kv[0][0]), kv[0][1]))]
        fields = ["Nodes", "Edges", "NodeCount", "EdgeCount"]
        row = {
            "Nodes": StructArray(node_fields, [[r] for r in node_rows]),
            "Edges": StructArray(edge_fields, [[r] for r in edge_rows]),
            "NodeCount": num(len(node_rows)),
            "EdgeCount": num(len(edge_rows)),
        }
        return StructArray(fields, [[row]])

    def benchmark(it, a):
        if not a or type(a[0]).__name__ != "FunctionHandle":
            raise EvalError(
                "benchmark دستگیرهٔ بی‌ورودی می‌خواهد: "
                "s = benchmark(@() f())")
        opts = H["name_value"]("benchmark", list(a[1:]),
                               ["Warmup", "Repeats"]) if len(a) > 1 \
            else {}
        warmup = int(H["scalar"](opts["Warmup"])) \
            if "Warmup" in opts else 1
        repeats = int(H["scalar"](opts["Repeats"])) \
            if "Repeats" in opts else 10
        if not 0 <= warmup <= 1000:
            raise EvalError("benchmark: Warmup میان 0 و 1000 است")
        if not 1 <= repeats <= 10000:
            raise EvalError("benchmark: Repeats میان 1 و 10000 است")
        for _ in range(warmup):
            it.call_handle(a[0], [], 0)
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            it.call_handle(a[0], [], 0)
            times.append(time.perf_counter() - start)
        fields = ["Median", "Mean", "Min", "Max", "Std", "Repeats",
                  "Times"]
        row = {
            "Median": num(statistics.median(times)),
            "Mean": num(statistics.fmean(times)),
            "Min": num(min(times)),
            "Max": num(max(times)),
            "Std": num(statistics.pstdev(times) if repeats > 1
                       else 0.0),
            "Repeats": num(repeats),
            "Times": np.array([times], dtype=float),
        }
        return StructArray(fields, [[row]])

    def function_coverage(it, a):
        if a:
            raise EvalError(
                "functionCoverage ورودی نمی‌گیرد: "
                "s = functionCoverage()")
        defined = sorted(it.functions)
        called = [name for name in defined
                  if name in it._profile_data]
        uncalled = [name for name in defined
                    if name not in it._profile_data]
        fields = ["Defined", "Called", "Uncalled", "DefinedCount",
                  "CalledCount", "CoveragePercent"]
        row = {
            "Defined": cellstr(defined),
            "Called": cellstr(called),
            "Uncalled": cellstr(uncalled),
            "DefinedCount": num(len(defined)),
            "CalledCount": num(len(called)),
            "CoveragePercent": num(
                100.0 * len(called) / len(defined) if defined else 0.0),
        }
        return StructArray(fields, [[row]])

    demo = "profile on; x = sqrt(4); profile off; "
    return {
        "profileReport": (
            profile_report,
            "s = profileReport()\n"
            "گزارش پروفایل ثبت‌شده: شمار کل فراخوانی و تابع‌ها، زمان "
            "خود کل، کندترین تابع (TopFunction) و Table مرتب‌شده با "
            "زمان خود (FunctionName و NumCalls و TotalTime و SelfTime "
            "و SelfPercent و AvgTime). نخست profile on لازم است.\n"
            f"مثال: {demo}s = profileReport()",
            (0, 1), "سرعت و پروفایل"),
        "hotspots": (
            hotspots,
            "t = hotspots(n)\n"
            "n تابع با بیشترین زمان خود، با رتبه و سهم درصدی و سهم "
            "انباشته (CumulativePercent)؛ پیش‌فرض n=5.\n"
            f"مثال: {demo}t = hotspots(3)",
            (-1, 1), "سرعت و پروفایل"),
        "callGraph": (
            call_graph,
            "g = callGraph()\n"
            "گراف فراخوانی پروفایل‌شده: g.Nodes (Name و NumCalls و "
            "TotalTime و SelfTime) و g.Edges (Caller و Callee و "
            "NumCalls و TotalTime)؛ صدازنندهٔ ریشه '<root>' است.\n"
            f"مثال: {demo}g = callGraph()",
            (0, 1), "سرعت و پروفایل"),
        "benchmark": (
            benchmark,
            "s = benchmark(@() f() [, 'Warmup', w, 'Repeats', r])\n"
            "توزیع زمان فراخوانی: پس از گرم‌کردن، r بار زمان‌گیری و "
            "Median و Mean و Min و Max و Std و بردار Times به ثانیه؛ "
            "پیش‌فرض Warmup=1 و Repeats=10.\n"
            "مثال: s = benchmark(@() sqrt(2), 'Repeats', 5)",
            (-1, 1), "سرعت و پروفایل"),
        "functionCoverage": (
            function_coverage,
            "s = functionCoverage()\n"
            "پوشش در سطح تابع: تابع‌های کاربر تعریف‌شده، آن‌هایی که "
            "هنگام روشن‌بودن پروفایل صدا زده شدند و آن‌هایی که نشدند، "
            "با درصد پوشش. پوشش خطی نیست و به profile on هنگام اجرا "
            "نیاز دارد.\n"
            "مثال: function y = f(x); y = x*2; end; profile on; "
            "y = f(3); profile off; s = functionCoverage()",
            (0, 1), "سرعت و پروفایل"),
    }
