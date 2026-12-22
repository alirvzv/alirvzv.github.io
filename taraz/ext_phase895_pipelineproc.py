"""Phase 895: processing pipeline (pipelineproc).

A flow-shop pipeline: nItems items pass through stages with the
given per-item stage times, one item per stage at a time, in
order.  Item i leaves stage s at max(its own exit from stage
s-1, the previous item's exit from stage s) plus the stage time,
which yields the exact finish matrix, the bottleneck stage, the
steady-state interval and the speedup over purely serial
processing.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def pipelineproc(it, a):
        if len(a) != 2:
            raise EvalError(
                "pipelineproc دو ورودی می‌خواهد: "
                "[makespan, info] = pipelineproc(stageTimes, "
                "nItems)")
        if H["text_of"](a[0]) is not None:
            raise EvalError(
                "pipelineproc: stageTimes بردار عددی است")
        arr = H["as_array"](a[0])
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(
                    "pipelineproc: stageTimes مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(
                "pipelineproc: stageTimes بردار ناتهی است")
        stage_times = arr.ravel()
        if not np.all(np.isfinite(stage_times)):
            raise EvalError(
                "pipelineproc: stageTimes متناهی است")
        if np.any(stage_times <= 0):
            raise EvalError(
                "pipelineproc: زمان هر مرحله مثبت است")
        if stage_times.size > 1000:
            raise EvalError(
                "pipelineproc: مرحله‌ها بیش از اندازه‌اند")
        try:
            nv = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError(
                "pipelineproc: nItems عدد صحیح است") from None
        if nv != int(nv) or not 1 <= nv <= 100000:
            raise EvalError(
                "pipelineproc: nItems میان 1 و 100000 است")
        n_items = int(nv)
        n_stages = stage_times.size
        if n_items * n_stages > 1000000:
            raise EvalError(
                "pipelineproc: حاصل‌ضرب اقلام و مرحله‌ها بیش از "
                "اندازه است")
        finish = np.zeros((n_items, n_stages))
        for i in range(n_items):
            for s in range(n_stages):
                ready_item = finish[i, s - 1] if s else 0.0
                ready_stage = finish[i - 1, s] if i else 0.0
                finish[i, s] = max(ready_item, ready_stage) \
                    + stage_times[s]
        makespan = float(finish[-1, -1])
        latency = float(stage_times.sum())
        bottleneck = int(np.argmax(stage_times))
        serial_time = n_items * latency
        fields = ["finishTimes", "bottleneck", "bottleneckTime",
                  "latency", "throughput", "serialTime", "speedup",
                  "stageUtilization", "stageIdle",
                  "steadyInterval", "nItems", "nStages"]
        row = {
            "finishTimes": finish,
            "bottleneck": num(bottleneck + 1),
            "bottleneckTime": num(stage_times[bottleneck]),
            "latency": num(latency),
            "throughput": num(n_items / makespan),
            "serialTime": num(serial_time),
            "speedup": num(serial_time / makespan),
            "stageUtilization": np.array(
                [n_items * stage_times / makespan]),
            "stageIdle": np.array(
                [makespan - n_items * stage_times]),
            "steadyInterval": num(stage_times[bottleneck]),
            "nItems": num(n_items),
            "nStages": num(n_stages),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(makespan), info])

    return {
        "pipelineproc": (
            pipelineproc,
            "[makespan, info] = pipelineproc(stageTimes, nItems)\n"
            "خط لولهٔ پردازش: nItems قلم از مرحله‌هایی با زمان‌های "
            "stageTimes می‌گذرند، هر مرحله در هر لحظه یک قلم و به "
            "ترتیب. خروج قلم i از مرحلهٔ s برابر بیشینهٔ خروج "
            "خودش از مرحلهٔ پیش و خروج قلم پیش از همین مرحله، "
            "به‌علاوهٔ زمان مرحله است؛ از این رو ماتریس دقیق "
            "پایان‌ها، مرحلهٔ گلوگاه، فاصلهٔ حالت پایدار و شتاب "
            "نسبت به پردازش کاملاً سری در info می‌آید.\n"
            "مثال: [makespan, info] = pipelineproc([2 3 1], 4)",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
