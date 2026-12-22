"""Phase 885: bottleneck diagnosis with Amdahl's law (bottleneck).

Given per-stage times, bottleneck finds the critical stage and
answers the two questions that matter before optimizing: how
much faster would the whole run be if this stage vanished
(1/(1-share)) or halved (1/(1-share/2))?  A stage with 10%
share caps the total gain at 1.11x no matter how heroic the
optimization -- Amdahl's law as a decision tool.  Shares, the
descending order and cumulative shares are all reported.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def bottleneck(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "bottleneck زمان مرحله‌ها می‌خواهد: "
                "[idx, info] = bottleneck([50 30 20])")
        if H["text_of"](a[0]) is not None:
            raise EvalError("bottleneck: زمان‌ها بردار عددی‌اند")
        arr = H["as_array"](a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError("bottleneck: زمان‌ها بردار ناتهی‌اند")
        if arr.size > 100000:
            raise EvalError("bottleneck: مرحله‌ها بیش از اندازه‌اند")
        if np.iscomplexobj(arr) and np.any(arr.imag != 0):
            raise EvalError("bottleneck: زمان‌ها حقیقی‌اند")
        times = np.asarray(arr, dtype=float).ravel()
        if not np.all(np.isfinite(times)) or np.any(times <= 0):
            raise EvalError(
                "bottleneck: زمان هر مرحله مثبت و متناهی است")
        names = None
        if len(a) == 2:
            if type(a[1]).__name__ != "CellArray":
                raise EvalError(
                    "bottleneck: نام مرحله‌ها سلول رشته‌ای است")
            names = []
            for row in a[1].data:
                for cell in row:
                    text = H["text_of"](cell)
                    if text is None:
                        raise EvalError(
                            "bottleneck: هر نام رشته است")
                    names.append(text)
            if len(names) != times.size:
                raise EvalError(
                    "bottleneck: نام‌ها هم‌شمار مرحله‌ها هستند")
        total = float(times.sum())
        shares = times / total
        order = np.argsort(-times, kind="stable")
        sorted_shares = shares[order]
        cumulative = np.cumsum(sorted_shares)
        idx = int(order[0])
        share = float(shares[idx])
        fields = ["criticalIndex", "criticalName", "criticalShare",
                  "criticalPercent", "speedupIfRemoved",
                  "speedupIfHalved", "total", "stageCount",
                  "shares", "sortedShares", "order",
                  "cumulativeShares", "names"]
        row = {
            "criticalIndex": num(idx + 1),
            "criticalName": names[idx] if names else "",
            "criticalShare": num(share),
            "criticalPercent": num(100.0 * share),
            "speedupIfRemoved": num(
                1.0 / (1.0 - share) if share < 1 else
                float("inf")),
            "speedupIfHalved": num(1.0 / (1.0 - share / 2.0)),
            "total": num(total),
            "stageCount": num(times.size),
            "shares": shares.reshape(1, -1),
            "sortedShares": sorted_shares.reshape(1, -1),
            "order": (order + 1).astype(float).reshape(1, -1),
            "cumulativeShares": cumulative.reshape(1, -1),
            "names": CellArray([[n] for n in names]) if names
                     else CellArray([]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(idx + 1), info])

    return {
        "bottleneck": (
            bottleneck,
            "[idx, info] = bottleneck(times [, names])\n"
            "تشخیص گلوگاه با قانون آمدال: از زمان هر مرحله، مرحلهٔ "
            "بحرانی و سهمش را می‌یابد و دو پرسش پیش از بهینه‌سازی "
            "را پاسخ می‌دهد: اگر این مرحله ناپدید شود کل اجرا "
            "چقدر سریع‌تر می‌شود (speedupIfRemoved) و اگر نصف "
            "شود چقدر (speedupIfHalved). مرحله‌ای با سهم ۱۰٪ سقف "
            "سود کل را ۱٫۱۱ برابر می‌کند، هر قدر بهینه‌سازی "
            "قهرمانانه باشد. سهم‌ها و ترتیب نزولی و سهم انباشته "
            "در info است.\n"
            "مثال: [idx, info] = bottleneck([50 30 20], "
            "{'io', 'cpu', 'net'})",
            (-1, 2), "سرعت و پروفایل"),
    }
