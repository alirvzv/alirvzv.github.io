"""Phase 987: memory regression check (memregress).

Four bounded allocations (200x200, 100x1000, 50x50x20 and a
1000x100 transpose product) are measured two ways: the
exact theoretical bytes (numel * 8 for double) and the
tracemalloc peak while the allocation lives.  With a
baseline vector of four byte counts the theoretical ratios
are reported and any ratio above the threshold (default
1.25) is flagged; without a baseline ok means every peak
covered its theoretical bytes.
"""
import tracemalloc


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def allocations():
        rng = np.random.default_rng(42)
        seed_block = rng.standard_normal((1000, 100))

        def square():
            return np.zeros((200, 200))

        def wide():
            return np.ones((100, 1000))

        def cube():
            return np.zeros((50, 50, 20))

        def product():
            return seed_block.T @ seed_block

        return [("zeros200x200", square, 200 * 200 * 8),
                ("ones100x1000", wide, 100 * 1000 * 8),
                ("zeros50x50x20", cube, 50 * 50 * 20 * 8),
                ("gram100x100", product, 100 * 100 * 8)]

    def memregress(it, a):
        if len(a) > 2:
            raise EvalError(
                "memregress حداکثر دو ورودی می‌خواهد: "
                "[ok, info] = memregress(baseline, threshold)")
        baseline = None
        if a:
            arr = H["as_array"](a[0])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
                raise EvalError(
                    "memregress: baseline بردار عددی است")
            flat = np.asarray(arr, dtype=float).ravel()
            if flat.size == 0:
                baseline = None
            elif flat.size != 4 or not np.all(np.isfinite(flat)) \
                    or np.any(flat <= 0):
                raise EvalError(
                    "memregress: baseline چهار شمار بایت مثبت "
                    "یا [] است")
            else:
                baseline = flat
        threshold = 1.25
        if len(a) == 2:
            arr = H["as_array"](a[1])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError(
                    "memregress: threshold عدد اسکالر است")
            threshold = float(arr.ravel()[0])
            if not np.isfinite(threshold) \
                    or not 1.0 <= threshold <= 100.0:
                raise EvalError(
                    "memregress: threshold میان 1 و 100 است")
        names, theory, peaks = [], [], []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            for name, make, expected_bytes in allocations():
                if hasattr(tracemalloc, "reset_peak"):
                    tracemalloc.reset_peak()
                before = tracemalloc.get_traced_memory()[0]
                block = make()
                peak = tracemalloc.get_traced_memory()[1]
                names.append(name)
                theory.append(float(expected_bytes))
                peaks.append(float(max(0, peak - before)))
                del block
        finally:
            if not was_tracing:
                tracemalloc.stop()
        theory_arr = np.array(theory)
        peaks_arr = np.array(peaks)
        peaks_cover = bool(np.all(peaks_arr >= 0.9 * theory_arr))
        if baseline is None:
            ratios = np.full(4, np.nan)
            regressed = np.zeros(4)
            base_out = np.full(4, np.nan)
        else:
            ratios = theory_arr / baseline
            regressed = (ratios > threshold).astype(float)
            base_out = baseline
        ok = peaks_cover and not np.any(regressed > 0)
        fields = ["nAllocations", "threshold", "peaksCover",
                  "nRegressed", "maxRatio", "totalTheoryBytes",
                  "allocNames", "theoryBytes", "peakBytes",
                  "peakRatio", "baselineBytes", "ratio",
                  "regressed"]
        row = {
            "nAllocations": num(4),
            "threshold": num(threshold),
            "peaksCover": num(1 if peaks_cover else 0),
            "nRegressed": num(int(np.sum(regressed))),
            "maxRatio": num(
                float(np.max(ratios))
                if baseline is not None else float("nan")),
            "totalTheoryBytes": num(float(np.sum(theory_arr))),
            "allocNames": CellArray([[c] for c in names]),
            "theoryBytes": np.array([theory], dtype=float),
            "peakBytes": np.array([peaks], dtype=float),
            "peakRatio": np.array(
                [peaks_arr / theory_arr], dtype=float),
            "baselineBytes": np.array([base_out], dtype=float),
            "ratio": np.array([ratios], dtype=float),
            "regressed": np.array([regressed], dtype=float),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [H["logical_scalar"](ok), info])

    return {
        "memregress": (
            memregress,
            "[ok, info] = memregress(baseline, threshold)\n"
            "رگرسیون حافظه: چهار تخصیص بسته (200×200 و 100×1000 "
            "و 50×50×20 و حاصل ضرب ترانهادهٔ 1000×100) دوگونه "
            "سنجیده می‌شود: بایت نظری دقیق (شمار عنصر × 8 برای "
            "double) و اوج tracemalloc هنگام زنده‌بودن تخصیص. با "
            "baseline چهار شمار بایت، نسبت‌های نظری گزارش و هر "
            "نسبت بالای threshold (پیش‌فرض 1.25) رگرسیون شمرده "
            "می‌شود؛ بی baseline، ok یعنی اوج هر تخصیص بایت "
            "نظری‌اش را پوشانده است.\n"
            "مثال: [ok, info] = memregress([], 1.25)",
            (-1, 2), "آزمون و راستی‌آزمایی"),
    }
