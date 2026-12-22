"""Phase 941: golden-master characterization (goldenmaster).

goldenmaster(f, X, ...) runs f on every row of the input suite
X.  Without a golden matrix it captures the outputs as the
golden master (info.golden, one row per input) -- the
characterization step for legacy code whose correct output is
whatever it currently does.  With goldenmaster(f, X, Y) it
checks fresh outputs against the captured Y under a scaled
tolerance and reports exactly which input rows diverged, by how
much, and which row is worst.  Rows where f throws are recorded
as error rows (NaN in the capture, failures in a check).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    ERRORS = (EvalError, IndexError, ZeroDivisionError,
              OverflowError, ValueError, TypeError, KeyError)

    def num(x):
        return np.array([[float(x)]])

    def matrix(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(
                f"goldenmaster: {name} ماتریس عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(
                    f"goldenmaster: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(
                f"goldenmaster: {name} ماتریس ناتهی است")
        return arr

    def goldenmaster(it, a):
        if len(a) < 2:
            raise EvalError(
                "goldenmaster دو ورودی می‌خواهد: [ok, info] = "
                "goldenmaster(f, X) برای گرفتن استاد طلایی و "
                "goldenmaster(f, X, Y, 'Tol', t) برای وارسی")
        f = a[0]
        if not isinstance(f, str) and not (
                hasattr(f, "params") or hasattr(f, "name")):
            raise EvalError(
                "goldenmaster: f دستگیرهٔ تابع (@f) یا نام تابع "
                "است")
        X = matrix(a[1], "X")
        if X.shape[0] > 100000 or X.shape[1] > 1000:
            raise EvalError(
                "goldenmaster: مجموعهٔ ورودی بیش از اندازه است")
        rest = list(a[2:])
        golden = None
        if rest and H["text_of"](rest[0]) is None:
            golden = matrix(rest.pop(0), "Y")
            if golden.shape[0] != X.shape[0]:
                raise EvalError(
                    "goldenmaster: Y به شمار سطرهای X ردیف دارد "
                    "(خروجی هر ورودی یک سطر)")
        opts = H["name_value"](
            "goldenmaster", rest, ["Tol"]) if rest else {}
        tol = 1e-9
        if "Tol" in opts:
            arr = H["as_array"](opts["Tol"])
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError(
                    "goldenmaster: Tol عدد نامنفی است")
            tol = float(arr.ravel()[0])
            if not np.isfinite(tol) or tol < 0:
                raise EvalError(
                    "goldenmaster: Tol عدد نامنفی است")

        outputs = []
        error_rows = []
        width = None
        for i, row in enumerate(X):
            try:
                if isinstance(f, str):
                    out = it.call_named(
                        f, [row.reshape(1, -1)], 1)
                else:
                    out = it.call_handle(
                        f, [row.reshape(1, -1)], 1)
            except ERRORS:
                error_rows.append(i + 1)
                outputs.append(None)
                continue
            if H["text_of"](out) is not None:
                raise EvalError(
                    "goldenmaster: خروجی f بردار عددی است")
            arr = H["as_array"](out)
            if np.iscomplexobj(arr):
                if np.any(arr.imag != 0):
                    raise EvalError(
                        "goldenmaster: خروجی f مختلط نیست")
                arr = arr.real
            arr = np.asarray(arr, dtype=float)
            if arr.ndim != 2 or arr.size == 0:
                raise EvalError(
                    "goldenmaster: خروجی f بردار عددی ناتهی است")
            flat = arr.ravel()
            if width is None:
                width = flat.size
            elif flat.size != width:
                raise EvalError(
                    "goldenmaster: پهنای خروجی f برای همهٔ "
                    "ورودی‌ها یکی است")
            outputs.append(flat)
        if width is None:
            raise EvalError(
                "goldenmaster: f روی همهٔ ورودی‌ها خطا داد؛ "
                "استادی برای گرفتن نیست")
        captured = np.full((X.shape[0], width), np.nan)
        for i, flat in enumerate(outputs):
            if flat is not None:
                captured[i] = flat

        captured_flag = 1 if golden is None else 0
        if golden is None:
            golden = captured
            ok = not error_rows
            row_diff = np.zeros(X.shape[0])
            failing = np.array(error_rows, dtype=float)
            max_diff = 0.0
            worst_row = error_rows[0] if error_rows else 0
        else:
            if golden.shape[1] != width:
                raise EvalError(
                    "goldenmaster: پهنای Y با پهنای خروجی f "
                    "یکی است")
            with np.errstate(invalid="ignore"):
                diff = np.abs(captured - golden)
                scaled = diff / (1 + np.abs(golden))
            both_nan = np.isnan(captured) & np.isnan(golden)
            same_inf = np.isinf(captured) \
                & (captured == golden)
            scaled = np.where(both_nan | same_inf, 0.0, scaled)
            row_diff = np.max(scaled, axis=1)
            row_diff = np.where(
                np.isnan(row_diff), np.inf, row_diff)
            failing_idx = [i for i in range(X.shape[0])
                           if row_diff[i] > tol]
            failing = np.array(
                [i + 1 for i in failing_idx], dtype=float)
            finite = row_diff[np.isfinite(row_diff)]
            max_diff = float(finite.max()) if finite.size \
                else (float("inf") if failing_idx else 0.0)
            worst_row = int(np.argmax(row_diff)) + 1 \
                if failing_idx else 0
            ok = not failing_idx

        fields = ["captured", "golden", "nRows", "nFail",
                  "failingRows", "rowDiff", "maxDiff",
                  "worstRow", "errorRows", "tol"]
        row = {
            "captured": num(captured_flag),
            "golden": golden,
            "nRows": num(X.shape[0]),
            "nFail": num(len(failing)),
            "failingRows": failing.reshape(1, -1),
            "rowDiff": row_diff.reshape(-1, 1),
            "maxDiff": num(max_diff),
            "worstRow": num(worst_row),
            "errorRows": np.array([error_rows], dtype=float),
            "tol": num(tol),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [H["logical_scalar"](ok), info])

    help_text = (
        "[ok, info] = goldenmaster(f, X, Y, 'Tol', t)\n"
        "استاد طلایی و آزمون مشخصه‌سازی: f روی هر سطر مجموعهٔ ورودی "
        "X اجرا می‌شود. بی Y خروجی‌ها به عنوان استاد طلایی گرفته "
        "می‌شوند (info.golden، هر ورودی یک سطر) ــ گام مشخصه‌سازی "
        "کد قدیمی که خروجی درستش همان است که اکنون می‌دهد. با Y "
        "خروجی‌های تازه با استاد گرفته‌شده زیر Tol مقیاس‌شده سنجیده "
        "و دقیقاً گزارش می‌شود کدام سطرهای ورودی واگرا شده‌اند، "
        "چقدر و بدترین سطر کدام است. سطری که f در آن خطا دهد در "
        "گرفتن NaN و در وارسی شکست ثبت می‌شود.\n"
        "مثال: [ok, info] = goldenmaster(@(x) [x(1)^2, x(1)^3], "
        "[1; 2; 3])")
    return {"goldenmaster": (goldenmaster, help_text, (-1, 2),
                             "آزمون و راستی‌آزمایی")}
