"""Phase 872: vectorized map with verification (vmap).

vmap(f, A) first tries the whole-array call f(A).  The result is
accepted as the vectorized form only when it has A's shape AND
agrees with scalar calls at up to three probe positions; otherwise
it falls back to an element-by-element loop.  The probe step is
what separates a genuinely elementwise vectorized f (x.^2) from a
same-shape impostor (x*x on a square matrix, which is matrix
multiplication, not squaring).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vmap(it, a):
        if len(a) != 2 or type(a[0]).__name__ != "FunctionHandle":
            raise EvalError(
                "vmap دستگیره و آرایه می‌خواهد: "
                "[Y, info] = vmap(@(x) x.^2, A)")
        if H["text_of"](a[1]) is not None:
            raise EvalError("vmap: A آرایهٔ عددی است")
        arr = H["as_array"](a[1])
        if not isinstance(arr, np.ndarray) or arr.size == 0:
            raise EvalError("vmap: A آرایهٔ عددی ناتهی است")
        if arr.size > 1000000:
            raise EvalError("vmap: A بیش از اندازه بزرگ است")
        handle = a[0]
        calls = 0
        probes = 0
        vectorized = False
        out = None
        try:
            whole = it.call_handle(handle, [arr], 1)
            calls += 1
            whole = H["as_array"](whole)
            if isinstance(whole, np.ndarray) \
                    and whole.shape == arr.shape:
                flat = arr.ravel()
                positions = sorted({0, flat.size // 2,
                                    flat.size - 1})
                agree = True
                for pos in positions:
                    scalar_in = np.array([[flat[pos]]])
                    got = H["as_array"](
                        it.call_handle(handle, [scalar_in], 1))
                    calls += 1
                    probes += 1
                    if not isinstance(got, np.ndarray) \
                            or got.size != 1 or not np.allclose(
                                got.ravel()[0],
                                whole.ravel()[pos],
                                rtol=1e-9, atol=1e-12,
                                equal_nan=True):
                        agree = False
                        break
                if agree:
                    vectorized = True
                    out = np.asarray(whole)
        except EvalError:
            out = None
        if out is None:
            flat = arr.ravel()
            results = []
            for value in flat:
                got = H["as_array"](it.call_handle(
                    handle, [np.array([[value]])], 1))
                calls += 1
                if not isinstance(got, np.ndarray) or got.size != 1:
                    raise EvalError(
                        "vmap: f برای هر عنصر یک عدد برمی‌گرداند")
                results.append(got.ravel()[0])
            out = np.array(results).reshape(arr.shape)
        fields = ["method", "vectorized", "calls", "probes",
                  "elements"]
        row = {
            "method": "vectorized" if vectorized else "elementwise",
            "vectorized": num(1 if vectorized else 0),
            "calls": num(calls),
            "probes": num(probes),
            "elements": num(arr.size),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [out, info])

    return {
        "vmap": (
            vmap,
            "[Y, info] = vmap(f, A)\n"
            "نگاشت برداری‌شده با راستی‌آزمایی: نخست فراخوانی سراسری "
            "f(A) آزموده می‌شود و تنها اگر هم‌شکل A باشد و با "
            "فراخوانی اسکالر در حداکثر سه نقطهٔ کاوش بخواند "
            "پذیرفته می‌شود؛ وگرنه حلقهٔ عنصر‌به‌عنصر اجرا می‌شود. "
            "همین کاوش است که x.^2 راستین را از x*x روی ماتریس "
            "مربعی (ضرب ماتریسی، نه مربع عنصری) جدا می‌کند. info "
            "روش (method) و شمار فراخوانی و کاوش را دارد.\n"
            "مثال: [Y, info] = vmap(@(x) x.^2, [1 2 3])",
            (2, 2), "سرعت و پروفایل"),
    }
