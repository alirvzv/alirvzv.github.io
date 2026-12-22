"""Phase 762: qft -- quantum Fourier transform.

(QFT)_{jk} = exp(2*pi*i*j*k/N)/sqrt(N) for j,k = 0..N-1 with
N = 2^n, applied to a state vector, or returned as a matrix with
qft(n, 'matrix'); 'inverse' applies the adjoint.  Norm is
preserved exactly up to rounding; the unitary is verified.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def qft(it, a):
        if not 1 <= len(a) <= 3:
            raise EvalError("qft یک تا سه ورودی می‌خواهد: "
                            "y = qft(x) یا y = qft(x, 'inverse') یا "
                            "U = qft(n, 'matrix')")
        inverse = False
        matrix = False
        for v in a[1:]:
            t = H["text_of"](v)
            if t is None:
                raise EvalError("qft: گزینه‌ها باید رشته باشند: "
                                "'inverse' یا 'matrix'")
            key = t.strip().lower()
            if key in ("inverse", "inv"):
                inverse = True
            elif key == "matrix":
                matrix = True
            else:
                raise EvalError("qft: گزینهٔ ناشناخته؛ تنها "
                                "'inverse' و 'matrix' شناخته شده‌اند")
        if matrix:
            try:
                n = float(H["scalar"](a[0]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("qft: در حالت 'matrix' ورودی نخست "
                                "شمار کیوبیت است") from None
            if n != int(n) or not 1 <= n <= 10:
                raise EvalError("qft: شمار کیوبیت عدد صحیح میان ۱ "
                                "و ۱۰ است")
            n = int(n)
            dim = 1 << n
            x = None
        else:
            try:
                arr = np.asarray(H["as_array"](a[0]), dtype=complex)
            except (EvalError, TypeError, ValueError):
                raise EvalError("qft: ورودی باید بردار حالت عددی "
                                "باشد") from None
            if arr.ndim != 2 or min(arr.shape) != 1:
                raise EvalError("qft: ورودی باید بردار باشد؛ برای "
                                "ماتریس تبدیل qft(n, 'matrix') "
                                "به کار رود")
            dim = arr.size
            if dim < 2 or dim & (dim - 1):
                raise EvalError("qft: طول بردار باید توان ۲ و دست‌کم "
                                "۲ باشد")
            n = int(round(math.log2(dim)))
            if n > 10:
                raise EvalError("qft: دست‌کم ۱۰ کیوبیت (طول ۱۰۲۴) "
                                "پشتیبانی می‌شود")
            if not np.all(np.isfinite(arr)):
                raise EvalError("qft: درایه‌های بردار باید متناهی "
                                "باشند")
            x = arr.reshape(dim, 1)
        idx = np.arange(dim)
        omega = np.exp(((-2j if inverse else 2j) * math.pi / dim)
                       * np.outer(idx, idx))
        u = omega / math.sqrt(dim)
        err = float(np.max(np.abs(u.conj().T @ u - np.eye(dim))))
        if matrix:
            y = u
            norm_in = norm_out = float(np.linalg.norm(u))
        else:
            y = u @ x
            norm_in = float(np.linalg.norm(x))
            norm_out = float(np.linalg.norm(y))
        fields = ["nQubits", "dimension", "inverse", "normIn",
                  "normOut", "unitarityError"]
        row = {
            "nQubits": num(n),
            "dimension": num(dim),
            "inverse": H["logical_scalar"](inverse),
            "normIn": num(norm_in),
            "normOut": num(norm_out),
            "unitarityError": num(err),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [y, u, info])

    return {"qft": (
        qft,
        "[y, U, info] = qft(x)  یا  y = qft(x, 'inverse')  یا  "
        "U = qft(n, 'matrix')\n"
        "تبدیل فوریهٔ کوانتومی روی بردار حالت با طول ۲ به توان n: "
        "درایهٔ (j,k) ماتریس exp(2*pi*i*j*k/N)/sqrt(N) است "
        "(j و k از صفر) و 'inverse' الحاقی آن را اعمال می‌کند. "
        "خروجی دوم خود ماتریس تبدیل و info شمار کیوبیت، نرم ورودی "
        "و خروجی و خطای یکانی‌بودن را می‌دهد؛ بیشینه ۱۰ کیوبیت.\n"
        "مثال: y = qft([1; 0; 0; 0])",
        (-1, 3), "کوانتوم و کدگذاری")}
