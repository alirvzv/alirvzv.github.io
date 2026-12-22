"""Phase 315: pzmap, ctrb, obsv, gram, isstable.

nyquist exists (phase 180); the pole-zero map data and the
structural tests behind it were missing. ctrb/obsv build the
controllability/observability matrices, gram the Gramians
(solutions of the Lyapunov equations), and isstable checks
pole location for a tf struct or a state matrix.
"""
from scipy.linalg import solve_continuous_lyapunov


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def err(msg):
        raise EvalError(msg)

    def poly(name, v):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size == 0:
            err(f"{name}: بردار ضرایب چندجمله‌ای است")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            err(f"{name}: ضرایب حقیقی و متناهی‌اند")
        p = arr.ravel().astype(float)
        nz = np.nonzero(p)[0]
        return p[nz[0]:] if len(nz) else np.array([0.0])

    def parse_sys(name, a):
        if a and isinstance(a[0], StructArray):
            s = a[0]
            if s.size != 1 or "Numerator" not in s.fields \
                    or "Denominator" not in s.fields:
                err(f"{name}: سامانه ساختار tf است: "
                    "sys = tf(num, den)")
            d = s.data[0][0]
            ts = float(np.asarray(d["Ts"]).ravel()[0]) \
                if "Ts" in s.fields else 0.0
            return (poly(name, d["Numerator"]),
                    poly(name, d["Denominator"]), ts, a[1:])
        if len(a) >= 2:
            return poly(name, a[0]), poly(name, a[1]), 0.0, a[2:]
        err(f"{name}: سامانه می‌خواهد: {name}(tf(num, den)) "
            f"یا {name}(num, den)")

    def mat(name, v, what):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 \
                or arr.size == 0:
            err(f"{name}: {what} ماتریس عددی ناتهی است")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            err(f"{name}: {what} حقیقی و متناهی است")
        return arr.astype(float)

    def pzmap(it, a):
        num, den, _ts, rest = parse_sys("pzmap", a)
        if rest:
            err("pzmap(sys) فقط سامانه می‌خواهد")
        if np.all(den == 0):
            err("pzmap: مخرج صفر است")
        p = np.roots(den) if len(den) > 1 \
            else np.zeros(0, dtype=complex)
        z = np.roots(num) if len(num) > 1 \
            else np.zeros(0, dtype=complex)
        return H["multi_out"](it, [p.reshape(-1, 1),
                                   z.reshape(-1, 1)])

    def isstable(it, a):
        if len(a) != 1:
            err("isstable یک ورودی می‌خواهد: "
                "b = isstable(sys) یا isstable(A)")
        v = a[0]
        if isinstance(v, StructArray):
            num, den, ts, _rest = parse_sys("isstable", a)
            poles = np.roots(den) if len(den) > 1 \
                else np.zeros(0, dtype=complex)
            ok = bool(np.all(np.abs(poles) < 1)) if ts > 0 \
                else bool(np.all(poles.real < 0))
            return H["logical_scalar"](ok)
        A = mat("isstable", v, "A")
        if A.shape[0] != A.shape[1]:
            err("isstable: A مربعی است")
        eig = np.linalg.eigvals(A)
        return H["logical_scalar"](
            bool(np.all(eig.real < 0)))

    def ctrb(it, a):
        if len(a) != 2:
            err("ctrb دو ورودی می‌خواهد: Co = ctrb(A, B)")
        A = mat("ctrb", a[0], "A")
        B = mat("ctrb", a[1], "B")
        if A.shape[0] != A.shape[1]:
            err("ctrb: A مربعی است")
        n = A.shape[0]
        if B.shape[0] != n:
            err(f"ctrb: B باید {n} سطر داشته باشد")
        blocks, Ak = [], np.eye(n)
        for _ in range(n):
            blocks.append(Ak @ B)
            Ak = Ak @ A
        return np.hstack(blocks)

    def obsv(it, a):
        if len(a) != 2:
            err("obsv دو ورودی می‌خواهد: Ob = obsv(A, C)")
        A = mat("obsv", a[0], "A")
        C = mat("obsv", a[1], "C")
        if A.shape[0] != A.shape[1]:
            err("obsv: A مربعی است")
        n = A.shape[0]
        if C.shape[1] != n:
            err(f"obsv: C باید {n} ستون داشته باشد")
        blocks, Ak = [], np.eye(n)
        for _ in range(n):
            blocks.append(C @ Ak)
            Ak = Ak @ A
        return np.vstack(blocks)

    def gram(it, a):
        if len(a) not in (2, 3):
            err("gram دو یا سه ورودی می‌خواهد: "
                "W = gram(A, B) یا gram(A, C, 'o')")
        A = mat("gram", a[0], "A")
        if A.shape[0] != A.shape[1]:
            err("gram: A مربعی است")
        n = A.shape[0]
        kind = "c"
        if len(a) == 3:
            t = text_of(a[2])
            if t is None or t.strip().lower() not in ("c", "o"):
                err("gram: گزینه فقط 'c' (کنترل‌پذیری) یا "
                    "'o' (مشاهده‌پذیری) است")
            kind = t.strip().lower()
        M = mat("gram", a[1], "B" if kind == "c" else "C")
        eig = np.linalg.eigvals(A)
        if np.any(eig.real >= 0):
            err("gram: A باید پایدار باشد (مقادیر ویژه در "
                "نیم‌صفحهٔ چپ) وگرنه گرامیان متناهی نیست")
        if kind == "c":
            if M.shape[0] != n:
                err(f"gram: B باید {n} سطر داشته باشد")
            W = solve_continuous_lyapunov(A, -M @ M.T)
        else:
            if M.shape[1] != n:
                err(f"gram: C باید {n} ستون داشته باشد")
            W = solve_continuous_lyapunov(A.T, -M.T @ M)
        return (W + W.T) / 2

    cat = "کنترل و سیستم"
    return {
        "pzmap": (pzmap,
                  "[p, z] = pzmap(sys)\n"
                  "قطب‌ها p و صفرهای z سامانه (ریشه‌های مخرج "
                  "و صورت) به‌صورت ستونی؛ دادهٔ نقشهٔ قطب-صفر "
                  "برای داوری پایداری و میرایی.\n"
                  "مثال: [p, z] = pzmap(tf([1 2], [1 3 2]))",
                  (-1, 2), cat),
        "ctrb": (ctrb,
                 "Co = ctrb(A, B)\n"
                 "ماتریس کنترل‌پذیری [B A*B ... A^(n-1)*B]؛ "
                 "رتبهٔ کامل آن یعنی (A,B) کنترل‌پذیر است.\n"
                 "مثال: Co = ctrb([0 1; -2 -3], [0; 1])",
                 (-1, 1), cat),
        "obsv": (obsv,
                 "Ob = obsv(A, C)\n"
                 "ماتریس مشاهده‌پذیری [C; C*A; ...; "
                 "C*A^(n-1)]؛ رتبهٔ کامل آن یعنی (A,C) "
                 "مشاهده‌پذیر است.\n"
                 "مثال: Ob = obsv([0 1; -2 -3], [1 0])",
                 (-1, 1), cat),
        "gram": (gram,
                 "W = gram(A, B)  یا  gram(A, C, 'o')\n"
                 "گرامیان کنترل‌پذیری (حل A*W+W*A'+B*B'=0) یا "
                 "مشاهده‌پذیری با 'o' (حل A'*W+W*A+C'*C=0)؛ "
                 "A پایدار لازم است. مقادیر ویژهٔ کوچک W یعنی "
                 "جهت‌های سخت‌کنترل یا سخت‌مشاهده.\n"
                 "مثال: W = gram(-1, 1)",
                 (-1, 1), cat),
        "isstable": (isstable,
                     "b = isstable(sys)  یا  isstable(A)\n"
                     "پایداری مجانبی: برای سامانهٔ پیوسته همهٔ "
                     "قطب‌ها در نیم‌صفحهٔ چپ و برای گسسته "
                     "(Ts>0) درون دایرهٔ واحد؛ برای ماتریس A "
                     "مقادیر ویژه در نیم‌صفحهٔ چپ.\n"
                     "مثال: b = isstable(tf(1, [1 1]))",
                     (-1, 1), cat),
    }
