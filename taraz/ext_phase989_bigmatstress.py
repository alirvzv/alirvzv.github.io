"""Phase 989: large-matrix stress check (bigmatstress).

Builds A = G + n*I where G is standard normal from
numpy default_rng(seed) (default n=300, seed=42, n bounded
10..1200), then times and verifies a matmul checksum, a
linear solve against ones (residual reported), the extreme
singular values and condition estimate, and the extreme
eigenvalues of the symmetric part.  ok means the solve
residual is tiny relative to n and every figure is finite.
"""
import math
import time


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar_arg(value, name, lo, hi):
        arr = H["as_array"](value)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError(f"bigmatstress: {name} عدد اسکالر است")
        v = float(arr.ravel()[0])
        if v != int(v) or not lo <= v <= hi:
            raise EvalError(
                f"bigmatstress: {name} عدد صحیح میان {lo} و "
                f"{hi} است")
        return int(v)

    def bigmatstress(it, a):
        if len(a) > 2:
            raise EvalError(
                "bigmatstress حداکثر دو ورودی می‌خواهد: "
                "[ok, info] = bigmatstress(n, seed)")
        n = 300
        seed = 42
        if len(a) >= 1:
            n = scalar_arg(a[0], "n", 10, 1200)
        if len(a) == 2:
            seed = scalar_arg(a[1], "seed", 0, 2 ** 31 - 1)
        rng = np.random.default_rng(seed)
        total_start = time.perf_counter()
        a_mat = rng.standard_normal((n, n)) + n * np.eye(n)
        start = time.perf_counter()
        checksum = float(np.sum(a_mat @ a_mat))
        matmul_sec = time.perf_counter() - start
        ones = np.ones(n)
        start = time.perf_counter()
        x = np.linalg.solve(a_mat, ones)
        solve_sec = time.perf_counter() - start
        residual = float(np.max(np.abs(a_mat @ x - ones)))
        start = time.perf_counter()
        singular = np.linalg.svd(a_mat, compute_uv=False)
        svd_sec = time.perf_counter() - start
        sym = 0.5 * (a_mat + a_mat.T)
        eig = np.linalg.eigvalsh(sym)
        total_sec = time.perf_counter() - total_start
        sigma_max = float(singular[0])
        sigma_min = float(singular[-1])
        cond_est = sigma_max / sigma_min if sigma_min > 0 \
            else math.inf
        figures = [checksum, residual, sigma_max, sigma_min,
                   float(eig[0]), float(eig[-1])]
        ok = (all(math.isfinite(v) for v in figures)
              and residual <= 1e-8 * n)
        matrix_bytes = float(n * n * 8)
        fields = ["n", "seed", "checksumMatmul",
                  "residualSolve", "sigmaMax", "sigmaMin",
                  "condEst", "eigMin", "eigMax", "matmulSec",
                  "solveSec", "svdSec", "totalSec",
                  "matrixBytes", "peakTheoryBytes"]
        row = {
            "n": num(n),
            "seed": num(seed),
            "checksumMatmul": num(checksum),
            "residualSolve": num(residual),
            "sigmaMax": num(sigma_max),
            "sigmaMin": num(sigma_min),
            "condEst": num(cond_est),
            "eigMin": num(float(eig[0])),
            "eigMax": num(float(eig[-1])),
            "matmulSec": num(matmul_sec),
            "solveSec": num(solve_sec),
            "svdSec": num(svd_sec),
            "totalSec": num(total_sec),
            "matrixBytes": num(matrix_bytes),
            # A, A@A, symmetric part and SVD workspace floor.
            "peakTheoryBytes": num(4 * matrix_bytes),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [H["logical_scalar"](ok), info])

    return {
        "bigmatstress": (
            bigmatstress,
            "[ok, info] = bigmatstress(n, seed)\n"
            "فشار ماتریس بزرگ: A = G + n*I ساخته می‌شود که G "
            "نرمال استاندارد از default_rng(seed) است (پیش‌فرض "
            "n=300 و seed=42 و n میان 10 و 1200)؛ سپس چکسام ضرب "
            "ماتریسی، حل دستگاه با بردار یک‌ها و مانده‌اش، مقادیر "
            "تکین حدی و برآورد عدد شرطی و مقادیر ویژهٔ حدی بخش "
            "متقارن زمان‌گیری و وارسی می‌شود. ok یعنی ماندهٔ حل "
            "نسبت به n ناچیز و همهٔ ارقام متناهی‌اند و info "
            "زمان‌ها و بایت نظری را نیز دارد.\n"
            "مثال: [ok, info] = bigmatstress(80, 42)",
            (-1, 2), "آزمون و راستی‌آزمایی"),
    }
