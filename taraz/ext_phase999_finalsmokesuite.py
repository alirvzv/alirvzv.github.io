"""Phase 999: final smoke suite (finalsmokesuite).

Runs ten deterministic self-checks in-process: linear solve
residual, eigenvalue reconstruction, FFT Parseval identity,
trapezoid integral of sin, sort order, SHA-256 known vector,
JSON round trip, seeded RNG mean, linear interpolation at a
node and matrix-inverse identity.  Each check reports its
measured error against its tolerance; the optional scale
multiplies every tolerance, so a scale of 1e-18 must fail the
numerical checks -- that failure path is part of the contract.
"""
import hashlib
import json


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def finalsmokesuite(it, a):
        if len(a) > 1:
            raise EvalError(
                "finalsmokesuite صفر یا یک ورودی می‌خواهد: "
                "[passed, info] = finalsmokesuite(toleranceScale)")
        scale = 1.0
        if a:
            if H["text_of"](a[0]) is not None:
                raise EvalError(
                    "finalsmokesuite: مقیاس تلرانس عددی است")
            arr = H["as_array"](a[0])
            if np.iscomplexobj(arr) or np.size(arr) != 1:
                raise EvalError(
                    "finalsmokesuite: مقیاس تلرانس اسکالر حقیقی "
                    "است")
            scale = float(np.asarray(arr, dtype=float).ravel()[0])
            if not np.isfinite(scale) or scale <= 0:
                raise EvalError(
                    "finalsmokesuite: مقیاس تلرانس مثبت و متناهی "
                    "است")
        checks = []

        A = np.array([[2.0, 1.0], [1.0, 3.0]])
        b = np.array([5.0, 10.0])
        x = np.linalg.solve(A, b)
        checks.append(("linear-solve",
                       float(np.max(np.abs(A @ x - b))), 1e-12))

        vals, vecs = np.linalg.eig(A)
        recon = vecs @ np.diag(vals) @ np.linalg.inv(vecs)
        checks.append(("eigen-reconstruction",
                       float(np.max(np.abs(recon - A))), 1e-10))

        sig = np.sin(np.arange(64) * 0.3)
        spec = np.fft.fft(sig)
        parseval = abs(np.sum(sig ** 2)
                       - np.sum(np.abs(spec) ** 2) / 64)
        checks.append(("fft-parseval", float(parseval), 1e-10))

        grid = np.linspace(0.0, np.pi, 10001)
        approx = np.trapezoid(np.sin(grid), grid) \
            if hasattr(np, "trapezoid") else \
            np.trapz(np.sin(grid), grid)
        checks.append(("integral-sin", float(abs(approx - 2.0)),
                       1e-6))

        data = np.array([3.0, 1.0, 2.0])
        checks.append(("sort-order",
                       0.0 if list(np.sort(data)) == [1.0, 2.0, 3.0]
                       else 1.0, 0.0))

        digest = hashlib.sha256(b"abc").hexdigest()
        checks.append(("sha256-vector",
                       0.0 if digest.startswith("ba7816bf") else 1.0,
                       0.0))

        payload = {"phase": 999, "items": [1, 2, 3]}
        checks.append(("json-roundtrip",
                       0.0 if json.loads(json.dumps(payload))
                       == payload else 1.0, 0.0))

        rng = np.random.RandomState(42)
        checks.append(("seeded-rng-mean",
                       float(abs(np.mean(rng.randn(10000)))), 0.05))

        nodes_x = np.array([0.0, 1.0, 2.0])
        nodes_y = np.array([0.0, 1.0, 4.0])
        checks.append(("interp-node",
                       float(abs(np.interp(1.0, nodes_x, nodes_y)
                                 - 1.0)), 1e-12))

        ident = A @ np.linalg.inv(A)
        checks.append(("inverse-identity",
                       float(np.max(np.abs(ident - np.eye(2)))),
                       1e-12))

        results = [(name, err, tol * scale, err <= tol * scale)
                   for name, err, tol in checks]
        n_pass = sum(1 for r in results if r[3])
        fields = ["nPass", "nTotal", "checks", "failed", "errors",
                  "tolerances"]
        row = {
            "nPass": num(n_pass), "nTotal": num(len(results)),
            "checks": CellArray([[r[0]] for r in results]),
            "failed": CellArray(
                [[r[0]] for r in results if not r[3]]),
            "errors": np.array([[r[1] for r in results]]),
            "tolerances": np.array([[r[2] for r in results]]),
        }
        return multi_out(it, [num(1 if n_pass == len(results)
                                  else 0),
                              StructArray(fields, [[row]])])

    return {
        "finalsmokesuite": (
            finalsmokesuite,
            "[passed, info] = finalsmokesuite(toleranceScale)\n"
            "مجموعه آزمون دود نهایی: ده وارسی قطعی درون‌پردازشی "
            "(حل خطی، بازسازی ویژه‌مقدار، پارسوال FFT، انتگرال "
            "سینوس، مرتب‌سازی، بردار شناخته‌شدهٔ SHA-256، رفت‌وبرگشت "
            "JSON، میانگین RNG با بذر ثابت، درون‌یابی در گره و "
            "همانی وارون ماتریس) با خطای اندازه‌گرفته‌شده در برابر "
            "تلرانس هر یک؛ مقیاس اختیاری همهٔ تلرانس‌ها را ضرب "
            "می‌کند.\n"
            "مثال: [passed, info] = finalsmokesuite()",
            (-1, 2), "ابزار توسعه"),
    }
