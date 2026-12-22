"""Phase 875: cache-aware blocked matrix multiply (blockmatmul).

C = A*B computed in block x block tiles (i-k-j order) so the
working set of one tile step is three tiles; when they fit a
cache level, each loaded element is reused block times instead
of once.  info counts the exact bytes the blocked schedule
loads for A/B tiles against the naive element-at-a-time traffic
model (2 loads per multiply-add), plus flop count and whether
the tile working set fits L1 (32 KiB) / L2 (256 KiB).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"blockmatmul: {name} ماتریس عددی است")
        arr = H["as_array"](value)
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0:
            raise EvalError(f"blockmatmul: {name} ماتریس ناتهی است")
        return arr

    def block_matmul(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "blockmatmul دو ماتریس و اندازهٔ بلوک اختیاری "
                "می‌خواهد: [C, info] = blockmatmul(A, B, 32)")
        left = matrix(a[0], "A")
        right = matrix(a[1], "B")
        if left.shape[1] != right.shape[0]:
            raise EvalError(
                "blockmatmul: ستون‌های A با سطرهای B نمی‌خواند")
        block = 32
        if len(a) == 3:
            raw = H["scalar"](a[2])
            if raw != int(raw) or raw < 1:
                raise EvalError(
                    "blockmatmul: اندازهٔ بلوک عدد صحیح مثبت است")
            block = int(raw)
        m, k = left.shape
        n = right.shape[1]
        if max(m, k, n) > 2000:
            raise EvalError(
                "blockmatmul: ابعاد بیش از 2000 نیست")
        complex_ = np.iscomplexobj(left) or np.iscomplexobj(right)
        dtype = complex if complex_ else float
        left = np.asarray(left, dtype=dtype)
        right = np.asarray(right, dtype=dtype)
        out = np.zeros((m, n), dtype=dtype)
        itemsize = 16 if complex_ else 8
        n_blocks = 0
        traffic = 0
        for i in range(0, m, block):
            for kk in range(0, k, block):
                a_tile = left[i:i + block, kk:kk + block]
                for j in range(0, n, block):
                    b_tile = right[kk:kk + block, j:j + block]
                    out[i:i + block, j:j + block] += a_tile @ b_tile
                    n_blocks += 1
                    traffic += (a_tile.size + b_tile.size) * itemsize
        flops = 2 * m * n * k
        naive_traffic = 2 * m * n * k * itemsize
        tile_bytes = 3 * block * block * itemsize
        fields = ["flops", "block", "nBlocks", "m", "k", "n",
                  "trafficBytes", "naiveTrafficBytes",
                  "trafficRatio", "tileBytes", "fitsL1", "fitsL2"]
        row = {
            "flops": num(flops),
            "block": num(block),
            "nBlocks": num(n_blocks),
            "m": num(m),
            "k": num(k),
            "n": num(n),
            "trafficBytes": num(traffic),
            "naiveTrafficBytes": num(naive_traffic),
            "trafficRatio": num(naive_traffic / traffic
                                if traffic else 0),
            "tileBytes": num(tile_bytes),
            "fitsL1": num(1 if tile_bytes <= 32 * 1024 else 0),
            "fitsL2": num(1 if tile_bytes <= 256 * 1024 else 0),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [out, info])

    return {
        "blockmatmul": (
            block_matmul,
            "[C, info] = blockmatmul(A, B [, block])\n"
            "ضرب ماتریسی بلوکی کش‌آگاه: C=A*B با کاشی‌های "
            "block×block (پیش‌فرض ۳۲) و ترتیب i-k-j حساب می‌شود "
            "تا مجموعهٔ کاری هر گام سه کاشی باشد و هر عنصر "
            "بارگذاری‌شده block بار بازاستفاده شود. info شمار "
            "فلاپ، شمار ضرب بلوکی، بایت ترافیک واقعی کاشی‌ها در "
            "برابر مدل ساده‌لوحانه و جاگرفتن کاشی در L1 و L2 را "
            "دارد.\n"
            "مثال: [C, info] = blockmatmul([1 2; 3 4], "
            "[5 6; 7 8], 1)",
            (-1, 2), "سرعت و پروفایل"),
    }
