"""Phase 176: wavedec / waverec, multilevel Haar wavelet.

Orthonormal Haar: a = (x1+x2)/sqrt(2), d = (x1-x2)/sqrt(2).
Odd lengths are extended by repeating the last sample (symmetric
extension); L records every level length so waverec trims back to
the exact original length. C = [A_N, D_N, ..., D_1] as a row and
L = [len(A_N), len(D_N), ..., len(D_1), len(x)], MATLAB-style.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    SQRT2 = np.sqrt(2.0)

    def check_wavelet(name, v):
        w = text_of(v)
        if w is None or w.strip().lower() not in ("haar", "db1"):
            raise EvalError(
                f"{name}: فقط موجک 'haar' (همان 'db1') پشتیبانی "
                "می‌شود")
        return "haar"

    def dwt_step(x):
        if len(x) % 2:
            x = np.append(x, x[-1])
        even, odd = x[0::2], x[1::2]
        return (even + odd) / SQRT2, (even - odd) / SQRT2

    def idwt_step(a, d, length):
        x = np.empty(2 * len(a))
        x[0::2] = (a + d) / SQRT2
        x[1::2] = (a - d) / SQRT2
        return x[:length]

    def wavedec(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "wavedec دو یا سه ورودی می‌خواهد: "
                "[C, L] = wavedec(x, N, 'haar')")
        arr = H["as_array"](a[0])
        if isinstance(arr, str) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size < 2:
            raise EvalError(
                "wavedec: x بردار عددی با دست‌کم 2 عنصر است")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            raise EvalError("wavedec: x حقیقی و متناهی است")
        level = H["scalar"](a[1])
        if level != int(level) or level < 1:
            raise EvalError("wavedec: N عدد صحیح مثبت است")
        level = int(level)
        max_level = int(np.floor(np.log2(arr.size)))
        if level > max_level:
            raise EvalError(
                f"wavedec: برای {arr.size} نمونه بیشینه سطح "
                f"{max_level} است، نه {level}")
        if len(a) == 3:
            check_wavelet("wavedec", a[2])
        x = arr.ravel().astype(float)
        details = []
        lengths = [len(x)]
        cur = x
        for _ in range(level):
            cur, d = dwt_step(cur)
            details.append(d)
            lengths.append(len(cur))
        # C = [A_N D_N ... D_1]; L = [lenA_N lenD_N ... lenD_1 lenx]
        parts = [cur] + details[::-1]
        C = np.concatenate(parts).reshape(1, -1)
        L = [len(cur)] + [len(d) for d in details[::-1]] + [len(x)]
        return H["multi_out"](
            it, [C, np.array([L], dtype=float)])

    def waverec(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "waverec دو یا سه ورودی می‌خواهد: "
                "x = waverec(C, L, 'haar')")
        C = H["as_array"](a[0])
        L = H["as_array"](a[1])
        if isinstance(C, str) or isinstance(L, str) \
                or C.ndim != 2 or L.ndim != 2 \
                or min(C.shape) != 1 or min(L.shape) != 1:
            raise EvalError("waverec: C و L بردار عددی‌اند")
        if len(a) == 3:
            check_wavelet("waverec", a[2])
        lengths = L.ravel()
        if len(lengths) < 3 or np.any(lengths != np.round(lengths)) \
                or np.any(lengths < 1):
            raise EvalError(
                "waverec: L طول‌های صحیح مثبت است: "
                "[lenA lenD_N ... lenD_1 lenx]")
        lengths = [int(v) for v in lengths]
        if sum(lengths[:-1]) != C.size:
            raise EvalError(
                f"waverec: مجموع طول‌های L ({sum(lengths[:-1])}) "
                f"با شمار C ({C.size}) نمی‌خواند")
        level = len(lengths) - 2
        coeffs = C.ravel().astype(float)
        pos = 0
        cur = coeffs[:lengths[0]]
        pos += lengths[0]
        details = []
        for i in range(level):
            details.append(coeffs[pos:pos + lengths[1 + i]])
            pos += lengths[1 + i]
        # details[0] is D_N ... details[-1] is D_1; rebuild upward.
        # Length before level k (from the top) is recoverable:
        # len at step s is ceil(prev/2); invert with L's own detail
        # lengths: the signal feeding D_j had length in
        # (2*lenD_j - 1, 2*lenD_j], pinned by the next length.
        signal_lengths = [lengths[-1]]
        for i in range(level):
            # length after i+1 decompositions
            prev = signal_lengths[-1]
            signal_lengths.append((prev + 1) // 2)
        for i in range(level):
            d = details[i]
            if len(cur) != len(d):
                raise EvalError(
                    "waverec: طول تقریب و جزئیات یک سطح "
                    "نمی‌خواند")
            target = signal_lengths[level - 1 - i]
            cur = idwt_step(cur, d, target)
        if len(cur) != lengths[-1]:
            raise EvalError("waverec: L با C سازگار نیست")
        return cur.reshape(1, -1)

    cat = "سیگنال و FFT"
    return {
        "wavedec": (wavedec,
                    "[C, L] = wavedec(x, N, 'haar')\n"
                    "تجزیهٔ موجک هار چندسطحی (نرمال‌شده): C بردار [A_N D_N ... D_1] و L طول هر بخش و طول x است. طول فرد با تکرار نمونهٔ آخر گسترش می‌یابد تا waverec دقیق برگردد.\n"
                    "مثال: [C, L] = wavedec([1 2 3 4], 2, 'haar')",
                    (-1, 2), cat),
        "waverec": (waverec,
                    "x = waverec(C, L, 'haar')\n"
                    "بازسازی دقیق از ضرایب wavedec: وارون هار سطح‌به‌سطح و برش به طول اصلی ثبت‌شده در L.\n"
                    "مثال: [C, L] = wavedec([1 2 3 4], 2, 'haar'); x = waverec(C, L, 'haar')",
                    (-1, 1), cat),
    }
