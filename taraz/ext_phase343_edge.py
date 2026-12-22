"""Phase 343: edge detection -- Canny, Sobel, Prewitt, Roberts,
LoG and zero-crossing.

imgradient (phase 178) returns gradient magnitude/direction; this
phase is the MATLAB edge() decision layer on top: thresholded
gradient methods, the full Canny pipeline (Gaussian smoothing,
gradient, non-maximum suppression, double-threshold hysteresis),
and Laplacian-of-Gaussian zero crossings.

BW = edge(I)                       Sobel, automatic threshold
[BW, thresh] = edge(I, 'canny', [low high], sigma)
BW = edge(I, 'sobel', thresh)      also 'prewitt' 'roberts' 'log'

Thresholds are fractions of the maximum gradient magnitude in
[0, 1]; the threshold actually used is returned as second output.
"""
import math
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def image(name, v):
        if H["text_of"](v) is not None:
            raise EvalError(f"{name}: تصویر باید ماتریس عددی باشد، نه رشته")
        try:
            arr = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: تصویر باید ماتریس عددی باشد") from None
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0:
            raise EvalError(f"{name}: تصویر خاکستری دوبعدی ناتهی می‌خواهد")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"{name}: تصویر باید حقیقی باشد")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: تصویر باید متناهی باشد")
        return arr

    def conv2(img, k):
        pr, pc = k.shape[0] // 2, k.shape[1] // 2
        P = np.pad(img, ((pr, pr), (pc, pc)), mode="edge")
        out = np.zeros(img.shape)
        for i in range(k.shape[0]):
            for j in range(k.shape[1]):
                if k[i, j] != 0:
                    out += k[i, j] * P[i:i + img.shape[0],
                                       j:j + img.shape[1]]
        return out

    def gauss_smooth(img, sigma):
        size = int(math.ceil(3 * sigma)) * 2 + 1
        x = np.arange(size) - size // 2
        k = np.exp(-(x ** 2) / (2 * sigma ** 2))
        k /= k.sum()
        tmp = conv2(img, k.reshape(-1, 1))
        return conv2(tmp, k.reshape(1, -1))

    GRAD = {
        "sobel": (np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=float) / 8,
                  np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           dtype=float) / 8),
        "prewitt": (np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
                             dtype=float) / 6,
                    np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
                             dtype=float) / 6),
        "roberts": (np.array([[0, 1], [-1, 0]], dtype=float),
                    np.array([[1, 0], [0, -1]], dtype=float)),
    }

    def gradient(img, method):
        kx, ky = GRAD[method]
        if method == "roberts":
            # 2x2 kernels: pad bottom/right by replication.
            P = np.pad(img, ((0, 1), (0, 1)), mode="edge")
            gx = P[:-1, 1:] - P[1:, :-1]
            gy = P[:-1, :-1] - P[1:, 1:]
            return gx, gy
        return conv2(img, kx), conv2(img, ky)

    def frac_threshold(name, v, what="آستانه"):
        if v is None:
            return None
        t = np.asarray(H["as_array"](v), dtype=float).ravel()
        if t.size not in (1, 2) or not np.all(np.isfinite(t)) \
                or np.any(t < 0) or np.any(t > 1):
            raise EvalError(f"{name}: {what} کسرهایی میان 0 و 1 از "
                            "بیشینهٔ اندازهٔ گرادیان است")
        return t

    def canny(img, low, high, sigma):
        smooth = gauss_smooth(img, sigma)
        gx, gy = gradient(smooth, "sobel")
        mag = np.hypot(gx, gy)
        peak = mag.max()
        if peak == 0:
            return np.zeros(img.shape, dtype=bool)
        # Non-maximum suppression along the quantised gradient
        # direction (4 sectors), borders suppressed.
        ang = (np.degrees(np.arctan2(gy, gx)) + 180) % 180
        nms = np.zeros_like(mag)
        P = np.pad(mag, 1, mode="constant")
        centre = P[1:-1, 1:-1]
        neighbours = {
            0: (P[1:-1, :-2], P[1:-1, 2:]),        # gradient ~E-W
            1: (P[:-2, 2:], P[2:, :-2]),           # NE-SW
            2: (P[:-2, 1:-1], P[2:, 1:-1]),        # N-S
            3: (P[:-2, :-2], P[2:, 2:]),           # NW-SE
        }
        sector = ((ang + 22.5) // 45).astype(int) % 4
        keep = np.zeros(img.shape, dtype=bool)
        for s_idx, (n1, n2) in neighbours.items():
            keep |= (sector == s_idx) & (centre >= n1) & (centre >= n2)
        keep[0, :] = keep[-1, :] = False
        keep[:, 0] = keep[:, -1] = False
        strong = keep & (mag >= high * peak)
        weak = keep & (mag >= low * peak)
        # Hysteresis: weak pixels connected (8-neighbourhood) to a
        # strong pixel survive.
        out = strong.copy()
        dq = deque(zip(*np.where(strong)))
        seen = strong.copy()
        h, w = img.shape
        while dq:
            r, c = dq.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w \
                            and weak[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        out[nr, nc] = True
                        dq.append((nr, nc))
        return out

    def log_edges(img, thresh, sigma):
        smooth = gauss_smooth(img, sigma)
        lap = conv2(smooth, np.array([[0, 1, 0], [1, -4, 1],
                                      [0, 1, 0]], dtype=float))
        # Zero crossing: sign change with a neighbour, with the
        # jump across the crossing above thresh * max jump.
        jumps = np.zeros(img.shape)
        cross = np.zeros(img.shape, dtype=bool)
        for dr, dc in ((0, 1), (1, 0)):
            a = lap[:img.shape[0] - dr or None,
                    :img.shape[1] - dc or None] if (dr or dc) else lap
            b = lap[dr:, dc:]
            sign_change = (a > 0) != (b > 0)
            jump = np.abs(a - b)
            tgt = (slice(0, img.shape[0] - dr), slice(0, img.shape[1] - dc))
            cross[tgt] |= sign_change
            jumps[tgt] = np.maximum(jumps[tgt],
                                    np.where(sign_change, jump, 0))
        peak = jumps.max()
        if peak == 0:
            return np.zeros(img.shape, dtype=bool)
        return cross & (jumps >= thresh * peak)

    def edge(it, a):
        if len(a) not in (1, 2, 3, 4):
            raise EvalError("edge یک تا چهار ورودی می‌خواهد: "
                            "[BW, thresh] = edge(I, 'canny', "
                            "[low high], sigma)")
        img = image("edge", a[0])
        method = "sobel"
        if len(a) >= 2:
            m = H["text_of"](a[1])
            if m is None or m.strip().lower() not in (
                    "sobel", "prewitt", "roberts", "canny", "log",
                    "zerocross"):
                raise EvalError("edge: روش یکی از 'sobel' و 'prewitt' و "
                                "'roberts' و 'canny' و 'log' است")
            method = m.strip().lower()
        thresh_in = frac_threshold("edge", a[2] if len(a) >= 3 else None)
        sigma = 1.4
        if len(a) == 4:
            sigma = float(H["scalar"](a[3]))
            if not np.isfinite(sigma) or sigma <= 0:
                raise EvalError("edge: sigma باید مثبت و متناهی باشد")
        if method == "canny":
            if thresh_in is None:
                low, high = 0.04, 0.10
            elif thresh_in.size == 1:
                high = float(thresh_in[0])
                low = 0.4 * high
            else:
                low, high = float(thresh_in[0]), float(thresh_in[1])
            if low > high:
                raise EvalError("edge: در کنی low نباید از high بزرگ‌تر باشد")
            bw = canny(img, low, high, sigma)
            used = np.array([[low, high]])
        elif method in ("log", "zerocross"):
            thresh = float(thresh_in[0]) if thresh_in is not None else 0.1
            bw = log_edges(img, thresh, sigma if len(a) == 4 else 2.0)
            used = np.array([[thresh]])
        else:
            gx, gy = gradient(img, method)
            mag = np.hypot(gx, gy)
            peak = mag.max()
            thresh = float(thresh_in[0]) if thresh_in is not None else 0.1
            bw = (mag >= thresh * peak) if peak > 0 \
                else np.zeros(img.shape, dtype=bool)
            used = np.array([[thresh]])
        return multi_out(it, [bw, used])

    cat = "پردازش تصویر"
    return {"edge": (
        edge,
        "[BW, thresh] = edge(I, method, thresh, sigma)\n"
        "تشخیص لبهٔ تصویر خاکستری: method یکی از 'sobel' (پیش‌فرض) و "
        "'prewitt' و 'roberts' و 'canny' و 'log' است. کنی خط لولهٔ "
        "کامل است: هموارسازی گاوسی با sigma، گرادیان، سرکوب "
        "غیربیشینه و پسماند دوآستانه‌ای [low high]. آستانه‌ها کسرهایی "
        "از بیشینهٔ اندازهٔ گرادیان‌اند و آستانهٔ به‌کاررفته در خروجی "
        "دوم برمی‌گردد؛ BW منطقی است.\n"
        "مثال: BW = edge([zeros(8,4) 100*ones(8,4)], 'canny')",
        (-1, 2), cat)}
