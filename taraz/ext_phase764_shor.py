"""Phase 764: shor -- Shor factoring by simulated period finding.

Genuine state-vector simulation of the quantum part: a counting
register of t = 2*ceil(log2(N)) qubits in uniform superposition
controls modular multiplication by a^y on a work register holding
|1>, the inverse QFT (via FFT) is applied to the counting
register, and outcomes are tried in descending probability order.
Continued fractions turn y/2^t into a candidate period (small
multiples included), the period is verified by a^r = 1 mod N, and
the factors come from gcd(a^(r/2) -/+ 1, N).  Standard classical
preprocessing (even N, perfect powers, gcd(a, N) > 1) is reported
as such in info.method.  The state vector caps N at 127.
"""
import math
from fractions import Fraction


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def is_prime(n):
        if n < 2:
            return False
        p = 2
        while p * p <= n:
            if n % p == 0:
                return False
            p += 1 if p == 2 else 2
        return True

    def perfect_power(n):
        for e in range(2, int(math.log2(n)) + 1):
            b = round(n ** (1.0 / e))
            for cand in (b - 1, b, b + 1):
                if cand >= 2 and cand ** e == n:
                    return cand, e
        return None

    def qpe_probabilities(n_val, base):
        m = math.ceil(math.log2(n_val))
        t = 2 * m
        total = 1 << t
        width = 1 << m
        state = np.zeros((total, width), dtype=complex)
        state[:, 1] = 1.0 / math.sqrt(total)
        xs = np.arange(width)
        inside = xs < n_val
        nxt = np.zeros_like(state)
        for y in range(total):
            dest = xs.copy()
            dest[inside] = (pow(base, y, n_val) * xs[inside]) % n_val
            nxt[y, dest] = state[y, xs]
        # Inverse QFT on the counting axis: numpy's forward FFT is
        # sum_y exp(-2*pi*i*y*z/T), exactly the adjoint transform.
        state = np.fft.fft(nxt, axis=0) / math.sqrt(total)
        return np.sum(np.abs(state) ** 2, axis=1), t

    def period_from_qpe(n_val, base):
        probs, t = qpe_probabilities(n_val, base)
        order = np.argsort(-probs)
        for y in order[:64]:
            y = int(y)
            if y == 0 or probs[y] < 1e-10:
                continue
            denom = Fraction(y, 1 << t).limit_denominator(n_val) \
                .denominator
            for mult in range(1, 9):
                r = denom * mult
                if r >= n_val:
                    break
                if pow(base, r, n_val) != 1:
                    continue
                # Smallest verified multiple for this outcome; if
                # it is unusable (odd, half = -1, trivial gcds --
                # it may be a multiple of the true period), move
                # on to the next outcome rather than giving up.
                if r % 2 == 0:
                    half = pow(base, r // 2, n_val)
                    if half != n_val - 1:
                        p = math.gcd(half - 1, n_val)
                        q = math.gcd(half + 1, n_val)
                        if 1 < p < n_val and 1 < q < n_val:
                            return (r, p, q), t, float(probs[y])
                break
        return None, t, 0.0

    def shor(it, a):
        if len(a) not in (1, 2):
            raise EvalError("shor یک یا دو ورودی می‌خواهد: "
                            "[f, info] = shor(N, base)")
        try:
            n_val = float(H["scalar"](a[0]))
        except (EvalError, TypeError, ValueError):
            raise EvalError("shor: N باید عدد صحیح مرکب باشد") \
                from None
        if n_val != int(n_val) or not 4 <= n_val <= 127:
            raise EvalError("shor: N عدد صحیح مرکب میان ۴ و ۱۲۷ "
                            "است (سقف شبیه‌سازی بردار حالت)")
        n_val = int(n_val)
        if is_prime(n_val):
            raise EvalError("shor: عدد اول عامل نابدیهی ندارد")
        given_base = None
        if len(a) == 2:
            try:
                given_base = float(H["scalar"](a[1]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("shor: پایه عدد صحیح است") from None
            if given_base != int(given_base) \
                    or not 2 <= given_base < n_val:
                raise EvalError("shor: پایه عدد صحیح میان ۲ و "
                                "N-1 است")
            given_base = int(given_base)

        def finish(p, q, base, period, t, prob, method, attempts):
            fields = ["base", "period", "countingQubits",
                      "outcomeProb", "method", "attempts"]
            row = {
                "base": num(base),
                "period": num(period),
                "countingQubits": num(t),
                "outcomeProb": num(prob),
                "method": method,
                "attempts": num(attempts),
            }
            info = StructArray(fields, [[row]])
            factors = np.array([[float(min(p, q)),
                                 float(max(p, q))]])
            return multi_out(it, [factors, info])

        if given_base is None and n_val % 2 == 0:
            return finish(2, n_val // 2, 0, 0, 0, 0.0, "even", 0)
        if given_base is None:
            pp = perfect_power(n_val)
            if pp is not None:
                return finish(pp[0], n_val // pp[0], 0, 0, 0, 0.0,
                              "perfectpower", 0)
        bases = [given_base] if given_base is not None \
            else list(range(2, n_val))
        attempts = 0
        for base in bases:
            attempts += 1
            g = math.gcd(base, n_val)
            if g > 1:
                return finish(g, n_val // g, base, 0, 0, 0.0,
                              "gcd", attempts)
            found, t, prob = period_from_qpe(n_val, base)
            if found is not None:
                r, p, q = found
                if p * q != n_val:
                    # gcd factors need not multiply to N for
                    # multi-prime N; report a true factor pair.
                    q = n_val // p
                return finish(p, q, base, r, t, prob, "qpe",
                              attempts)
            if given_base is not None:
                raise EvalError(
                    "shor: این پایه دورهٔ زوجِ سودمند نداد "
                    "(دوره فرد است یا a^(r/2) برابر ‎-1‎ پیمانهٔ N "
                    "شد)؛ پایهٔ دیگری برگزینید")
        raise EvalError("shor: هیچ پایه‌ای دورهٔ سودمند نداد")

    return {"shor": (
        shor,
        "[f, info] = shor(N, base)\n"
        "تجزیهٔ عدد مرکب N (۴ تا ۱۲۷) به روش شور با شبیه‌سازی "
        "واقعی بردار حالت: ثبات شمارش با ۲*ceil(log2(N)) کیوبیت، "
        "ضرب پیمانه‌ای کنترل‌شده، تبدیل فوریهٔ وارون کوانتومی و "
        "کسر مسلسل برای دورهٔ r، سپس عامل‌ها از "
        "gcd(a^(r/2)-1,N) و gcd(a^(r/2)+1,N). پایه پیش‌فرض از ۲ "
        "آغاز می‌شود و تا یافتن دورهٔ سودمند پیش می‌رود؛ info "
        "پایه، دوره، شمار کیوبیت شمارش، احتمال پیامد به‌کاررفته "
        "و روش ('qpe' یا پیش‌پردازش کلاسیک 'even' و "
        "'perfectpower' و 'gcd') را می‌دهد.\n"
        "مثال: [f, info] = shor(21)",
        (-1, 2), "کوانتوم و کدگذاری")}
