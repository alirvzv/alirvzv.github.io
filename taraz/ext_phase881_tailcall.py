"""Phase 881: tail-call optimization (tailcall).

The named recursions are evaluated in accumulator (tail) form
with an explicit loop: the call stack stays at depth 1 no
matter how deep the naive recursion would go, which is exactly
what tail-call optimization buys.  factorial, sum, fibonacci
take n; power takes base and exponent; gcd takes a and b;
collatz returns the step count to reach 1.  info contrasts the
iteration count and max stack (1) with the naive depth.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def integer(value, name, low, high):
        raw = H["scalar"](value)
        if raw != int(raw) or not low <= raw <= high:
            raise EvalError(
                f"tailcall: {name} عدد صحیح میان {low} و {high} است")
        return int(raw)

    def tail_call(it, a):
        if not a:
            raise EvalError(
                "tailcall نام بازگشت و ورودی می‌خواهد: "
                "[v, info] = tailcall('factorial', 10)")
        name = H["text_of"](a[0])
        if name is None:
            raise EvalError("tailcall: نام بازگشت رشته است")
        name = name.strip().lower()
        args = list(a[1:])
        if name in ("factorial", "sum", "fibonacci", "collatz"):
            if len(args) != 1:
                raise EvalError(f"tailcall: '{name}' یک ورودی می‌خواهد")
        elif name in ("power", "gcd"):
            if len(args) != 2:
                raise EvalError(f"tailcall: '{name}' دو ورودی می‌خواهد")
        else:
            raise EvalError(
                "tailcall: نام شناخته نیست؛ نام‌ها: factorial sum "
                "fibonacci power gcd collatz")
        if name == "factorial":
            n = integer(args[0], "n", 0, 170)
            value, acc, iterations = 1.0, 1.0, 0
            k = n
            while k > 1:
                acc *= k
                k -= 1
                iterations += 1
            value = acc
            naive_depth = n + 1
        elif name == "sum":
            n = integer(args[0], "n", 0, 10000000)
            acc, k, iterations = 0.0, n, 0
            while k > 0:
                acc += k
                k -= 1
                iterations += 1
            value = acc
            naive_depth = n + 1
        elif name == "fibonacci":
            n = integer(args[0], "n", 0, 1476)
            first, second, iterations = 0.0, 1.0, 0
            k = n
            while k > 0:
                first, second = second, first + second
                k -= 1
                iterations += 1
            value = first
            naive_depth = n + 1
        elif name == "power":
            base = float(H["scalar"](args[0]))
            if not math.isfinite(base):
                raise EvalError("tailcall: پایه متناهی است")
            exp = integer(args[1], "توان", 0, 10000)
            acc, k, iterations = 1.0, exp, 0
            while k > 0:
                acc *= base
                k -= 1
                iterations += 1
            value = acc
            naive_depth = exp + 1
        elif name == "gcd":
            x = integer(args[0], "a", 0, 10 ** 15)
            y = integer(args[1], "b", 0, 10 ** 15)
            if x == 0 and y == 0:
                raise EvalError(
                    "tailcall: gcd هر دو صفر تعریف ندارد")
            iterations = 0
            while y:
                x, y = y, x % y
                iterations += 1
            value = float(x)
            naive_depth = iterations + 1
        else:  # collatz
            n = integer(args[0], "n", 1, 10 ** 12)
            steps = 0
            k = n
            while k != 1:
                k = k // 2 if k % 2 == 0 else 3 * k + 1
                steps += 1
                if steps > 100000:
                    raise EvalError(
                        "tailcall: گام‌های کولاتز از سقف گذشت")
            value = float(steps)
            iterations = steps
            naive_depth = steps + 1
        fields = ["name", "iterations", "maxStack", "naiveDepth",
                  "stackSaved"]
        row = {
            "name": name,
            "iterations": num(iterations),
            "maxStack": num(1),
            "naiveDepth": num(naive_depth),
            "stackSaved": num(naive_depth - 1),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(value), info])

    return {
        "tailcall": (
            tail_call,
            "[v, info] = tailcall(name, ...)\n"
            "بهینه‌سازی فراخوانی دمی: بازگشت‌های نام‌دار با "
            "انباشتگر و حلقهٔ صریح اجرا می‌شوند و ژرفای پشته "
            "همیشه ۱ می‌ماند، هر قدر بازگشت ساده‌لوحانه ژرف شود. "
            "factorial و sum و fibonacci یک n می‌گیرند، power "
            "پایه و توان، gcd دو عدد، و collatz شمار گام تا رسیدن "
            "به ۱ را برمی‌گرداند. info شمار تکرار و ژرفای "
            "ساده‌لوحانه و پشتهٔ ذخیره‌شده را دارد.\n"
            "مثال: [v, info] = tailcall('factorial', 10)",
            (-1, 2), "سرعت و پروفایل"),
    }
