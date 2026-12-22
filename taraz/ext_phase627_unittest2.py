"""Phase 627: unit-test framework, standalone.

The core has matlab.unittest.TestCase with verify* methods inside
test classes; this phase makes the same qualifications callable
anywhere (scripts, CI gates): each verify* returns [ok, message]
instead of throwing, assertEqual throws, propertyTest runs a
property over generated inputs, and testReport summarises a
runtests result array.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def cellstr(names):
        names = list(names)
        return CellArray([[n] for n in names]) if names \
            else CellArray([])

    def kind_of(v):
        t = type(v).__name__
        if t == "ndarray":
            return "logical" if v.dtype == bool else "double"
        return {"str": "char", "StringArray": "string",
                "CellArray": "cell", "StructArray": "struct",
                "FunctionHandle": "function_handle",
                "TableArray": "table"}.get(t, t)

    def class_name_of(v):
        if type(v).__name__ == "ClassObject":
            return v.cls.qualified_name
        return kind_of(v)

    def shape_of(v):
        t = type(v).__name__
        if t == "ndarray":
            s = tuple(int(d) for d in v.shape)
            return s if len(s) >= 2 else s + (1,) * (2 - len(s))
        if isinstance(v, str):
            return (1, len(v))
        if hasattr(v, "shape"):
            return tuple(v.shape)
        return (1, 1)

    def numel_of(v):
        n = 1
        for d in shape_of(v):
            n *= d
        return n

    def deep_equal(a, b, abstol, reltol, path=""):
        """(ok, reason): structural equality with numeric tolerance.
        NaN equals NaN and same-signed Inf equals Inf (isequaln
        semantics); logical never equals double."""
        ta, tb = type(a).__name__, type(b).__name__
        if ta == "ndarray" and tb == "ndarray":
            if (a.dtype == bool) != (b.dtype == bool):
                return False, f"{path}نوع منطقی با عددی برابر نیست"
            if a.shape != b.shape:
                return False, (f"{path}اندازه {a.shape} با "
                               f"{b.shape} نمی‌خواند")
            if a.dtype == bool:
                return (bool(np.all(a == b)),
                        "" if np.all(a == b) else f"{path}مقدار منطقی فرق دارد")
            if np.iscomplexobj(a) or np.iscomplexobj(b):
                a, b = a.astype(complex), b.astype(complex)
            diff = np.abs(a - b)
            tol = abstol + reltol * np.abs(b)
            ok = (diff <= tol) | (np.isnan(a) & np.isnan(b)) \
                | (a == b)
            if bool(np.all(ok)):
                return True, ""
            idx = np.unravel_index(np.argmax(~ok), ok.shape) \
                if ok.size else (0, 0)
            return False, (f"{path}عنصر {tuple(i + 1 for i in idx)}: "
                           f"{a[idx]} با {b[idx]} فرق دارد "
                           f"(رواداری {abstol:g}+{reltol:g}|expected|)")
        if isinstance(a, str) or isinstance(b, str) \
                or ta == "StringArray" or tb == "StringArray":
            xa, xb = text_of(a), text_of(b)
            if xa is not None and xb is not None:
                return xa == xb, "" if xa == xb else \
                    f"{path}متن '{xa}' با '{xb}' فرق دارد"
            if ta == tb == "StringArray" and a.shape == b.shape:
                same = all(x == y for ra, rb in zip(a.data, b.data)
                           for x, y in zip(ra, rb))
                return same, "" if same else f"{path}آرایهٔ رشته فرق دارد"
            return False, f"{path}نوع متنی با {class_name_of(b)} نمی‌خواند"
        if ta == tb == "CellArray":
            if a.shape != b.shape:
                return False, f"{path}اندازهٔ سلول نمی‌خواند"
            for i, (ra, rb) in enumerate(zip(a.data, b.data)):
                for j, (x, y) in enumerate(zip(ra, rb)):
                    ok, why = deep_equal(
                        x, y, abstol, reltol, f"{path}{{{i+1},{j+1}}} ")
                    if not ok:
                        return False, why
            return True, ""
        if ta == tb == "StructArray":
            if a.fields != b.fields or a.shape != b.shape:
                return False, f"{path}فیلد یا اندازهٔ ساختار نمی‌خواند"
            for ra, rb in zip(a.data, b.data):
                for da, db in zip(ra, rb):
                    for f in a.fields:
                        ok, why = deep_equal(
                            da[f], db[f], abstol, reltol, f"{path}.{f} ")
                        if not ok:
                            return False, why
            return True, ""
        if ta == tb == "ClassObject":
            if a.cls.qualified_name != b.cls.qualified_name \
                    or a.shape != b.shape:
                return False, f"{path}کلاس یا اندازهٔ شیء نمی‌خواند"
            if a.enum_member is not None or b.enum_member is not None:
                same = a.enum_member == b.enum_member
                return same, "" if same else \
                    f"{path}عضو enumeration فرق دارد"
            if a.cls.handle:
                same = all(da is db for ra, rb in zip(a.data, b.data)
                           for da, db in zip(ra, rb))
                return same, "" if same else \
                    f"{path}دو شیء handle جدا هستند (هویت، نه مقدار)"
            for ra, rb in zip(a.data, b.data):
                for da, db in zip(ra, rb):
                    for f in da:
                        ok, why = deep_equal(
                            da[f], db[f], abstol, reltol, f"{path}.{f} ")
                        if not ok:
                            return False, why
            return True, ""
        if ta == tb == "FunctionHandle":
            same = a is b or (a.name is not None and a.name == b.name)
            return same, "" if same else f"{path}دستگیره فرق دارد"
        return False, (f"{path}نوع {class_name_of(a)} با "
                       f"{class_name_of(b)} برابر نیست")

    def tolerances(fname, args):
        abstol, reltol = 0.0, 0.0
        opts = H["name_value"](fname, list(args), ["AbsTol", "RelTol"]) \
            if args else {}
        if "AbsTol" in opts:
            abstol = float(H["scalar"](opts["AbsTol"]))
        if "RelTol" in opts:
            reltol = float(H["scalar"](opts["RelTol"]))
        if abstol < 0 or reltol < 0 or math.isnan(abstol) \
                or math.isnan(reltol):
            raise EvalError(f"{fname}: رواداری نامنفی است")
        return abstol, reltol

    def verdict(it, ok, message):
        return H["multi_out"](
            it, [H["logical_scalar"](ok), "" if ok else message])

    def verify_equal(it, a):
        if len(a) < 2:
            raise EvalError(
                "verifyEqual دو ورودی می‌خواهد: "
                "[ok, msg] = verifyEqual(actual, expected)")
        abstol, reltol = tolerances("verifyEqual", a[2:])
        ok, why = deep_equal(a[0], a[1], abstol, reltol)
        return verdict(it, ok, f"verifyEqual: {why}")

    def assert_equal(it, a):
        if len(a) < 2:
            raise EvalError(
                "assertEqual دو ورودی می‌خواهد: "
                "assertEqual(actual, expected)")
        abstol, reltol = tolerances("assertEqual", a[2:])
        ok, why = deep_equal(a[0], a[1], abstol, reltol)
        if not ok:
            raise EvalError(f"assertEqual: {why}")
        return H["logical_scalar"](True)

    def scalar_truth(v):
        if type(v).__name__ == "ndarray" and v.size == 1:
            return bool(v.ravel()[0])
        return None

    def make_verify_bool(fname, want):
        def run(it, a):
            if len(a) != 1:
                raise EvalError(f"{fname} یک ورودی می‌خواهد")
            got = scalar_truth(a[0])
            if got is None:
                return verdict(it, False,
                               f"{fname}: ورودی اسکالر منطقی/عددی نیست")
            return verdict(it, got == want,
                           f"{fname}: مقدار {got} است")
        return run

    def make_verify_empty(fname, want_empty):
        def run(it, a):
            if len(a) != 1:
                raise EvalError(f"{fname} یک ورودی می‌خواهد")
            empty = numel_of(a[0]) == 0
            return verdict(it, empty == want_empty,
                           f"{fname}: numel برابر {numel_of(a[0])} است")
        return run

    def verify_size(it, a):
        if len(a) != 2:
            raise EvalError(
                "verifySize دو ورودی می‌خواهد: verifySize(A, [m n])")
        want = H["as_array"](a[1])
        if isinstance(want, str) or type(want).__name__ != "ndarray":
            raise EvalError("verifySize: اندازه بردار عددی است")
        want = [int(x) for x in want.ravel()]
        got = list(shape_of(a[0]))
        ok = got[:len(want)] == want and \
            all(d == 1 for d in got[len(want):])
        return verdict(it, ok,
                       f"verifySize: اندازه {got} است، {want} خواسته شد")

    def verify_length(it, a):
        if len(a) != 2:
            raise EvalError(
                "verifyLength دو ورودی می‌خواهد: verifyLength(A, n)")
        want = int(H["scalar"](a[1]))
        got = max(shape_of(a[0])) if numel_of(a[0]) else 0
        return verdict(it, got == want,
                       f"verifyLength: طول {got} است، {want} خواسته شد")

    def verify_class(it, a):
        if len(a) != 2 or text_of(a[1]) is None:
            raise EvalError(
                "verifyClass دو ورودی می‌خواهد: verifyClass(x, 'double')")
        want = text_of(a[1])
        got = class_name_of(a[0])
        ok = got == want or (want == "numeric" and got == "double")
        if not ok and type(a[0]).__name__ == "ClassObject":
            cls = a[0].cls
            while cls is not None and not ok:
                ok = want in (cls.name, cls.qualified_name)
                cls = cls.super_def
            ok = ok or (want == "handle" and a[0].cls.handle)
        return verdict(it, ok,
                       f"verifyClass: کلاس {got} است، {want} خواسته شد")

    def verify_substring(it, a):
        if len(a) != 2 or text_of(a[0]) is None \
                or text_of(a[1]) is None:
            raise EvalError(
                "verifySubstring دو متن می‌خواهد: "
                "verifySubstring(text, 'part')")
        ok = text_of(a[1]) in text_of(a[0])
        return verdict(it, ok,
                       f"verifySubstring: '{text_of(a[1])}' در متن نیست")

    def make_verify_compare(fname, op, what):
        def run(it, a):
            if len(a) != 2:
                raise EvalError(f"{fname} دو ورودی می‌خواهد")
            x = H["as_array"](a[0])
            y = H["as_array"](a[1])
            if isinstance(x, str) or isinstance(y, str):
                return verdict(it, False, f"{fname}: ورودی عددی نیست")
            try:
                ok = bool(np.all(op(x, y)))
            except ValueError:
                return verdict(it, False,
                               f"{fname}: ابعاد با هم نمی‌خواند")
            return verdict(it, ok, f"{fname}: باید عنصرعنصر {what} باشد")
        return run

    def verify_error(it, a):
        if len(a) not in (1, 2) \
                or type(a[0]).__name__ != "FunctionHandle":
            raise EvalError(
                "verifyError دستگیره می‌خواهد: "
                "[ok, msg] = verifyError(@() f(), 'taraz:bad')")
        want = text_of(a[1]) if len(a) == 2 else ""
        if want is None:
            raise EvalError("verifyError: شناسهٔ خطا متن است")
        try:
            it.call_handle(a[0], [], 0)
        except EvalError:
            last = getattr(it, "_last_error", None)
            got = getattr(last, "identifier", "") or "" \
                if last is not None else ""
            if want and got != want:
                return verdict(
                    it, False,
                    f"verifyError: شناسهٔ خطا '{got}' است، "
                    f"'{want}' خواسته شد")
            return verdict(it, True, "")
        return verdict(it, False, "verifyError: هیچ خطایی رخ نداد")

    # ---- property-based testing -------------------------------------
    def property_test(it, a):
        if len(a) < 3 or type(a[0]).__name__ != "FunctionHandle" \
                or type(a[1]).__name__ != "FunctionHandle":
            raise EvalError(
                "propertyTest سه ورودی می‌خواهد: "
                "r = propertyTest(@(x) prop(x), @(i) gen(i), n)")
        prop, gen = a[0], a[1]
        n = H["scalar"](a[2])
        if n != int(n) or not 1 <= n <= 100000:
            raise EvalError(
                "propertyTest: n عدد صحیح میان 1 و 100000 است")
        n = int(n)
        opts = H["name_value"]("propertyTest", list(a[3:]), ["Seed"]) \
            if len(a) > 3 else {}
        if "Seed" in opts:
            it.call_named("rng", [opts["Seed"]], 0)
        failures = []
        passed = 0
        for i in range(1, n + 1):
            value = it.call_handle(gen, [num(i)], 1)
            try:
                out = it.call_handle(prop, [value], 1)
                got = scalar_truth(out)
                if got is True:
                    passed += 1
                    continue
                message = "ویژگی نادرست شد" if got is False \
                    else "ویژگی اسکالر منطقی برنگرداند"
            except EvalError as exc:
                message = f"خطا: {exc}"
            failures.append({
                "Index": num(i),
                "Input": CellArray([[value]]),
                "Message": message,
            })
        fields = ["Total", "Passed", "Failed", "PassRate", "Failures"]
        row = {
            "Total": num(n),
            "Passed": num(passed),
            "Failed": num(n - passed),
            "PassRate": num(passed / n),
            "Failures": StructArray(
                ["Index", "Input", "Message"],
                [[f] for f in failures]),
        }
        return StructArray(fields, [[row]])

    # ---- runtests summary -------------------------------------------
    def test_report(it, a):
        if len(a) != 1 or type(a[0]).__name__ != "StructArray" \
                or not {"Name", "Passed", "Failed", "Incomplete",
                        "Duration"} <= set(a[0].fields):
            raise EvalError(
                "testReport نتیجهٔ runtests می‌خواهد: "
                "[s, text] = testReport(runtests('MyTest'))")
        rows = [d for r in a[0].data for d in r]

        def flag(d, name):
            v = d[name]
            return bool(v.ravel()[0]) \
                if type(v).__name__ == "ndarray" and v.size == 1 \
                else False

        total = len(rows)
        passed = sum(1 for d in rows if flag(d, "Passed"))
        failed = [d["Name"] for d in rows if flag(d, "Failed")]
        incomplete = [d["Name"] for d in rows if flag(d, "Incomplete")]
        duration = sum(float(d["Duration"].ravel()[0]) for d in rows
                       if type(d["Duration"]).__name__ == "ndarray"
                       and d["Duration"].size == 1)
        fields = ["Total", "Passed", "Failed", "Incomplete",
                  "PassRate", "TotalDuration", "FailedNames",
                  "IncompleteNames"]
        row = {
            "Total": num(total),
            "Passed": num(passed),
            "Failed": num(len(failed)),
            "Incomplete": num(len(incomplete)),
            "PassRate": num(passed / total if total else 0.0),
            "TotalDuration": num(duration),
            "FailedNames": cellstr(failed),
            "IncompleteNames": cellstr(incomplete),
        }
        lines = [f"تست‌ها: {total}، گذشت: {passed}، "
                 f"شکست: {len(failed)}، ناتمام: {len(incomplete)}"]
        lines += [f"شکست: {name}" for name in failed]
        lines += [f"ناتمام: {name}" for name in incomplete]
        return H["multi_out"](
            it, [StructArray(fields, [[row]]), "\n".join(lines)])

    out = {}
    out["verifyEqual"] = (
        verify_equal,
        "[ok, msg] = verifyEqual(actual, expected[, 'AbsTol', a, "
        "'RelTol', r])\n"
        "برابری ساختاری بی انداختن خطا: عدد با رواداری "
        "|a-b| <= AbsTol + RelTol|expected| و NaN با NaN برابر؛ متن و "
        "سلول و ساختار و شیء مقداری بازگشتی، شیء handle با هویت. "
        "شکست msg فارسی با جای ناهمخوانی می‌دهد.\n"
        "مثال: [ok, msg] = verifyEqual([1 2], [1 2])",
        (-1, 2), "تست واحد")
    out["assertEqual"] = (
        assert_equal,
        "assertEqual(actual, expected[, 'AbsTol', a, 'RelTol', r])\n"
        "همان verifyEqual ولی با خطا هنگام نابرابری؛ برای گیت CI.\n"
        "مثال: assertEqual(1+1, 2)",
        (-1, 1), "تست واحد")
    for fname, fn, sig, desc, ex in [
            ("verifyTrue", make_verify_bool("verifyTrue", True),
             "verifyTrue(x)", "x اسکالر درست است",
             "[ok, msg] = verifyTrue(1 < 2)"),
            ("verifyFalse", make_verify_bool("verifyFalse", False),
             "verifyFalse(x)", "x اسکالر نادرست است",
             "[ok, msg] = verifyFalse(1 > 2)"),
            ("verifyEmpty", make_verify_empty("verifyEmpty", True),
             "verifyEmpty(x)", "x تهی است (numel صفر)",
             "[ok, msg] = verifyEmpty([])"),
            ("verifyNotEmpty", make_verify_empty("verifyNotEmpty", False),
             "verifyNotEmpty(x)", "x ناتهی است",
             "[ok, msg] = verifyNotEmpty([1])")]:
        out[fname] = (
            fn,
            f"[ok, msg] = {sig}\n"
            f"سنجش بی خطا: {desc}؛ خروجی دوم پیام شکست است.\n"
            f"مثال: {ex}",
            (1, 2), "تست واحد")
    out["verifySize"] = (
        verify_size,
        "[ok, msg] = verifySize(A, [m n])\n"
        "اندازهٔ A همان خواسته‌شده است.\n"
        "مثال: [ok, msg] = verifySize(zeros(2, 3), [2 3])",
        (2, 2), "تست واحد")
    out["verifyLength"] = (
        verify_length,
        "[ok, msg] = verifyLength(A, n)\n"
        "طول A (بزرگ‌ترین بعد) برابر n است.\n"
        "مثال: [ok, msg] = verifyLength([1 2 3], 3)",
        (2, 2), "تست واحد")
    out["verifyClass"] = (
        verify_class,
        "[ok, msg] = verifyClass(x, 'double')\n"
        "کلاس x همان است؛ برای شیء زیرکلاس بودن هم می‌گذرد و "
        "'numeric' یعنی double.\n"
        "مثال: [ok, msg] = verifyClass(3, 'double')",
        (2, 2), "تست واحد")
    out["verifySubstring"] = (
        verify_substring,
        "[ok, msg] = verifySubstring(text, 'part')\n"
        "زیررشته در متن هست.\n"
        "مثال: [ok, msg] = verifySubstring('hello', 'ell')",
        (2, 2), "تست واحد")
    for fname, op, what, ex in [
            ("verifyGreaterThan", lambda x, y: x > y, "بزرگ‌تر",
             "[ok, msg] = verifyGreaterThan(3, 2)"),
            ("verifyGreaterThanOrEqualTo", lambda x, y: x >= y,
             "بزرگ‌تر یا مساوی",
             "[ok, msg] = verifyGreaterThanOrEqualTo(2, 2)"),
            ("verifyLessThan", lambda x, y: x < y, "کوچک‌تر",
             "[ok, msg] = verifyLessThan(2, 3)"),
            ("verifyLessThanOrEqualTo", lambda x, y: x <= y,
             "کوچک‌تر یا مساوی",
             "[ok, msg] = verifyLessThanOrEqualTo(2, 2)")]:
        out[fname] = (
            make_verify_compare(fname, op, what),
            f"[ok, msg] = {fname}(actual, bound)\n"
            f"سنجش بی خطا: actual عنصرعنصر {what} bound است.\n"
            f"مثال: {ex}",
            (2, 2), "تست واحد")
    out["verifyError"] = (
        verify_error,
        "[ok, msg] = verifyError(@() f(), 'taraz:bad')\n"
        "دستگیره بی‌ورودی خطایی با همان شناسه می‌اندازد؛ شناسهٔ تهی "
        "یعنی هر خطایی. خطا گرفته می‌شود و پخش نمی‌شود.\n"
        "مثال: [ok, msg] = verifyError(@() error('taraz:x', 'bad'), "
        "'taraz:x')",
        (-1, 2), "تست واحد")
    out["propertyTest"] = (
        property_test,
        "r = propertyTest(@(x) prop(x), @(i) gen(i), n[, 'Seed', s])\n"
        "تست ویژگی‌محور: gen برای i از 1 تا n ورودی می‌سازد و prop "
        "باید اسکالر درست برگرداند؛ نتیجه Total/Passed/Failed/"
        "PassRate و Failures (Index و Input و Message) است. Seed "
        "مولد تصادفی را پیش از اجرا می‌نشاند تا اجرا تکرارپذیر شود.\n"
        "مثال: r = propertyTest(@(x) x*x >= 0, @(i) i-50, 100)",
        (-1, 1), "تست واحد")
    out["testReport"] = (
        test_report,
        "[s, text] = testReport(results)\n"
        "خلاصهٔ نتیجهٔ runtests: شمار کل و گذشت و شکست و ناتمام، "
        "نرخ گذشت، زمان کل و نام تست‌های شکست‌خورده و ناتمام؛ خروجی "
        "دوم گزارش متنی است.\n"
        "مثال: classdef T < matlab.unittest.TestCase; methods (Test); "
        "function t(tc); tc.verifyTrue(true); end; end; end; "
        "[s, text] = testReport(runtests('T'))",
        (1, 2), "تست واحد")
    return out
