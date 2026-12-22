"""Phase 616: arguments-block validators as standalone functions.

The core language already enforces {mustBePositive, ...} inside an
arguments block, but the validator functions themselves were not
callable.  This phase registers the MATLAB mustBe* family as ordinary
builtins (same semantics: element-wise, vacuous truth on empty input,
Persian EvalError on failure), plus validateattributes (class list +
attribute list, the pre-arguments validation API) and narginchk /
nargoutchk (caller arity guards).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    CellArray = H["CellArray"]

    def kind_of(v):
        t = type(v).__name__
        if t == "ndarray":
            return "logical" if v.dtype == bool else "double"
        return {"str": "char", "StringArray": "string",
                "CellArray": "cell", "StructArray": "struct",
                "FunctionHandle": "function_handle",
                "TableArray": "table", "SparseArray": "double",
                "GpuArray": "gpuArray", "MapObject": "containers.Map",
                "DictionaryObject": "dictionary",
                "CleanupObject": "onCleanup",
                "DateTimeArray": "datetime",
                "DurationArray": "duration",
                "CategoricalArray": "categorical"}.get(t, t)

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

    def numeric_array(fname, v):
        """Float/complex ndarray view, or a Persian type error."""
        t = type(v).__name__
        if t == "ndarray":
            return v.astype(float) if v.dtype == bool else v
        if t == "SparseArray":
            return v.full()
        if t == "GpuArray":
            return v.data
        raise EvalError(
            f"{fname}: ورودی باید عددی یا منطقی باشد، "
            f"{class_name_of(v)} آمد")

    def fail(fname, what):
        raise EvalError(f"{fname}: ورودی باید {what} باشد")

    # ---- element-wise numeric predicates: name -> (test, Persian) --
    elementwise = {
        "mustBePositive": (lambda a: np.all(a > 0), "مثبت (بزرگ‌تر از صفر)"),
        "mustBeNegative": (lambda a: np.all(a < 0), "منفی (کوچک‌تر از صفر)"),
        "mustBeNonpositive": (lambda a: np.all(a <= 0), "نامثبت (کوچک‌تر یا مساوی صفر)"),
        "mustBeNonnegative": (lambda a: np.all(a >= 0), "نامنفی (بزرگ‌تر یا مساوی صفر)"),
        "mustBeNonzero": (lambda a: np.all(a != 0), "ناصفر"),
        "mustBeInteger": (lambda a: np.all(np.isfinite(a))
                          and np.all(a == np.floor(a)), "عدد صحیح"),
        "mustBeFinite": (lambda a: np.all(np.isfinite(a)), "متناهی (بی Inf و NaN)"),
        "mustBeNonNan": (lambda a: not np.any(np.isnan(a)), "بی NaN"),
    }

    def make_elementwise(fname):
        test, what = elementwise[fname]

        def run(it, a):
            if len(a) != 1:
                raise EvalError(f"{fname} یک ورودی می‌خواهد: {fname}(x)")
            arr = numeric_array(fname, a[0])
            if np.iscomplexobj(arr) and fname != "mustBeFinite":
                # ordering predicates are meaningless on complex data;
                # MATLAB rejects them too (finite is the exception)
                if fname in ("mustBeNonNan",):
                    ok = not (np.any(np.isnan(arr.real))
                              or np.any(np.isnan(arr.imag)))
                    if not ok:
                        fail(fname, what)
                    return H["empty_array"]()
                raise EvalError(
                    f"{fname}: ورودی مختلط نمی‌گیرد؛ نخست real یا abs بگیر")
            if not bool(test(arr)):
                fail(fname, what)
            return H["empty_array"]()
        return run

    def must_be_real(it, a):
        if len(a) != 1:
            raise EvalError("mustBeReal یک ورودی می‌خواهد: mustBeReal(x)")
        arr = numeric_array("mustBeReal", a[0])
        if np.iscomplexobj(arr):
            fail("mustBeReal", "حقیقی (بی بخش موهومی)")
        return H["empty_array"]()

    def must_be_nonempty(it, a):
        if len(a) != 1:
            raise EvalError("mustBeNonempty یک ورودی می‌خواهد")
        if numel_of(a[0]) == 0:
            fail("mustBeNonempty", "ناتهی")
        return H["empty_array"]()

    def must_be_numeric(it, a):
        if len(a) != 1:
            raise EvalError("mustBeNumeric یک ورودی می‌خواهد")
        if kind_of(a[0]) != "double":
            fail("mustBeNumeric", f"عددی (double)؛ {class_name_of(a[0])} آمد")
        return H["empty_array"]()

    def must_be_numeric_or_logical(it, a):
        if len(a) != 1:
            raise EvalError("mustBeNumericOrLogical یک ورودی می‌خواهد")
        if kind_of(a[0]) not in ("double", "logical"):
            fail("mustBeNumericOrLogical",
                 f"عددی یا منطقی؛ {class_name_of(a[0])} آمد")
        return H["empty_array"]()

    def is_text(v):
        t = type(v).__name__
        if isinstance(v, str) or t == "StringArray":
            return True
        if t == "CellArray":
            return all(isinstance(x, str)
                       or type(x).__name__ == "StringArray"
                       and x.size == 1
                       for row in v.data for x in row)
        return False

    def must_be_text(it, a):
        if len(a) != 1:
            raise EvalError("mustBeText یک ورودی می‌خواهد")
        if not is_text(a[0]):
            fail("mustBeText", f"متن (char یا string یا cellstr)؛ "
                               f"{class_name_of(a[0])} آمد")
        return H["empty_array"]()

    def must_be_text_scalar(it, a):
        if len(a) != 1:
            raise EvalError("mustBeTextScalar یک ورودی می‌خواهد")
        v = a[0]
        ok = isinstance(v, str) or (
            type(v).__name__ == "StringArray" and v.size == 1)
        if not ok:
            fail("mustBeTextScalar", "متن اسکالر (یک char یا یک string)")
        return H["empty_array"]()

    def must_be_scalar_or_empty(it, a):
        if len(a) != 1:
            raise EvalError("mustBeScalarOrEmpty یک ورودی می‌خواهد")
        if numel_of(a[0]) > 1:
            fail("mustBeScalarOrEmpty", "اسکالر یا تهی")
        return H["empty_array"]()

    def must_be_vector(it, a):
        if len(a) != 1:
            raise EvalError("mustBeVector یک ورودی می‌خواهد")
        s = shape_of(a[0])
        if numel_of(a[0]) == 0 or sum(1 for d in s if d > 1) > 1:
            fail("mustBeVector", "بردار ناتهی (سطر یا ستون)")
        return H["empty_array"]()

    def must_be_nonmissing(it, a):
        if len(a) != 1:
            raise EvalError("mustBeNonmissing یک ورودی می‌خواهد")
        v = a[0]
        t = type(v).__name__
        bad = False
        if t == "ndarray" and v.dtype != bool:
            bad = bool(np.any(np.isnan(v))) if v.size else False
        elif t in ("StringArray", "CategoricalArray"):
            bad = any(x is None for row in v.data for x in row)
        elif t == "DateTimeArray":
            bad = any(isinstance(x, float) and math.isnan(x)
                      for row in v.data for x in row)
        if bad:
            fail("mustBeNonmissing", "بی مقدار گمشده (NaN یا <missing> یا NaT)")
        return H["empty_array"]()

    def bound_scalar(fname, v):
        arr = numeric_array(fname, v)
        if arr.size != 1 or np.iscomplexobj(arr):
            raise EvalError(f"{fname}: کران باید عدد حقیقی اسکالر باشد")
        return float(arr.ravel()[0])

    def make_compare(fname, op, what):
        def run(it, a):
            if len(a) != 2:
                raise EvalError(f"{fname} دو ورودی می‌خواهد: {fname}(x, bound)")
            arr = numeric_array(fname, a[0])
            if np.iscomplexobj(arr):
                raise EvalError(f"{fname}: ورودی مختلط نمی‌گیرد")
            bound = bound_scalar(fname, a[1])
            if not bool(np.all(op(arr, bound))):
                fail(fname, f"{what} {bound:g}")
            return H["empty_array"]()
        return run

    def must_be_in_range(it, a):
        if len(a) not in (3, 4, 5):
            raise EvalError(
                "mustBeInRange سه تا پنج ورودی می‌خواهد: "
                "mustBeInRange(x, lo, hi[, 'exclude-lower'][, 'exclude-upper'])")
        arr = numeric_array("mustBeInRange", a[0])
        if np.iscomplexobj(arr):
            raise EvalError("mustBeInRange: ورودی مختلط نمی‌گیرد")
        lo = bound_scalar("mustBeInRange", a[1])
        hi = bound_scalar("mustBeInRange", a[2])
        if lo > hi:
            raise EvalError("mustBeInRange: باید lo <= hi باشد")
        excl_lo = excl_hi = False
        for extra in a[3:]:
            t = text_of(extra)
            if t == "exclude-lower":
                excl_lo = True
            elif t == "exclude-upper":
                excl_hi = True
            else:
                raise EvalError(
                    "mustBeInRange: گزینه فقط 'exclude-lower' یا "
                    "'exclude-upper' است")
        lo_ok = arr > lo if excl_lo else arr >= lo
        hi_ok = arr < hi if excl_hi else arr <= hi
        if not bool(np.all(lo_ok & hi_ok)):
            fail("mustBeInRange",
                 f"در بازهٔ {'(' if excl_lo else '['}{lo:g}, {hi:g}"
                 f"{')' if excl_hi else ']'}")
        return H["empty_array"]()

    def text_items(v):
        t = type(v).__name__
        if isinstance(v, str):
            return [v]
        if t == "StringArray":
            return [x for row in v.data for x in row]
        if t == "CellArray":
            out = []
            for row in v.data:
                for x in row:
                    tx = text_of(x)
                    if tx is None:
                        return None
                    out.append(tx)
            return out
        return None

    def must_be_member(it, a):
        if len(a) != 2:
            raise EvalError("mustBeMember دو ورودی می‌خواهد: mustBeMember(x, set)")
        x, allowed = a
        tx, ta = text_items(x), text_items(allowed)
        if tx is not None or ta is not None:
            if tx is None or ta is None:
                raise EvalError(
                    "mustBeMember: هر دو ورودی یا عددی‌اند یا متنی")
            if not all(v in ta for v in tx):
                fail("mustBeMember", "عضو مجموعهٔ داده‌شده")
            return H["empty_array"]()
        arr = numeric_array("mustBeMember", x)
        ref = numeric_array("mustBeMember", allowed)
        if arr.size and not bool(np.all(np.isin(arr, ref))):
            fail("mustBeMember", "عضو مجموعهٔ داده‌شده")
        return H["empty_array"]()

    def isa_name(v, name):
        if type(v).__name__ == "ClassObject":
            cls = v.cls
            while cls is not None:
                if name in (cls.name, cls.qualified_name):
                    return True
                cls = cls.super_def
            if name == "handle" and v.cls.handle:
                return True
            if name == "matlab.mixin.Copyable" and v.cls.copyable:
                return True
            return False
        k = kind_of(v)
        if name == "numeric":
            return k == "double"
        if name == "float":
            return k == "double"
        return k == name

    def class_list(fname, v):
        t = text_of(v)
        if t is not None:
            return [t]
        items = text_items(v)
        if items is None or not items:
            raise EvalError(
                f"{fname}: نام کلاس رشته یا سلول رشته‌هاست")
        return items

    def must_be_a(it, a):
        if len(a) != 2:
            raise EvalError("mustBeA دو ورودی می‌خواهد: mustBeA(x, 'double')")
        names = class_list("mustBeA", a[1])
        if not any(isa_name(a[0], n) for n in names):
            fail("mustBeA",
                 f"از کلاس {' یا '.join(names)}؛ "
                 f"{class_name_of(a[0])} آمد")
        return H["empty_array"]()

    # ---- validateattributes ----------------------------------------
    value_attrs = {"size", "numel", "ncols", "nrows", "ndims",
                   "<", "<=", ">", ">=", "==", "~="}
    flag_attrs = {"positive", "negative", "nonnegative",
                  "nonpositive", "nonzero", "integer", "finite",
                  "real", "nonnan", "nonempty", "scalar", "vector",
                  "row", "column", "2d", "square", "diag",
                  "increasing", "decreasing", "nondecreasing",
                  "nonincreasing", "odd", "even", "binary",
                  "nonsparse", "sparse"}

    def validateattributes(it, a):
        if len(a) < 3:
            raise EvalError(
                "validateattributes سه ورودی می‌خواهد: "
                "validateattributes(A, {'double'}, {'positive'})")
        v = a[0]
        classes = class_list("validateattributes", a[1])
        attrs = text_items(a[2]) if type(a[2]).__name__ == "CellArray" \
            else None
        if attrs is None and type(a[2]).__name__ == "CellArray":
            # attribute list mixes text flags with numeric values
            attrs = [text_of(x) if text_of(x) is not None else x
                     for row in a[2].data for x in row]
        if attrs is None:
            raise EvalError(
                "validateattributes: ویژگی‌ها سلول‌آرایه‌اند: "
                "{'positive', 'size', [2 3]}")
        # optional argIndex / varName / funcName for the message
        where = "ورودی"
        rest = list(a[3:])
        if rest and type(rest[0]).__name__ == "ndarray":
            where = f"ورودی شمارهٔ {int(H['scalar'](rest[0]))}"
            rest = rest[1:]
        if rest and text_of(rest[0]) is not None:
            where = f"ورودی '{text_of(rest[0])}'"
            rest = rest[1:]
        if rest and text_of(rest[0]) is not None:
            where += f" تابع {text_of(rest[0])}"
        if not any(isa_name(v, c) for c in classes):
            raise EvalError(
                f"validateattributes: {where} باید از کلاس "
                f"{' یا '.join(classes)} باشد، {class_name_of(v)} آمد")
        shape = shape_of(v)
        i = 0
        while i < len(attrs):
            attr = attrs[i]
            if not isinstance(attr, str):
                raise EvalError(
                    "validateattributes: نام ویژگی رشته است؛ مقدار "
                    "ویژگی پس از نامش می‌آید")
            key = attr.strip().lower()
            val = None
            if key in value_attrs:
                if i + 1 >= len(attrs):
                    raise EvalError(
                        f"validateattributes: ویژگی '{attr}' مقدار "
                        "می‌خواهد")
                val = attrs[i + 1]
                i += 2
            elif key in flag_attrs:
                i += 1
            else:
                raise EvalError(
                    f"validateattributes: ویژگی '{attr}' شناخته نیست")
            check_attr(where, v, shape, key, val)
        return H["empty_array"]()

    def check_attr(where, v, shape, key, val):
        def bad(what):
            raise EvalError(
                f"validateattributes: {where} باید {what} باشد")
        if key == "nonempty":
            if numel_of(v) == 0:
                bad("ناتهی")
            return
        if key == "scalar":
            if numel_of(v) != 1:
                bad("اسکالر")
            return
        if key == "vector":
            if numel_of(v) == 0 or sum(1 for d in shape if d > 1) > 1:
                bad("بردار ناتهی")
            return
        if key == "row":
            if shape[0] != 1 or numel_of(v) == 0:
                bad("بردار سطری")
            return
        if key == "column":
            if shape[1] != 1 or numel_of(v) == 0:
                bad("بردار ستونی")
            return
        if key == "2d":
            if len(shape) > 2:
                bad("دوبعدی")
            return
        if key == "square":
            if shape[0] != shape[1]:
                bad("مربعی")
            return
        if key == "size":
            want = numeric_array("validateattributes", val).ravel()
            finite = want[~np.isnan(want)]
            if want.size < 2 or np.any(finite != np.floor(finite)) \
                    or np.any(finite < 0):
                raise EvalError(
                    "validateattributes: مقدار 'size' بردار اندازهٔ "
                    "نامنفی است: [m n] (NaN یعنی هر اندازه)")
            for dim, w in enumerate(want):
                got = shape[dim] if dim < len(shape) else 1
                if not math.isnan(w) and got != int(w):
                    bad(f"به اندازهٔ {list(shape)} نباشد؛ اندازهٔ "
                        f"خواسته‌شده {[int(x) if not math.isnan(x) else 'NaN' for x in want]} است")
            return
        if key in ("numel", "ncols", "nrows", "ndims"):
            want = bound_scalar("validateattributes", val)
            got = {"numel": numel_of(v), "ncols": shape[1],
                   "nrows": shape[0], "ndims": len(shape)}[key]
            if got != want:
                bad(f"با {key} برابر {want:g} (اکنون {got})")
            return
        if key in ("sparse", "nonsparse"):
            is_sparse = type(v).__name__ == "SparseArray"
            if (key == "sparse") != is_sparse:
                bad("sparse" if key == "sparse" else "nonsparse (چگال)")
            return
        # everything below needs numeric data
        arr = numeric_array("validateattributes", v)
        if key == "real":
            if np.iscomplexobj(arr):
                bad("حقیقی")
            return
        if np.iscomplexobj(arr):
            raise EvalError(
                f"validateattributes: ویژگی '{key}' روی دادهٔ "
                "مختلط معنا ندارد")
        tests = {
            "positive": (np.all(arr > 0), "مثبت"),
            "negative": (np.all(arr < 0), "منفی"),
            "nonnegative": (np.all(arr >= 0), "نامنفی"),
            "nonpositive": (np.all(arr <= 0), "نامثبت"),
            "nonzero": (np.all(arr != 0), "ناصفر"),
            "integer": (np.all(np.isfinite(arr))
                        and np.all(arr == np.floor(arr)), "عدد صحیح"),
            "finite": (np.all(np.isfinite(arr)), "متناهی"),
            "nonnan": (not np.any(np.isnan(arr)), "بی NaN"),
            "odd": (np.all(arr == np.floor(arr))
                    and np.all(np.mod(arr, 2) == 1), "فرد"),
            "even": (np.all(arr == np.floor(arr))
                     and np.all(np.mod(arr, 2) == 0), "زوج"),
            "binary": (np.all((arr == 0) | (arr == 1)), "دودویی (0 یا 1)"),
        }
        if key in tests:
            ok, what = tests[key]
            if not bool(ok):
                bad(what)
            return
        if key == "diag":
            if arr.ndim != 2 or not bool(np.all(
                    arr == np.diag(np.diag(arr)))):
                bad("قطری")
            return
        if key in ("increasing", "decreasing", "nondecreasing",
                   "nonincreasing"):
            if arr.size < 2 or sum(1 for d in arr.shape if d > 1) > 1:
                bad("بردار با دست‌کم دو عنصر برای سنجش یکنواختی")
            d = np.diff(arr.ravel(order="F"))
            ok = {"increasing": np.all(d > 0),
                  "decreasing": np.all(d < 0),
                  "nondecreasing": np.all(d >= 0),
                  "nonincreasing": np.all(d <= 0)}[key]
            if not bool(ok):
                bad({"increasing": "افزایشی اکید",
                     "decreasing": "کاهشی اکید",
                     "nondecreasing": "غیرکاهشی",
                     "nonincreasing": "غیرافزایشی"}[key])
            return
        if key in ("<", "<=", ">", ">=", "==", "~="):
            bound = bound_scalar("validateattributes", val)
            op = {"<": arr < bound, "<=": arr <= bound,
                  ">": arr > bound, ">=": arr >= bound,
                  "==": arr == bound, "~=": arr != bound}[key]
            if not bool(np.all(op)):
                bad(f"عنصرعنصر {key} {bound:g}")
            return
        raise EvalError(f"validateattributes: ویژگی '{key}' شناخته نیست")

    # ---- narginchk / nargoutchk ------------------------------------
    def make_arity_chk(fname, which):
        def run(it, a):
            if len(a) != 2:
                raise EvalError(f"{fname} دو ورودی می‌خواهد: {fname}(min, max)")
            lo = H["scalar"](a[0])
            hi = H["scalar"](a[1])
            if lo != int(lo) or lo < 0 or hi < lo:
                raise EvalError(
                    f"{fname}: باید 0 <= min <= max باشد (max می‌تواند Inf باشد)")
            if not it._frames:
                raise EvalError(
                    f"{fname} فقط درون تابع معنا دارد؛ در اسکریپت "
                    "شمار ورودی تابع صدازننده‌ای نیست")
            frame = it._frames[-1]
            got = frame["nargin"] if which == "nargin" \
                else frame["nargout"]
            label = "ورودی" if which == "nargin" else "خروجی"
            if got < lo:
                raise EvalError(
                    f"تابع {frame['name']} دست‌کم {int(lo)} {label} "
                    f"می‌خواهد، {got} داده شد")
            if got > hi:
                raise EvalError(
                    f"تابع {frame['name']} حداکثر {int(hi)} {label} "
                    f"می‌گیرد، {got} داده شد")
            return H["empty_array"]()
        return run

    out = {}
    examples = {
        "mustBePositive": "mustBePositive([1 2 3])",
        "mustBeNegative": "mustBeNegative([-1 -2])",
        "mustBeNonpositive": "mustBeNonpositive([0 -3])",
        "mustBeNonnegative": "mustBeNonnegative([0 5])",
        "mustBeNonzero": "mustBeNonzero([1 -1])",
        "mustBeInteger": "mustBeInteger([1 2 3])",
        "mustBeFinite": "mustBeFinite([1 2])",
        "mustBeNonNan": "mustBeNonNan([1 2])",
    }
    persian = {
        "mustBePositive": "مثبت",
        "mustBeNegative": "منفی",
        "mustBeNonpositive": "نامثبت",
        "mustBeNonnegative": "نامنفی",
        "mustBeNonzero": "ناصفر",
        "mustBeInteger": "عدد صحیح",
        "mustBeFinite": "متناهی",
        "mustBeNonNan": "بی NaN",
    }
    for fname in elementwise:
        out[fname] = (
            make_elementwise(fname),
            f"{fname}(x)\n"
            f"اعتبارسنج بلوک arguments به‌صورت تابع مستقل: اگر همهٔ "
            f"عنصرهای x {persian[fname]} نباشند خطا می‌دهد؛ ورودی تهی "
            f"همیشه می‌گذرد و دادهٔ مختلط برای سنجش‌های ترتیبی خطاست.\n"
            f"مثال: {examples[fname]}",
            (1, 0), "تابع")
    out["mustBeReal"] = (
        must_be_real,
        "mustBeReal(x)\n"
        "اگر x بخش موهومی داشته باشد خطا می‌دهد؛ در بلوک arguments "
        "و بیرون آن یکسان کار می‌کند.\n"
        "مثال: mustBeReal([1 2 3])",
        (1, 0), "تابع")
    out["mustBeNonempty"] = (
        must_be_nonempty,
        "mustBeNonempty(x)\n"
        "اگر x تهی باشد (numel صفر) خطا می‌دهد؛ برای هر نوعی کار می‌کند.\n"
        "مثال: mustBeNonempty([1])",
        (1, 0), "تابع")
    out["mustBeNumeric"] = (
        must_be_numeric,
        "mustBeNumeric(x)\n"
        "اگر x عددی (double) نباشد خطا می‌دهد؛ logical عددی شمرده نمی‌شود.\n"
        "مثال: mustBeNumeric(3)",
        (1, 0), "تابع")
    out["mustBeNumericOrLogical"] = (
        must_be_numeric_or_logical,
        "mustBeNumericOrLogical(x)\n"
        "اگر x نه عددی باشد نه منطقی خطا می‌دهد.\n"
        "مثال: mustBeNumericOrLogical(true)",
        (1, 0), "تابع")
    out["mustBeText"] = (
        must_be_text,
        "mustBeText(x)\n"
        "اگر x متن نباشد (char یا string یا cellstr) خطا می‌دهد.\n"
        "مثال: mustBeText('abc')",
        (1, 0), "تابع")
    out["mustBeTextScalar"] = (
        must_be_text_scalar,
        "mustBeTextScalar(x)\n"
        "اگر x یک متن اسکالر نباشد (یک char یا یک string) خطا می‌دهد؛ "
        "cellstr نمی‌گذرد.\n"
        "مثال: mustBeTextScalar('abc')",
        (1, 0), "تابع")
    out["mustBeScalarOrEmpty"] = (
        must_be_scalar_or_empty,
        "mustBeScalarOrEmpty(x)\n"
        "اگر x بیش از یک عنصر داشته باشد خطا می‌دهد.\n"
        "مثال: mustBeScalarOrEmpty(3)",
        (1, 0), "تابع")
    out["mustBeVector"] = (
        must_be_vector,
        "mustBeVector(x)\n"
        "اگر x بردار ناتهی (سطر یا ستون) نباشد خطا می‌دهد.\n"
        "مثال: mustBeVector([1 2 3])",
        (1, 0), "تابع")
    out["mustBeNonmissing"] = (
        must_be_nonmissing,
        "mustBeNonmissing(x)\n"
        "اگر x مقدار گمشده داشته باشد (NaN یا <missing> یا NaT) خطا می‌دهد.\n"
        "مثال: mustBeNonmissing([1 2])",
        (1, 0), "تابع")
    for fname, op, what, ex in [
            ("mustBeGreaterThan", lambda a, b: a > b, "بزرگ‌تر از",
             "mustBeGreaterThan([3 4], 2)"),
            ("mustBeLessThan", lambda a, b: a < b, "کوچک‌تر از",
             "mustBeLessThan([1 2], 3)"),
            ("mustBeGreaterThanOrEqual", lambda a, b: a >= b,
             "بزرگ‌تر یا مساوی", "mustBeGreaterThanOrEqual([2 3], 2)"),
            ("mustBeLessThanOrEqual", lambda a, b: a <= b,
             "کوچک‌تر یا مساوی", "mustBeLessThanOrEqual([1 2], 2)")]:
        out[fname] = (
            make_compare(fname, op, what),
            f"{fname}(x, bound)\n"
            f"اگر همهٔ عنصرهای x {what} bound نباشند خطا می‌دهد.\n"
            f"مثال: {ex}",
            (1, 0), "تابع")
    out["mustBeInRange"] = (
        must_be_in_range,
        "mustBeInRange(x, lo, hi[, 'exclude-lower'][, 'exclude-upper'])\n"
        "اگر عنصری از x بیرون بازهٔ [lo, hi] باشد خطا می‌دهد؛ گزینه‌ها "
        "کران‌ها را باز می‌کنند.\n"
        "مثال: mustBeInRange([1 2], 1, 3, 'exclude-upper')",
        (-1, 0), "تابع")
    out["mustBeMember"] = (
        must_be_member,
        "mustBeMember(x, set)\n"
        "اگر عنصری از x عضو set نباشد خطا می‌دهد؛ عددی و متنی هر دو کار می‌کند.\n"
        "مثال: mustBeMember('b', {'a', 'b'})",
        (2, 0), "تابع")
    out["mustBeA"] = (
        must_be_a,
        "mustBeA(x, 'double')  یا  mustBeA(x, {'double', 'logical'})\n"
        "اگر کلاس x یکی از کلاس‌های داده‌شده نباشد خطا می‌دهد؛ برای شیء "
        "زیرکلاس بودن هم پذیرفته است و 'numeric' یعنی double.\n"
        "مثال: mustBeA(3, {'double', 'logical'})",
        (2, 0), "تابع")
    out["validateattributes"] = (
        validateattributes,
        "validateattributes(A, {'double'}, {'positive', 'size', [2 3]})\n"
        "اعتبارسنجی کلاسیک پیش از arguments: کلاس A باید یکی از فهرست "
        "باشد و همهٔ ویژگی‌ها برقرار؛ ویژگی‌های مقداری size/numel/nrows/"
        "ncols/ndims و کران‌های < <= > >= == ~= مقدارشان پس از نامشان "
        "می‌آید و در size مقدار NaN یعنی هر اندازه. ورودی‌های اختیاری "
        "پایانی argIndex و varName و funcName متن خطا را دقیق می‌کنند.\n"
        "مثال: validateattributes([1 2; 3 4], {'double'}, {'positive', 'size', [2 2]})",
        (-1, 0), "تابع")
    out["narginchk"] = (
        make_arity_chk("narginchk", "nargin"),
        "narginchk(min, max)\n"
        "درون تابع: اگر شمار ورودی‌های داده‌شده به تابع صدازننده بیرون "
        "[min, max] باشد خطا می‌دهد؛ max می‌تواند Inf باشد.\n"
        "مثال: function y = f(x); narginchk(1, 1); y = x; end; r = f(3)",
        (2, 0), "تابع")
    out["nargoutchk"] = (
        make_arity_chk("nargoutchk", "nargout"),
        "nargoutchk(min, max)\n"
        "درون تابع: اگر شمار خروجی‌های خواسته‌شده از تابع صدازننده بیرون "
        "[min, max] باشد خطا می‌دهد؛ max می‌تواند Inf باشد.\n"
        "مثال: function y = f(x); nargoutchk(0, 1); y = x; end; r = f(3)",
        (2, 0), "تابع")
    return out
