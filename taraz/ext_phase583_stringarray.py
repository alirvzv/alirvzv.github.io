"""Phase 583: stringarray -- build/format a string array.

string (core) converts.  stringarray converts char/cellstr/numeric/
logical/datetime-ish grids and then formats in one pass: numeric
'Format' (printf style), trim, case (upper/lower/title), padding to
a width with left/right/center alignment, and a missing placeholder.
Lengths and the missing count are reported.
"""
import math
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    StructArray = H["StructArray"]
    CAT = "رشته و چاپ"

    def num(x):
        return np.array([[float(x)]])

    def format_number(v, fmt):
        if math.isnan(v):
            return None
        if fmt:
            try:
                return fmt % v
            except (TypeError, ValueError):
                raise EvalError("stringarray: Format قالب printf "
                                "معتبر است مانند '%.2f'") from None
        return "%g" % v

    def items_of(v, fmt):
        """-> (shape, flat column-major texts or None for missing)"""
        if isinstance(v, str):
            return (1, 1), [v]
        if isinstance(v, StringArray):
            return v.shape, v.flat_column_major()
        if isinstance(v, CellArray):
            out = []
            for x in v.flat_column_major():
                t = H["text_of"](x)
                if t is not None:
                    out.append(t)
                elif isinstance(x, np.ndarray) and x.size == 1:
                    out.append(format_number(float(x.ravel()[0]), fmt))
                elif isinstance(x, np.ndarray) and x.size == 0:
                    out.append(None)
                else:
                    raise EvalError("stringarray: خانهٔ سلول متن یا "
                                    "عدد اسکالر باشد")
            return v.shape, out
        if hasattr(v, "cats"):
            return v.shape, v.flat_column_major()
        if not isinstance(v, np.ndarray) and hasattr(v, "data") \
                and not isinstance(v, StructArray):
            raise EvalError("stringarray: datetime/duration را نخست "
                            "با string بدل کنید")
        if isinstance(v, np.ndarray) and v.dtype == bool:
            G = v
            if G.ndim > 2:
                raise EvalError("stringarray: ورودی دوبعدی است")
            flat = ["true" if x else "false"
                    for x in G.ravel(order="F")]
            return G.shape, flat
        G = np.asarray(H["as_array"](v))
        if G.ndim > 2:
            raise EvalError("stringarray: ورودی دوبعدی است")
        G = np.asarray(G, dtype=complex) if np.iscomplexobj(G) \
            else np.asarray(G, dtype=float)
        if np.iscomplexobj(G):
            flat = []
            for z in G.ravel(order="F"):
                flat.append("%g%+gi" % (z.real, z.imag)
                            if z.imag else format_number(z.real, fmt))
            return G.shape, flat
        return G.shape, [format_number(float(x), fmt)
                         for x in G.ravel(order="F")]

    def stringarray(it, a):
        if not a:
            raise EvalError("stringarray: [s, info] = stringarray(x, "
                            "'Format', '%.2f', 'Pad', 8)")
        opts = H["name_value"]("stringarray", list(a[1:]),
                               ["Format", "Trim", "Case", "Pad",
                                "Align", "PadChar", "MissingValue"])
        fmt = None
        if "Format" in opts:
            fmt = H["text_of"](opts["Format"])
            if fmt is None or "%" not in fmt:
                raise EvalError("stringarray: Format قالب printf است "
                                "مانند '%.2f'")
        trim = False
        if "Trim" in opts:
            try:
                trim = bool(H["scalar"](opts["Trim"]))
            except EvalError:
                raise EvalError("stringarray: Trim منطقی است") from None
        case = None
        if "Case" in opts:
            t = H["text_of"](opts["Case"])
            if t is None or t.strip().lower() not in (
                    "upper", "lower", "title"):
                raise EvalError("stringarray: Case یکی از upper و "
                                "lower و title است")
            case = t.strip().lower()
        pad = None
        if "Pad" in opts:
            try:
                pad = float(H["scalar"](opts["Pad"]))
            except EvalError:
                raise EvalError("stringarray: Pad عدد صحیح نامنفی است") \
                    from None
            if pad < 0 or pad != int(pad) or pad > 10000:
                raise EvalError("stringarray: Pad عدد صحیح نامنفی است")
            pad = int(pad)
        align = "right" if pad is not None else "left"
        if "Align" in opts:
            t = H["text_of"](opts["Align"])
            if t is None or t.strip().lower() not in (
                    "left", "right", "center"):
                raise EvalError("stringarray: Align یکی از left و "
                                "right و center است")
            align = t.strip().lower()
        pad_char = " "
        if "PadChar" in opts:
            t = H["text_of"](opts["PadChar"])
            if t is None or len(t) != 1:
                raise EvalError("stringarray: PadChar یک نویسه است")
            pad_char = t
        missing_value = None
        if "MissingValue" in opts:
            missing_value = H["text_of"](opts["MissingValue"])
            if missing_value is None:
                raise EvalError("stringarray: MissingValue متن است")
        shape, flat = items_of(a[0], fmt)
        out_flat = []
        for t in flat:
            if t is None:
                out_flat.append(missing_value)
                continue
            if trim:
                t = t.strip()
            if case == "upper":
                t = t.upper()
            elif case == "lower":
                t = t.lower()
            elif case == "title":
                t = re.sub(r"[A-Za-z]+",
                           lambda m: m.group(0).capitalize(), t)
            if pad is not None and len(t) < pad:
                gap = pad - len(t)
                if align == "right":
                    t = pad_char * gap + t
                elif align == "left":
                    t = t + pad_char * gap
                else:
                    left = gap // 2
                    t = pad_char * left + t + pad_char * (gap - left)
            out_flat.append(t)
        rows, cols = shape
        grid = [[out_flat[c * rows + r] for c in range(cols)]
                for r in range(rows)]
        s = StringArray(grid)
        lengths = np.array(
            [[float(len(t)) if t is not None else np.nan
              for t in (grid[r][c] for c in range(cols))]
             for r in range(rows)], dtype=float) \
            if rows and cols else np.zeros((0, 0))
        fields = ["lengths", "missingCount", "maxLength"]
        row = {"lengths": lengths,
               "missingCount": num(sum(1 for t in out_flat
                                       if t is None)),
               "maxLength": num(max((len(t) for t in out_flat
                                     if t is not None), default=0))}
        return H["multi_out"](it, [s, StructArray(fields, [[row]])])

    return {"stringarray": (
        stringarray,
        "[s, info] = stringarray(x, 'Format', '%.2f', 'Pad', 8, "
        "'Align', 'right')\n"
        "ساخت و قالب‌بندی آرایهٔ رشته: char و cellstr و عدد و منطقی و "
        "categorical را string می‌کند و در یک گذر قالب عددی printf، "
        "'Trim'، حالت حروف 'Case' (upper و lower و title)، پد تا پهنای "
        "'Pad' با هم‌ترازی left و right و center و نویسهٔ 'PadChar'، و "
        "جانشین گمشدهٔ 'MissingValue' را اعمال می‌کند. NaN گمشده "
        "(<missing>) می‌ماند و طول‌ها در info گزارش می‌شود.\n"
        "مثال: [s, info] = stringarray([1.5; 20], 'Format', '%.2f', "
        "'Pad', 6)",
        (-1, 2), CAT)}
