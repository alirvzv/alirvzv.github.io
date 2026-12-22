"""Phase 587: writetable2 -- table writer (stronger writetable).

The core writetable already exists, so this is its stronger sibling:
delimited text (csv/tsv/txt) with quoting policy, float format,
missing token, append mode, line endings and gzip; JSON array of
records and NDJSON with true typed values (numbers stay numbers,
logical stays boolean, missing becomes null); and a GitHub-flavoured
Markdown table.  Multi-column variables expand to name_1..name_k,
row names can be written, and the return is the byte count plus an
info struct.  Format comes from the extension or 'Format'.
"""
import csv
import datetime as _dt
import gzip
import io
import json
import os


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StringArray = H["StringArray"]
    TableArray = H["TableArray"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    FNAME = "writetable2"
    OPTS = ["Format", "Delimiter", "QuoteStrings", "FloatFormat",
            "MissingToken", "WriteVariableNames", "WriteRowNames",
            "Append", "LineEnding", "Encoding"]

    def num(x):
        return np.array([[float(x)]])

    def as_bool(v, opt):
        if type(v) is np.ndarray and v.size == 1:
            return bool(v.item())
        raise EvalError(f"{FNAME}: گزینهٔ {opt} منطقی یا عدد "
                        "اسکالر است")

    def datenum_text(x):
        if x != x:
            return None
        days = int(x // 1)
        secs = round((x - days) * 86400)
        if secs == 86400:
            days, secs = days + 1, 0
        when = _dt.datetime(1, 1, 1) + _dt.timedelta(
            days=days - 367, seconds=secs)
        if secs == 0:
            return when.strftime("%Y-%m-%d")
        return when.strftime("%Y-%m-%d %H:%M:%S")

    def flatten(table):
        """Table -> (names, columns) where each column is a list of
        typed Python values: float/int/bool/str/None."""
        names, columns = [], []
        height = table.height
        for name, col in zip(table.names, table.cols):
            kind = type(col).__name__
            if type(col) is np.ndarray:
                if col.ndim > 2:
                    raise EvalError(f"{FNAME}: متغیر {name} "
                                    "چندبعدی نوشته نمی‌شود")
                arr = col.reshape(height, -1) if height else \
                    col.reshape(0, max(1, col.size))
                for k in range(arr.shape[1]):
                    names.append(name if arr.shape[1] == 1
                                 else f"{name}_{k + 1}")
                    if arr.dtype == bool:
                        columns.append([bool(v) for v in arr[:, k]])
                    elif np.iscomplexobj(arr):
                        columns.append([
                            None if not np.isfinite(v) else
                            f"{v.real:.17g}{v.imag:+.17g}i"
                            for v in arr[:, k]])
                    else:
                        columns.append([
                            None if v != v else float(v)
                            for v in arr[:, k]])
            elif isinstance(col, StringArray):
                if col.shape[1] != 1:
                    raise EvalError(f"{FNAME}: متغیر رشته‌ای "
                                    f"{name} باید یک ستون باشد")
                names.append(name)
                columns.append([row[0] for row in col.data])
            elif isinstance(col, CellArray):
                if col.shape[1] != 1:
                    raise EvalError(f"{FNAME}: متغیر سلولی {name} "
                                    "باید یک ستون باشد")
                names.append(name)
                vals = []
                for row in col.data:
                    v = row[0]
                    t = text_of(v)
                    if t is not None:
                        vals.append(t)
                    elif type(v) is np.ndarray and v.size == 1:
                        vals.append(bool(v.item())
                                    if v.dtype == bool
                                    else float(v.item()))
                    elif type(v) is np.ndarray and v.size == 0:
                        vals.append(None)
                    else:
                        raise EvalError(
                            f"{FNAME}: خانهٔ سلولی متغیر {name} "
                            "اسکالر یا رشته باشد")
                columns.append(vals)
            elif kind == "DateTimeArray":
                names.append(name)
                columns.append([datenum_text(row[0])
                                for row in col.data])
            elif kind == "DurationArray":
                names.append(name)
                columns.append([None if row[0] != row[0]
                                else float(row[0])
                                for row in col.data])
            elif kind == "CategoricalArray":
                names.append(name)
                columns.append([row[0] for row in col.data])
            else:
                raise EvalError(f"{FNAME}: متغیر {name} از نوع "
                                f"{kind} نوشته نمی‌شود")
        return names, columns

    def writetable2(it, a):
        if len(a) < 2 or not isinstance(a[0], TableArray) \
                or text_of(a[1]) is None:
            raise EvalError(
                f"{FNAME} جدول و نام فایل می‌خواهد: "
                "n = writetable2(T, 'out.csv')")
        table, path = a[0], text_of(a[1])
        opts = H["name_value"](FNAME, a[2:], OPTS)

        base = path[:-3] if path.lower().endswith(".gz") else path
        ext = os.path.splitext(base)[1].lower().lstrip(".")
        fmt = (text_of(opts.get("Format", "")) or "").lower()
        if fmt and fmt not in ("csv", "tsv", "txt", "json",
                               "ndjson", "md", "markdown"):
            raise EvalError(f"{FNAME}: Format یکی از 'csv' و 'tsv' "
                            "و 'json' و 'ndjson' و 'md' است")
        if not fmt:
            fmt = ext if ext in ("csv", "tsv", "txt", "json",
                                 "ndjson", "md", "markdown") \
                else "csv"
        if fmt == "markdown":
            fmt = "md"

        delim = text_of(opts.get("Delimiter", ""))
        if delim is None:
            raise EvalError(f"{FNAME}: Delimiter رشته است")
        if not delim:
            delim = "\t" if fmt == "tsv" else ","
        names_map = {"comma": ",", "semicolon": ";", "tab": "\t",
                     "pipe": "|"}
        delim = names_map.get(delim.lower(), delim)
        if len(delim) != 1:
            raise EvalError(f"{FNAME}: Delimiter یک نویسه است")

        quote = (text_of(opts.get("QuoteStrings", "minimal"))
                 or "").lower()
        if quote not in ("minimal", "all", "none"):
            raise EvalError(f"{FNAME}: QuoteStrings یکی از "
                            "'minimal' و 'all' و 'none' است")
        float_fmt = text_of(opts.get("FloatFormat", "%.17g"))
        if float_fmt is None or "%" not in float_fmt:
            raise EvalError(f"{FNAME}: FloatFormat قالب printf "
                            "است، مثل '%.6g'")
        try:
            float_fmt % 1.5
        except (TypeError, ValueError):
            raise EvalError(f"{FNAME}: FloatFormat نامعتبر است: "
                            f"{float_fmt!r}") from None
        missing = text_of(opts.get("MissingToken", ""))
        if missing is None:
            raise EvalError(f"{FNAME}: MissingToken رشته است")
        write_names = as_bool(opts["WriteVariableNames"],
                              "WriteVariableNames") \
            if "WriteVariableNames" in opts else True
        write_rows = as_bool(opts["WriteRowNames"],
                             "WriteRowNames") \
            if "WriteRowNames" in opts else False
        append = as_bool(opts["Append"], "Append") \
            if "Append" in opts else False
        ending = text_of(opts.get("LineEnding", "\n"))
        if ending not in ("\n", "\r\n", "lf", "crlf"):
            raise EvalError(f"{FNAME}: LineEnding '\\n' یا "
                            "'\\r\\n' است")
        ending = {"lf": "\n", "crlf": "\r\n"}.get(ending, ending)
        encoding = (text_of(opts.get("Encoding", "utf-8")) or "") \
            .lower()
        if encoding not in ("utf-8", "utf8", "latin-1", "latin1",
                            "ascii"):
            raise EvalError(f"{FNAME}: Encoding یکی از 'utf-8' و "
                            "'latin-1' و 'ascii' است")
        encoding = {"utf8": "utf-8", "latin1": "latin-1"}.get(
            encoding, encoding)

        names, columns = flatten(table)
        if write_rows and table.rownames is not None:
            names = ["Row"] + names
            columns = [list(table.rownames)] + columns
        height = table.height

        def cell_text(v):
            if v is None:
                return missing
            if isinstance(v, bool):
                return "true" if v else "false"
            if isinstance(v, float):
                if v != v:
                    return missing
                if v == float("inf"):
                    return "Inf"
                if v == float("-inf"):
                    return "-Inf"
                return float_fmt % v
            return str(v)

        if fmt in ("csv", "tsv", "txt"):
            buf = io.StringIO(newline="")
            quoting = {"minimal": csv.QUOTE_MINIMAL,
                       "all": csv.QUOTE_ALL,
                       "none": csv.QUOTE_NONE}[quote]
            writer = csv.writer(buf, delimiter=delim,
                                quoting=quoting, lineterminator=ending,
                                escapechar="\\" if quote == "none"
                                else None)
            if write_names:
                writer.writerow(names)
            for i in range(height):
                writer.writerow([cell_text(col[i])
                                 for col in columns])
            text = buf.getvalue()
        elif fmt in ("json", "ndjson"):
            records = []
            for i in range(height):
                rec = {}
                for name, col in zip(names, columns):
                    v = col[i]
                    if isinstance(v, float) and not np.isfinite(v):
                        v = None
                    rec[name] = v
                records.append(rec)
            if fmt == "json":
                text = json.dumps(records, ensure_ascii=False,
                                  indent=2) + "\n"
            else:
                text = "".join(
                    json.dumps(r, ensure_ascii=False) + "\n"
                    for r in records)
        else:  # markdown
            def md_cell(v):
                return cell_text(v).replace("|", "\\|") \
                    .replace("\n", " ")
            lines = ["| " + " | ".join(names) + " |",
                     "| " + " | ".join("---" for _ in names)
                     + " |"]
            for i in range(height):
                lines.append("| " + " | ".join(
                    md_cell(col[i]) for col in columns) + " |")
            text = ending.join(lines) + ending

        payload = text.encode(encoding)
        try:
            if path.lower().endswith(".gz"):
                mode = "ab" if append else "wb"
                with gzip.open(path, mode) as fh:
                    fh.write(payload)
            else:
                with open(path, "ab" if append else "wb") as fh:
                    fh.write(payload)
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل نوشته نشد: {path} "
                            f"({e.strerror or e})") from None

        fields = ["file", "format", "nRows", "nCols", "bytes",
                  "appended"]
        info = StructArray(fields, [[{
            "file": path, "format": fmt, "nRows": num(height),
            "nCols": num(len(names)), "bytes": num(len(payload)),
            "appended": H["logical_scalar"](append)}]])
        return H["multi_out"](it, [num(len(payload)), info])

    help_text = (
        "[n, info] = writetable2(T, path, 'Format', 'csv', ...)\n"
        "نوشتن جدول، گونهٔ قوی‌تر writetable هسته: متن جداشده با "
        "سیاست نقل‌قول (minimal و all و none)، قالب عدد اعشاری، "
        "نشانهٔ مفقود، افزودن به انتهای فایل، پایان‌سطر و gzip؛ "
        "JSON آرایهٔ رکورد و NDJSON با مقدار تایپ‌دار واقعی (عدد "
        "عدد می‌ماند، منطقی boolean و مفقود null)؛ و جدول "
        "Markdown. متغیر چندستونی به name_1 تا name_k باز می‌شود، "
        "نام سطرها با WriteRowNames نوشته می‌شود و خروجی شمار "
        "بایت و ساختار info است. قالب از پسوند یا Format می‌آید.\n"
        "مثال: T = table([1; 2], [\"a\"; \"b\"], 'VariableNames', "
        "{'x', 's'}); n = writetable2(T, fullfile(tempdir, "
        "'taraz_out.json'))")
    return {FNAME: (writetable2, help_text, (-1, 2), "فایل و زمان")}
