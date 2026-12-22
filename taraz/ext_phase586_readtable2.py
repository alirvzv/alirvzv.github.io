"""Phase 586: readtable2 -- robust delimited-text table reader.

Stronger than the core readtable: delimiter sniffing over comma,
semicolon, tab, pipe and whitespace runs; comment lines; a header
that need not be the first line; missing-value tokens; decimal
separator and thousands separator; type inference per column
(logical, double, datetime-as-datenum, string); ragged-row padding
with a count in the info struct; gzip transparency; utf-8/latin-1/
utf-16 encodings; variable subsetting and a data range.  The second
output reports exactly what was inferred, so nothing is silent.
"""
import csv
import datetime as _dt
import gzip
import io
import os
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StringArray = H["StringArray"]
    TableArray = H["TableArray"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    FNAME = "readtable2"
    OPTS = ["Delimiter", "HeaderLines", "ReadVariableNames",
            "VariableNames", "Variables", "MissingTokens",
            "DecimalSeparator", "ThousandsSeparator", "CommentStyle",
            "Encoding", "Range", "Ragged", "DateFormat"]

    def num(x):
        return np.array([[float(x)]])

    def as_bool(v, opt):
        if type(v) is np.ndarray and v.size == 1:
            return bool(v.item())
        raise EvalError(f"{FNAME}: گزینهٔ {opt} منطقی یا عدد اسکالر "
                        "است")

    def as_int(v, opt, lo=None):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"{FNAME}: گزینهٔ {opt} عدد اسکالر "
                            "است") from None
        if x != int(x) or (lo is not None and x < lo):
            raise EvalError(f"{FNAME}: گزینهٔ {opt} عدد صحیح "
                            f"بزرگ‌تر یا برابر {lo} است")
        return int(x)

    def cellstr(v, opt):
        if isinstance(v, str):
            return [v]
        if isinstance(v, StringArray):
            return [x for x in v.flat_column_major()]
        if isinstance(v, CellArray):
            out = []
            for x in v.flat_column_major():
                t = text_of(x)
                if t is None:
                    raise EvalError(f"{FNAME}: گزینهٔ {opt} سلول "
                                    "رشته‌ای است")
                out.append(t)
            return out
        raise EvalError(f"{FNAME}: گزینهٔ {opt} رشته یا سلول "
                        "رشته‌ای است")

    def valid_name(name, taken):
        v = re.sub(r"[^A-Za-z0-9_]", "_", str(name).strip())
        if not v or not v[0].isalpha():
            v = "x" + v
        v = v[:63]
        base, k = v, 1
        while v in taken:
            k += 1
            v = f"{base}_{k}"
        return v

    _DATE_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                     "%Y-%m-%d", "%Y/%m/%d", "%d-%b-%Y %H:%M:%S",
                     "%d-%b-%Y", "%d/%m/%Y", "%m/%d/%Y")
    _DATENUM_EPOCH = _dt.datetime(1, 1, 1)  # datenum 1 = 0001-01-01
    _NUM_RE = re.compile(
        r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?$")

    def parse_date(t, fmt):
        fmts = (fmt,) if fmt else _DATE_FORMATS
        for f in fmts:
            try:
                when = _dt.datetime.strptime(t, f)
            except ValueError:
                continue
            delta = when - _DATENUM_EPOCH
            # MATLAB datenum = proleptic ordinal + 366
            # (datenum(1970,1,1) = 719529)
            return (delta.days + 367
                    + delta.seconds / 86400.0
                    + delta.microseconds / 86400e6)
        return None

    def sniff_delimiter(lines):
        """Pick the delimiter giving the most consistent field
        count > 1 over the first data lines (quote-aware)."""
        best, best_score = ",", None
        for delim in (",", ";", "\t", "|"):
            counts = []
            for line in lines[:20]:
                try:
                    row = next(csv.reader(io.StringIO(line),
                                          delimiter=delim))
                except csv.Error:
                    counts = []
                    break
                counts.append(len(row))
            if not counts or max(counts) < 2:
                continue
            mode = max(set(counts), key=counts.count)
            score = (counts.count(mode), mode)
            if best_score is None or score > best_score:
                best, best_score = delim, score
        if best_score is None:
            # whitespace runs, only if every line splits alike
            counts = [len(line.split()) for line in lines[:20]]
            if counts and min(counts) >= 2 \
                    and len(set(counts)) == 1:
                return " "
        return best

    def readtable2(it, a):
        if not a or text_of(a[0]) is None:
            raise EvalError(
                f"{FNAME} نام فایل می‌خواهد: "
                "[T, info] = readtable2('data.csv')")
        path = text_of(a[0])
        opts = H["name_value"](FNAME, a[1:], OPTS)

        encoding = text_of(opts.get("Encoding", "utf-8"))
        if encoding is None or encoding.lower() not in (
                "utf-8", "utf8", "latin-1", "latin1", "utf-16",
                "utf16", "ascii"):
            raise EvalError(f"{FNAME}: Encoding یکی از 'utf-8' و "
                            "'latin-1' و 'utf-16' و 'ascii' است")
        encoding = {"utf8": "utf-8", "latin1": "latin-1",
                    "utf16": "utf-16"}.get(encoding.lower(),
                                            encoding.lower())
        try:
            if path.lower().endswith(".gz"):
                with gzip.open(path, "rt", encoding=encoding,
                               errors="strict", newline="") as fh:
                    text = fh.read()
            else:
                with open(path, encoding=encoding, errors="strict",
                          newline="") as fh:
                    text = fh.read()
        except FileNotFoundError:
            raise EvalError(f"{FNAME}: فایل پیدا نشد: {path}") \
                from None
        except (UnicodeDecodeError, OSError) as e:
            raise EvalError(f"{FNAME}: فایل خوانده نشد: {path} "
                            f"({e})") from None
        if text.startswith("\ufeff"):
            text = text[1:]

        comment = text_of(opts.get("CommentStyle", ""))
        if comment is None or comment not in ("", "#", "%", "//"):
            raise EvalError(f"{FNAME}: CommentStyle یکی از '#' و "
                            "'%' و '//' و '' است")
        header_lines = as_int(opts["HeaderLines"], "HeaderLines", 0) \
            if "HeaderLines" in opts else 0
        lines = text.splitlines()
        kept, skipped = [], 0
        for i, line in enumerate(lines):
            if i < header_lines or not line.strip() \
                    or (comment and line.lstrip()
                        .startswith(comment)):
                skipped += 1
                continue
            kept.append(line)
        if not kept:
            raise EvalError(f"{FNAME}: در {path} سطر داده‌ای نیست")

        delim = text_of(opts.get("Delimiter", "auto"))
        if delim is None:
            raise EvalError(f"{FNAME}: Delimiter رشته است")
        names_map = {"comma": ",", "semicolon": ";", "tab": "\t",
                     "pipe": "|", "space": " ", "whitespace": " "}
        if delim.lower() == "auto":
            delim = sniff_delimiter(kept)
        else:
            delim = names_map.get(delim.lower(), delim)
            if len(delim) != 1:
                raise EvalError(f"{FNAME}: Delimiter یک نویسه است "
                                "یا 'auto'")
        if delim == " ":
            rows = [line.split() for line in kept]
        else:
            try:
                rows = [r for r in csv.reader(
                    io.StringIO("\n".join(kept)), delimiter=delim,
                    skipinitialspace=True)]
            except csv.Error as e:
                raise EvalError(f"{FNAME}: متن جداشده نامعتبر است "
                                f"({e})") from None
        width = max(len(r) for r in rows)
        ragged = sum(1 for r in rows if len(r) != width)
        ragged_mode = (text_of(opts.get("Ragged", "pad")) or "") \
            .lower()
        if ragged_mode not in ("pad", "error"):
            raise EvalError(f"{FNAME}: Ragged یکی از 'pad' و "
                            "'error' است")
        if ragged and ragged_mode == "error":
            raise EvalError(f"{FNAME}: {ragged} سطر شمار فیلد "
                            f"نابرابر دارد (پهنای بیشینه {width})")
        rows = [[c.strip() for c in r] + [""] * (width - len(r))
                for r in rows]

        read_names = as_bool(opts["ReadVariableNames"],
                             "ReadVariableNames") \
            if "ReadVariableNames" in opts else True
        if "VariableNames" in opts:
            header = cellstr(opts["VariableNames"], "VariableNames")
            if len(header) != width:
                raise EvalError(
                    f"{FNAME}: VariableNames باید {width} نام "
                    "داشته باشد")
            data = rows[1:] if read_names else rows
        elif read_names:
            header, data = rows[0], rows[1:]
        else:
            header = [f"Var{k + 1}" for k in range(width)]
            data = rows
        taken, names = set(), []
        for h in header:
            v = valid_name(h or "Var", taken)
            taken.add(v)
            names.append(v)

        if "Range" in opts:
            rv = H["as_array"](opts["Range"])
            if type(rv) is not np.ndarray or rv.size != 4:
                raise EvalError(f"{FNAME}: Range بردار "
                                "[r1 c1 r2 c2] است")
            r1, c1, r2, c2 = (int(x) for x in rv.ravel())
            if not (1 <= r1 <= r2 and 1 <= c1 <= c2 <= width):
                raise EvalError(f"{FNAME}: Range بیرون از جدول "
                                "است")
            data = [r[c1 - 1:c2] for r in data[r1 - 1:r2]]
            names, header = names[c1 - 1:c2], header[c1 - 1:c2]
            width = c2 - c1 + 1

        missing = {"", "na", "n/a", "nan", "null", "missing",
                   "<missing>"}
        if "MissingTokens" in opts:
            missing |= {t.lower() for t in
                        cellstr(opts["MissingTokens"],
                                "MissingTokens")}
        decimal = text_of(opts.get("DecimalSeparator", "."))
        if decimal not in (".", ","):
            raise EvalError(f"{FNAME}: DecimalSeparator '.' یا "
                            "',' است")
        thousands = text_of(opts.get("ThousandsSeparator", ""))
        if thousands is None or thousands not in ("", ",", ".",
                                                  " ", "'"):
            raise EvalError(f"{FNAME}: ThousandsSeparator یکی از "
                            "',' و '.' و ' ' و \"'\" و '' است")
        if thousands and thousands == decimal:
            raise EvalError(f"{FNAME}: جداکنندهٔ هزارگان و اعشار "
                            "یکی نمی‌شوند")
        date_fmt = text_of(opts["DateFormat"]) \
            if "DateFormat" in opts else None
        if "DateFormat" in opts and date_fmt is None:
            raise EvalError(f"{FNAME}: DateFormat رشتهٔ قالب "
                            "strftime است")

        def number(t):
            s = t
            if thousands:
                s = s.replace(thousands, "")
            if decimal == ",":
                s = s.replace(",", ".")
            s = s.replace("D", "E").replace("d", "e")
            if s.lower() in ("inf", "+inf", "infinity"):
                return np.inf
            if s.lower() in ("-inf", "-infinity"):
                return -np.inf
            if not _NUM_RE.match(s):
                return None
            try:
                return float(s)
            except ValueError:
                return None

        cols, types, missing_counts = [], [], []
        for j in range(width):
            cells = [r[j] for r in data]
            present = [c for c in cells
                       if c.lower() not in missing]
            missing_counts.append(len(cells) - len(present))
            low = [c.lower() for c in present]
            if present and all(t in ("true", "false", "yes", "no")
                               for t in low):
                cols.append(np.array(
                    [[c.lower() in ("true", "yes")]
                     for c in cells], dtype=bool))
                types.append("logical")
            elif present and all(number(c) is not None
                                 for c in present):
                cols.append(np.array(
                    [[np.nan if c.lower() in missing
                      else number(c)] for c in cells], dtype=float))
                types.append("double")
            elif present and all(
                    parse_date(c, date_fmt) is not None
                    and any(ch.isdigit() for ch in c)
                    for c in present):
                cols.append(np.array(
                    [[np.nan if c.lower() in missing
                      else parse_date(c, date_fmt)]
                     for c in cells], dtype=float))
                types.append("datetime")
            else:
                cols.append(StringArray(
                    [[None if c.lower() in missing else c]
                     for c in cells]))
                types.append("string")

        if "Variables" in opts:
            want = cellstr(opts["Variables"], "Variables")
            idx = []
            for w in want:
                if w not in names:
                    raise EvalError(
                        f"{FNAME}: متغیر {w!r} نیست؛ متغیرها: "
                        + ", ".join(names))
                idx.append(names.index(w))
            names = [names[i] for i in idx]
            header = [header[i] for i in idx]
            cols = [cols[i] for i in idx]
            types = [types[i] for i in idx]
            missing_counts = [missing_counts[i] for i in idx]

        table = TableArray(names, cols)
        fields = ["file", "delimiter", "nRows", "nCols",
                  "originalNames", "types", "missingCounts",
                  "skippedLines", "raggedRows", "encoding",
                  "bytes"]
        info = StructArray(fields, [[{
            "file": path,
            "delimiter": delim,
            "nRows": num(len(data)),
            "nCols": num(len(names)),
            "originalNames": CellArray([list(header)]),
            "types": CellArray([list(types)]),
            "missingCounts": np.array([missing_counts],
                                      dtype=float),
            "skippedLines": num(skipped),
            "raggedRows": num(ragged),
            "encoding": encoding,
            "bytes": num(os.path.getsize(path)),
        }]])
        return H["multi_out"](it, [table, info])

    help_text = (
        "[T, info] = readtable2(path, 'Delimiter', 'auto', ...)\n"
        "خواندن جدول متنی جداشده با استنتاج نوع هر ستون: جداکننده "
        "خودکار از میان , و ; و تب و | و فاصله حدس زده می‌شود، "
        "سطرهای توضیح با CommentStyle و سطرهای آغازین با "
        "HeaderLines رد می‌شوند، نشانه‌های مفقود (تهی و NA و NaN و "
        "null و MissingTokens دلخواه) به NaN یا <missing> بدل "
        "می‌شوند و ستون‌ها logical و double و datetime (به‌صورت "
        "datenum) و string شناخته می‌شوند؛ DecimalSeparator و "
        "ThousandsSeparator قالب اروپایی را می‌خواند، فایل .gz "
        "شفاف باز می‌شود و Range و Variables زیرجدول می‌دهند. "
        "info جداکنندهٔ یافته، نوع و شمار مفقود هر ستون و شمار "
        "سطرهای ناهموار را گزارش می‌کند.\n"
        "مثال: fid = fopen(fullfile(tempdir, 'taraz_t.csv'), 'w'); "
        "fprintf(fid, 'x;y\\n1;2.5\\n3;NA\\n'); fclose(fid); "
        "[T, info] = readtable2(fullfile(tempdir, 'taraz_t.csv'))")
    return {FNAME: (readtable2, help_text, (-1, 2), "فایل و زمان")}
