"""Phase 588: readmatrix2 -- numeric matrix reader (stronger
readmatrix, which already exists in the core).

Text matrices with comment lines (% # //), automatic skipping of
leading non-numeric header lines, delimiter sniffing, European
decimal commas, Fortran D exponents, complex entries (1+2i, 3-4j),
missing tokens as NaN and a sub-range; JSON numeric arrays; NumPy
.npy files (v1/v2 headers, Fortran order, common dtypes); and raw
binary with an explicit type and dimensions in column-major order,
like fread.  The info struct reports format, shape, skipped lines
and missing count -- nothing is silently dropped.
"""
import ast
import gzip
import json
import os
import re
import struct


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    FNAME = "readmatrix2"
    OPTS = ["Delimiter", "NumHeaderLines", "DecimalSeparator",
            "CommentStyle", "Range", "Format", "Dimensions",
            "ByteOrder", "Encoding"]
    _NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?"
    _REAL_RE = re.compile(rf"^{_NUM}$")
    _CPLX_RE = re.compile(
        rf"^({_NUM})([+-](?:\d+\.?\d*|\.\d+)"
        rf"(?:[eEdD][+-]?\d+)?)[ij]$")
    _IMAG_RE = re.compile(rf"^({_NUM})[ij]$")
    _MISSING = {"", "na", "n/a", "nan", "null", ".", "-"}
    _DTYPES = {
        "double": ("<d", 8), "float64": ("<d", 8),
        "single": ("<f", 4), "float32": ("<f", 4),
        "int8": ("<b", 1), "uint8": ("<B", 1),
        "int16": ("<h", 2), "uint16": ("<H", 2),
        "int32": ("<i", 4), "uint32": ("<I", 4),
        "int64": ("<q", 8), "uint64": ("<Q", 8),
    }

    def num(x):
        return np.array([[float(x)]])

    def info_struct(path, fmt, shape, skipped, missing, complex_):
        fields = ["file", "format", "rows", "cols",
                  "skippedLines", "missingCount", "isComplex",
                  "bytes"]
        return StructArray(fields, [[{
            "file": path, "format": fmt, "rows": num(shape[0]),
            "cols": num(shape[1]), "skippedLines": num(skipped),
            "missingCount": num(missing),
            "isComplex": H["logical_scalar"](complex_),
            "bytes": num(os.path.getsize(path))}]])

    def apply_range(mat, opts):
        if "Range" not in opts:
            return mat
        rv = H["as_array"](opts["Range"])
        if type(rv) is not np.ndarray or rv.size != 4:
            raise EvalError(f"{FNAME}: Range بردار [r1 c1 r2 c2] "
                            "است")
        r1, c1, r2, c2 = (int(x) for x in rv.ravel())
        if not (1 <= r1 <= r2 <= mat.shape[0]
                and 1 <= c1 <= c2 <= mat.shape[1]):
            raise EvalError(f"{FNAME}: Range بیرون از ماتریس است")
        return mat[r1 - 1:r2, c1 - 1:c2]

    def parse_entry(tok, decimal):
        """-> complex/float, None for missing, 'bad' otherwise."""
        t = tok.strip()
        if t.lower() in _MISSING:
            return None
        if decimal == ",":
            t = t.replace(",", ".")
        low = t.lower()
        if low in ("inf", "+inf", "infinity"):
            return np.inf
        if low in ("-inf", "-infinity"):
            return -np.inf
        m = _CPLX_RE.match(t)
        if m:
            re_ = float(m.group(1).replace("D", "E")
                        .replace("d", "e"))
            im_ = float(m.group(2).replace("D", "E")
                        .replace("d", "e"))
            return complex(re_, im_)
        m = _IMAG_RE.match(t)
        if m:
            return complex(0.0, float(m.group(1)
                                       .replace("D", "E")
                                       .replace("d", "e")))
        if t in ("i", "j", "+i", "+j"):
            return 1j
        if t in ("-i", "-j"):
            return -1j
        if _REAL_RE.match(t):
            return float(t.replace("D", "E").replace("d", "e"))
        return "bad"

    def sniff(lines, decimal):
        best, best_score = None, None
        for delim in (",", ";", "\t", "|", " "):
            if delim == "," and decimal == ",":
                continue
            counts = []
            for line in lines[:20]:
                parts = line.split() if delim == " " \
                    else line.split(delim)
                counts.append(len(parts))
            if not counts or max(counts) < 1:
                continue
            mode = max(set(counts), key=counts.count)
            # a delimiter must actually split something, unless the
            # file is a single column
            if mode == 1 and delim != " ":
                continue
            score = (counts.count(mode), mode)
            if best_score is None or score > best_score:
                best, best_score = delim, score
        return best or " "

    def read_text(path, text, opts):
        decimal = text_of(opts.get("DecimalSeparator", "."))
        if decimal not in (".", ","):
            raise EvalError(f"{FNAME}: DecimalSeparator '.' یا "
                            "',' است")
        comment = text_of(opts.get("CommentStyle", "auto"))
        if comment is None or comment not in ("auto", "", "%",
                                              "#", "//"):
            raise EvalError(f"{FNAME}: CommentStyle یکی از '%' و "
                            "'#' و '//' و 'auto' است")
        skip_given = None
        if "NumHeaderLines" in opts:
            try:
                skip_given = int(H["scalar"](
                    opts["NumHeaderLines"]))
            except EvalError:
                raise EvalError(f"{FNAME}: NumHeaderLines عدد "
                                "اسکالر است") from None
            if skip_given < 0:
                raise EvalError(f"{FNAME}: NumHeaderLines منفی "
                                "نمی‌شود")
        lines, skipped = [], 0
        for i, line in enumerate(text.splitlines()):
            s = line.strip()
            is_comment = s.startswith(("%", "#", "//")) \
                if comment == "auto" else \
                bool(comment) and s.startswith(comment)
            if not s or is_comment \
                    or (skip_given is not None
                        and i < skip_given):
                skipped += 1
                continue
            lines.append(line)
        if not lines:
            raise EvalError(f"{FNAME}: در {path} سطر عددی نیست")
        delim = text_of(opts.get("Delimiter", "auto"))
        if delim is None:
            raise EvalError(f"{FNAME}: Delimiter رشته است")
        names_map = {"comma": ",", "semicolon": ";", "tab": "\t",
                     "pipe": "|", "space": " ", "whitespace": " "}
        if delim.lower() == "auto":
            delim = sniff(lines, decimal)
        else:
            delim = names_map.get(delim.lower(), delim)
            if len(delim) != 1:
                raise EvalError(f"{FNAME}: Delimiter یک نویسه است")

        def split(line):
            return line.split() if delim == " " else \
                [p.strip() for p in line.split(delim)]

        rows = []
        for line in lines:
            entries = [parse_entry(tok, decimal)
                       for tok in split(line)]
            if any(e == "bad" for e in entries):
                if not rows and skip_given is None:
                    skipped += 1  # leading header line
                    continue
                raise EvalError(
                    f"{FNAME}: ورودی غیرعددی در سطر {line.strip()!r}"
                    "؛ سرسطرها را با NumHeaderLines رد کن")
            rows.append(entries)
        if not rows:
            raise EvalError(f"{FNAME}: در {path} سطر عددی نیست")
        width = max(len(r) for r in rows)
        if any(len(r) != width for r in rows):
            raise EvalError(f"{FNAME}: سطرها شمار ستون نابرابر "
                            "دارند")
        is_cplx = any(isinstance(e, complex)
                      for r in rows for e in r)
        missing = sum(1 for r in rows for e in r if e is None)
        if is_cplx:
            mat = np.array([[complex(np.nan, np.nan) if e is None
                             else complex(e) for e in r]
                            for r in rows], dtype=complex)
        else:
            mat = np.array([[np.nan if e is None else float(e)
                             for e in r] for r in rows],
                           dtype=float)
        return mat, skipped, missing, is_cplx

    def read_npy(path, blob):
        if len(blob) < 10 or blob[:6] != b"\x93NUMPY":
            raise EvalError(f"{FNAME}: {path} فایل .npy نیست")
        major = blob[6]
        if major == 1:
            hlen = struct.unpack_from("<H", blob, 8)[0]
            head = blob[10:10 + hlen]
            offset = 10 + hlen
        elif major in (2, 3):
            hlen = struct.unpack_from("<I", blob, 8)[0]
            head = blob[12:12 + hlen]
            offset = 12 + hlen
        else:
            raise EvalError(f"{FNAME}: نسخهٔ .npy {major} "
                            "پشتیبانی نمی‌شود")
        try:
            meta = ast.literal_eval(head.decode("latin-1").strip())
            descr, fortran, shape = (meta["descr"],
                                     meta["fortran_order"],
                                     meta["shape"])
        except (ValueError, KeyError, SyntaxError) as e:
            raise EvalError(f"{FNAME}: سربرگ .npy خراب است "
                            f"({e})") from None
        dt = np.dtype(descr)
        if dt.kind not in "fiubc":
            raise EvalError(f"{FNAME}: نوع .npy {descr} عددی "
                            "نیست")
        count = int(np.prod(shape)) if shape else 1
        need = count * dt.itemsize
        if len(blob) - offset < need:
            raise EvalError(f"{FNAME}: بدنهٔ .npy بریده است")
        arr = np.frombuffer(blob[offset:offset + need],
                            dtype=dt).copy()
        arr = arr.reshape(shape if shape else (1, 1),
                          order="F" if fortran else "C")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim > 2:
            raise EvalError(f"{FNAME}: .npy چندبعدی است؛ برش "
                            "دوبعدی بده")
        if dt.kind == "b":
            arr = arr.astype(bool)
        elif dt.kind == "c":
            arr = arr.astype(complex)
        else:
            arr = arr.astype(float)
        return arr

    def read_raw(path, blob, opts, fmt):
        if fmt not in _DTYPES:
            raise EvalError(
                f"{FNAME}: Format باینری یکی از "
                + ", ".join(sorted(_DTYPES)) + " است")
        if "Dimensions" not in opts:
            raise EvalError(f"{FNAME}: خواندن باینری خام "
                            "Dimensions [rows cols] می‌خواهد")
        dv = H["as_array"](opts["Dimensions"])
        if type(dv) is not np.ndarray or dv.size != 2:
            raise EvalError(f"{FNAME}: Dimensions بردار "
                            "[rows cols] است")
        rows, cols = (int(x) for x in dv.ravel())
        if rows < 1 or cols < 1:
            raise EvalError(f"{FNAME}: Dimensions مثبت است")
        order = (text_of(opts.get("ByteOrder", "little")) or "") \
            .lower()
        if order not in ("little", "big", "ieee-le", "ieee-be"):
            raise EvalError(f"{FNAME}: ByteOrder 'little' یا "
                            "'big' است")
        code, size = _DTYPES[fmt]
        code = (">" if order in ("big", "ieee-be") else "<") \
            + code[1]
        need = rows * cols * size
        if len(blob) < need:
            raise EvalError(
                f"{FNAME}: فایل {len(blob)} بایت است ولی ماتریس "
                f"{rows}x{cols} از نوع {fmt} {need} بایت می‌خواهد")
        vals = struct.unpack_from(f"{code[0]}{rows * cols}"
                                  f"{code[1]}", blob, 0)
        # column-major, like fread
        mat = np.array(vals, dtype=float).reshape(
            (rows, cols), order="F")
        return mat

    def readmatrix2(it, a):
        if not a or text_of(a[0]) is None:
            raise EvalError(
                f"{FNAME} نام فایل می‌خواهد: "
                "[A, info] = readmatrix2('data.txt')")
        path = text_of(a[0])
        opts = H["name_value"](FNAME, a[1:], OPTS)
        fmt = (text_of(opts.get("Format", "")) or "").lower()
        base = path[:-3] if path.lower().endswith(".gz") else path
        ext = os.path.splitext(base)[1].lower().lstrip(".")
        try:
            if path.lower().endswith(".gz"):
                with gzip.open(path, "rb") as fh:
                    blob = fh.read()
            else:
                with open(path, "rb") as fh:
                    blob = fh.read()
        except FileNotFoundError:
            raise EvalError(f"{FNAME}: فایل پیدا نشد: {path}") \
                from None
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل خوانده نشد: {path} "
                            f"({e.strerror or e})") from None

        skipped = missing = 0
        if fmt in _DTYPES or ext in ("bin", "dat", "raw") and fmt:
            mat = read_raw(path, blob, opts, fmt or "double")
            kind = "raw-" + (fmt or "double")
        elif ext == "npy" or blob[:6] == b"\x93NUMPY":
            mat = read_npy(path, blob)
            kind = "npy"
        elif ext == "json" or fmt == "json":
            try:
                value = json.loads(blob.decode("utf-8-sig"))
            except (ValueError, UnicodeDecodeError) as e:
                raise EvalError(f"{FNAME}: JSON نامعتبر است "
                                f"({e})") from None
            if isinstance(value, list) and value and all(
                    isinstance(r, list) for r in value):
                if len({len(r) for r in value}) != 1 or not all(
                        isinstance(x, (int, float))
                        and not isinstance(x, bool) or x is None
                        for r in value for x in r):
                    raise EvalError(f"{FNAME}: JSON باید ماتریس "
                                    "عددی مستطیلی باشد")
                mat = np.array([[np.nan if x is None else float(x)
                                 for x in r] for r in value])
                missing = sum(1 for r in value for x in r
                              if x is None)
            elif isinstance(value, list) and all(
                    isinstance(x, (int, float))
                    and not isinstance(x, bool) or x is None
                    for x in value):
                mat = np.array([[np.nan if x is None else float(x)
                                 for x in value]])
                missing = sum(1 for x in value if x is None)
            else:
                raise EvalError(f"{FNAME}: JSON باید آرایهٔ عددی "
                                "باشد")
            kind = "json"
        else:
            encoding = (text_of(opts.get("Encoding", "utf-8"))
                        or "").lower()
            if encoding not in ("utf-8", "utf8", "latin-1",
                                "latin1", "ascii"):
                raise EvalError(f"{FNAME}: Encoding یکی از "
                                "'utf-8' و 'latin-1' است")
            try:
                text = blob.decode(
                    {"utf8": "utf-8", "latin1": "latin-1"}.get(
                        encoding, encoding))
            except UnicodeDecodeError as e:
                raise EvalError(f"{FNAME}: متن با {encoding} "
                                f"خوانده نشد ({e})") from None
            if text.startswith("\ufeff"):
                text = text[1:]
            mat, skipped, missing, _ = read_text(path, text, opts)
            kind = "text"
        mat = apply_range(mat, opts)
        info = info_struct(path, kind, mat.shape, skipped, missing,
                           bool(np.iscomplexobj(mat)))
        return H["multi_out"](it, [mat, info])

    help_text = (
        "[A, info] = readmatrix2(path, 'Delimiter', 'auto', ...)\n"
        "خواندن ماتریس عددی، گونهٔ قوی‌تر readmatrix هسته: متن با "
        "سطر توضیح (٪ و # و //)، رد خودکار سرسطرهای غیرعددی، "
        "حدس جداکننده، اعشار اروپایی با DecimalSeparator، نمای "
        "فورترنی 1.0D+02، ورودی مختلط 1+2i و نشانهٔ مفقود به‌صورت "
        "NaN؛ آرایهٔ عددی JSON؛ فایل NumPy با پسوند .npy (ترتیب "
        "فورترنی و نوع‌های رایج)؛ و باینری خام با Format و "
        "Dimensions به ترتیب ستونی مانند fread. Range زیرماتریس "
        "می‌دهد و info قالب و شمار سطر ردشده و مفقود را گزارش "
        "می‌کند.\n"
        "مثال: fid = fopen(fullfile(tempdir, 'taraz_m.txt'), 'w'); "
        "fprintf(fid, '%% data\\n1 2\\n3 4\\n'); fclose(fid); "
        "[A, info] = readmatrix2(fullfile(tempdir, 'taraz_m.txt'))")
    return {FNAME: (readmatrix2, help_text, (-1, 2), "فایل و زمان")}
