"""Phase 594: matfile -- MATLAB Level-5 MAT-file (version 7).

The core save/load uses Taraz's own text format; this is the real
MATLAB binary format: 128-byte header, miCOMPRESSED (zlib) matrix
elements as MATLAB 7 writes them, and a reader that also accepts
uncompressed version-6 elements and big-endian files.  Classes:
double (real and complex), logical, char, struct, cell, sparse
(read back dense), and the integer/single classes on read.
Modes: matfile('write', path, S) where S fields are variables,
matfile('read', path [, 'name', ...]), matfile('info', path)
listing variables without decoding their data.
"""
import struct
import zlib

# data element types
MI_INT8, MI_UINT8, MI_INT16, MI_UINT16 = 1, 2, 3, 4
MI_INT32, MI_UINT32, MI_SINGLE, MI_DOUBLE = 5, 6, 7, 9
MI_INT64, MI_UINT64, MI_MATRIX, MI_COMPRESSED = 12, 13, 14, 15
MI_UTF8, MI_UTF16, MI_UTF32 = 16, 17, 18
# array classes
MX_CELL, MX_STRUCT, MX_OBJECT, MX_CHAR = 1, 2, 3, 4
MX_SPARSE, MX_DOUBLE, MX_SINGLE = 5, 6, 7
MX_INT8, MX_UINT8, MX_INT16, MX_UINT16 = 8, 9, 10, 11
MX_INT32, MX_UINT32, MX_INT64, MX_UINT64 = 12, 13, 14, 15
CLASS_NAMES = {1: "cell", 2: "struct", 3: "object", 4: "char",
               5: "sparse", 6: "double", 7: "single", 8: "int8",
               9: "uint8", 10: "int16", 11: "uint16",
               12: "int32", 13: "uint32", 14: "int64",
               15: "uint64", 16: "function_handle", 17: "opaque"}
FLAG_COMPLEX = 0x0800
FLAG_GLOBAL = 0x0400
FLAG_LOGICAL = 0x0200


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StringArray = H["StringArray"]
    TableArray = H["TableArray"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    FNAME = "matfile"

    def num(x):
        return np.array([[float(x)]])

    def align8(n):
        return (n + 7) // 8 * 8

    def element(mtype, payload, pad=True):
        if len(payload) <= 4 and pad:
            # small data element format
            return struct.pack("<HH", mtype, len(payload)) + \
                payload.ljust(4, b"\x00")
        return struct.pack("<II", mtype, len(payload)) + \
            (payload.ljust(align8(len(payload)), b"\x00")
             if pad else payload)

    def matrix_element(name, body):
        return element(MI_MATRIX, body)

    def encode_value(v, name=b""):
        """One miMATRIX element payload (without outer tag)."""
        kind = type(v).__name__
        if isinstance(v, str):
            codes = [ord(c) for c in v]
            flags = MX_CHAR
            dims = [1, len(codes)] if codes else [0, 0]
            body = element(MI_UINT32, struct.pack("<II", flags, 0))
            body += element(MI_INT32,
                            struct.pack(f"<{len(dims)}i", *dims))
            body += element(MI_INT8, name)
            body += element(MI_UINT16,
                            struct.pack(f"<{len(codes)}H", *codes))
            return body
        if isinstance(v, StringArray):
            # MATLAB string class is opaque MCOS; a cell of char
            # is the interoperable representation.
            cells = [[v.data[i][j] or "" for j in range(v.shape[1])]
                     for i in range(v.shape[0])]
            return encode_cell(cells, name)
        if type(v) is np.ndarray:
            if v.ndim > 2:
                raise EvalError(f"{FNAME}: آرایهٔ چندبعدی در این "
                                "زیرمجموعه نوشته نمی‌شود")
            arr = v.reshape(v.shape if v.ndim == 2 else (1, -1))
            dims = list(arr.shape)
            if v.dtype == bool:
                flags = MX_UINT8 | FLAG_LOGICAL
                body = element(MI_UINT32, struct.pack("<II", flags, 0))
                body += element(MI_INT32,
                                struct.pack("<2i", *dims))
                body += element(MI_INT8, name)
                body += element(MI_UINT8, bytes(
                    1 if x else 0
                    for x in arr.ravel(order="F")))
                return body
            if np.iscomplexobj(arr):
                flags = MX_DOUBLE | FLAG_COMPLEX
                body = element(MI_UINT32, struct.pack("<II", flags, 0))
                body += element(MI_INT32,
                                struct.pack("<2i", *dims))
                body += element(MI_INT8, name)
                body += element(MI_DOUBLE, struct.pack(
                    f"<{arr.size}d",
                    *[float(x) for x in arr.real.ravel(order="F")]))
                body += element(MI_DOUBLE, struct.pack(
                    f"<{arr.size}d",
                    *[float(x) for x in arr.imag.ravel(order="F")]))
                return body
            flags = MX_DOUBLE
            body = element(MI_UINT32, struct.pack("<II", flags, 0))
            body += element(MI_INT32, struct.pack("<2i", *dims))
            body += element(MI_INT8, name)
            body += element(MI_DOUBLE, struct.pack(
                f"<{arr.size}d",
                *[float(x) for x in arr.ravel(order="F")]))
            return body
        if isinstance(v, StructArray):
            fields = v.fields
            maxlen = max([1] + [len(f) + 1 for f in fields])
            body = element(MI_UINT32, struct.pack("<II", MX_STRUCT, 0))
            body += element(MI_INT32,
                            struct.pack("<2i", *v.shape))
            body += element(MI_INT8, name)
            body += element(MI_INT32, struct.pack("<i", maxlen))
            names_blob = b"".join(
                f.encode().ljust(maxlen, b"\x00") for f in fields)
            body += element(MI_INT8, names_blob)
            for d in v.flat_column_major():
                for f in fields:
                    body += matrix_element(
                        b"", encode_value(d[f]))
            return body
        if isinstance(v, CellArray):
            cells = [[v.data[i][j] for j in range(v.shape[1])]
                     for i in range(v.shape[0])]
            return encode_cell(cells, name)
        if isinstance(v, TableArray):
            raise EvalError(f"{FNAME}: جدول مستقیم MAT نمی‌شود؛ "
                            "struct2table را وارونه کن یا ستون‌ها "
                            "را جدا بده")
        if kind == "SparseArray":
            raise EvalError(f"{FNAME}: ماتریس sparse در این "
                            "زیرمجموعه نوشته نمی‌شود؛ full کن")
        raise EvalError(f"{FNAME}: مقدار از نوع {kind} نوشته "
                        "نمی‌شود")

    def encode_cell(cells, name):
        rows = len(cells)
        cols = len(cells[0]) if rows else 0
        body = element(MI_UINT32, struct.pack("<II", MX_CELL, 0))
        body += element(MI_INT32, struct.pack("<2i", rows, cols))
        body += element(MI_INT8, name)
        for j in range(cols):
            for i in range(rows):
                body += matrix_element(
                    b"", encode_value(cells[i][j]))
        return body

    def write_mat(path, variables, compress):
        header_text = ("MATLAB 7.0 MAT-file, Platform: GLNXA64, "
                       "Created by Taraz matfile (phase 594)")
        header = header_text.encode().ljust(116, b" ")
        header += b"\x00" * 8            # subsystem data offset
        header += struct.pack("<H", 0x0100) + b"IM"
        blob = bytearray(header)
        for name, value in variables.items():
            if not name.isidentifier() or len(name) > 63:
                raise EvalError(f"{FNAME}: نام متغیر {name!r} "
                                "نامعتبر است")
            payload = matrix_element(name.encode(),
                                     encode_value(value,
                                                  name.encode()))
            if compress:
                # compressed elements are not padded to 8 bytes
                blob += element(MI_COMPRESSED,
                                zlib.compress(payload), pad=False)
            else:
                blob += payload
        try:
            with open(path, "wb") as fh:
                fh.write(blob)
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل نوشته نشد: {path} "
                            f"({e.strerror or e})") from None
        return len(blob)

    # ---------------- reading ----------------
    class Elements:
        """Sequential data-element reader over a byte string."""

        def __init__(self, blob, endian="<"):
            self.blob, self.pos, self.endian = blob, 0, endian

        def next(self):
            """(type, payload) or None at end."""
            if self.pos + 8 > len(self.blob):
                return None
            word = struct.unpack_from(
                self.endian + "I", self.blob, self.pos)[0]
            small_size = word >> 16
            if small_size:
                mtype = word & 0xFFFF
                payload = self.blob[self.pos + 4:
                                    self.pos + 4 + small_size]
                self.pos += 8
                return mtype, payload
            mtype, size = struct.unpack_from(
                self.endian + "II", self.blob, self.pos)
            start = self.pos + 8
            payload = self.blob[start:start + size]
            if len(payload) < size:
                raise EvalError(f"{FNAME}: عنصر دادهٔ MAT بریده "
                                "است")
            self.pos = start + (size if mtype == MI_COMPRESSED
                                else align8(size))
            return mtype, payload

        def expect(self, what):
            item = self.next()
            if item is None:
                raise EvalError(f"{FNAME}: {what} در فایل MAT "
                                "نیست")
            return item

    _NUMERIC = {
        MI_INT8: ("b", 1), MI_UINT8: ("B", 1),
        MI_INT16: ("h", 2), MI_UINT16: ("H", 2),
        MI_INT32: ("i", 4), MI_UINT32: ("I", 4),
        MI_SINGLE: ("f", 4), MI_DOUBLE: ("d", 8),
        MI_INT64: ("q", 8), MI_UINT64: ("Q", 8),
    }

    def decode_numeric(mtype, payload, count, endian):
        fmt, size = _NUMERIC[mtype]
        if len(payload) < count * size:
            raise EvalError(f"{FNAME}: دادهٔ عددی MAT بریده است")
        return list(struct.unpack_from(
            f"{endian}{count}{fmt}", payload))

    def decode_matrix(payload, endian, depth=0):
        """-> (name, value, class_name, dims)"""
        if depth > 64:
            raise EvalError(f"{FNAME}: تودرتویی MAT بیش از حد "
                            "است")
        el = Elements(payload, endian)
        _t, flags_payload = el.expect("پرچم‌های آرایه")
        if len(flags_payload) < 8:
            raise EvalError(f"{FNAME}: ماتریس MAT بریده است")
        flags, nzmax = struct.unpack_from(
            endian + "II", flags_payload)
        cls = flags & 0xFF
        is_complex = bool(flags & FLAG_COMPLEX)
        is_logical = bool(flags & FLAG_LOGICAL)
        _t, dims_payload = el.expect("ابعاد")
        dims = list(struct.unpack(
            f"{endian}{len(dims_payload) // 4}i", dims_payload))
        _t, name_payload = el.expect("نام")
        name = name_payload.decode("utf-8", "replace")
        count = 1
        for d in dims:
            count *= d
        if cls == MX_CHAR:
            mtype, data = el.expect("دادهٔ char")
            if mtype in (MI_UINT16, MI_UTF16):
                codes = decode_numeric(MI_UINT16, data, count,
                                       endian)
                text = "".join(chr(c) for c in codes)
            elif mtype in (MI_UINT8, MI_UTF8, MI_INT8):
                text = data[:count].decode("utf-8", "replace")
            elif mtype in (MI_UINT32, MI_UTF32):
                codes = decode_numeric(MI_UINT32, data, count,
                                       endian)
                text = "".join(chr(c) for c in codes)
            else:
                raise EvalError(f"{FNAME}: کدگذاری char نوع "
                                f"{mtype} خوانده نمی‌شود")
            return name, text, "char", dims
        if cls in (MX_DOUBLE, MX_SINGLE, MX_INT8, MX_UINT8,
                   MX_INT16, MX_UINT16, MX_INT32, MX_UINT32,
                   MX_INT64, MX_UINT64):
            mtype, data = el.expect("دادهٔ عددی")
            if mtype not in _NUMERIC:
                raise EvalError(f"{FNAME}: نوع دادهٔ عددی "
                                f"{mtype} ناشناخته")
            real = decode_numeric(mtype, data, count, endian)
            arr = np.array(real, dtype=float)
            if is_complex:
                mtype2, data2 = el.expect("بخش موهومی")
                imag = decode_numeric(mtype2, data2, count,
                                      endian)
                arr = arr + 1j * np.array(imag, dtype=float)
            shape = dims if len(dims) >= 2 else [1, dims[0]] \
                if dims else [0, 0]
            arr = arr.reshape(shape, order="F") if count else \
                np.empty(shape)
            if is_logical:
                arr = arr.astype(bool)
            return name, arr, CLASS_NAMES.get(cls, "?"), dims
        if cls == MX_STRUCT:
            _t, len_payload = el.expect("طول نام فیلد")
            maxlen = struct.unpack(endian + "i", len_payload)[0]
            _t, names_payload = el.expect("نام فیلدها")
            fields = []
            for i in range(0, len(names_payload), maxlen):
                raw = names_payload[i:i + maxlen]
                fields.append(raw.split(b"\x00")[0]
                              .decode("utf-8", "replace"))
            rows = dims[0] if dims else 0
            cols = dims[1] if len(dims) > 1 else 1
            elements = []
            for _ in range(rows * cols):
                d = {}
                for f in fields:
                    _t, sub = el.expect("فیلد struct")
                    _n, val, _c, _d = decode_matrix(
                        sub, endian, depth + 1)
                    d[f] = val
                elements.append(d)
            grid = [[elements[j * rows + i] for j in range(cols)]
                    for i in range(rows)]
            return name, StructArray(fields, grid), "struct", dims
        if cls == MX_CELL:
            rows = dims[0] if dims else 0
            cols = dims[1] if len(dims) > 1 else 1
            elements = []
            for _ in range(rows * cols):
                _t, sub = el.expect("خانهٔ سلول")
                _n, val, _c, _d = decode_matrix(
                    sub, endian, depth + 1)
                elements.append(val)
            grid = [[elements[j * rows + i] for j in range(cols)]
                    for i in range(rows)]
            return name, CellArray(grid), "cell", dims
        if cls == MX_SPARSE:
            mtype, ir = el.expect("شاخص سطر sparse")
            row_idx = decode_numeric(mtype, ir, nzmax, endian)
            mtype, jc = el.expect("شاخص ستون sparse")
            ncols = dims[1] if len(dims) > 1 else 1
            col_ptr = decode_numeric(mtype, jc, ncols + 1,
                                     endian)
            mtype, data = el.expect("دادهٔ sparse")
            vals = decode_numeric(mtype, data, nzmax, endian)
            if is_complex:
                mtype, data2 = el.expect("بخش موهومی sparse")
                imag = decode_numeric(mtype, data2, nzmax, endian)
                vals = [complex(r, i)
                        for r, i in zip(vals, imag)]
            arr = np.zeros(dims, dtype=complex if is_complex
                           else float)
            for j in range(ncols):
                for k in range(col_ptr[j], col_ptr[j + 1]):
                    arr[row_idx[k], j] = vals[k]
            if is_logical:
                arr = arr.astype(bool)
            return name, arr, "sparse", dims
        raise EvalError(
            f"{FNAME}: ردهٔ {CLASS_NAMES.get(cls, cls)} در فایل "
            "MAT خوانده نمی‌شود")

    def read_mat(path):
        try:
            with open(path, "rb") as fh:
                blob = fh.read()
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل خوانده نشد: {path} "
                            f"({e.strerror or e})") from None
        if len(blob) < 128:
            raise EvalError(f"{FNAME}: {path} فایل MAT سطح 5 "
                            "نیست (سربرگ 128 بایتی ندارد)")
        endian_marker = blob[126:128]
        if endian_marker == b"IM":
            endian = "<"
        elif endian_marker == b"MI":
            endian = ">"
        else:
            raise EvalError(f"{FNAME}: {path} فایل MAT سطح 5 "
                            "نیست (نشان endian نیست)")
        header_text = blob[:116].decode("utf-8", "replace") \
            .strip()
        el = Elements(blob[128:], endian)
        variables, order = {}, []
        while True:
            item = el.next()
            if item is None:
                break
            mtype, payload = item
            if mtype == MI_COMPRESSED:
                try:
                    inner = zlib.decompress(payload)
                except zlib.error as e:
                    raise EvalError(f"{FNAME}: عنصر فشردهٔ MAT "
                                    f"خراب است ({e})") from None
                sub = Elements(inner, endian)
                mtype2, payload2 = sub.expect("ماتریس فشرده")
                if mtype2 != MI_MATRIX:
                    raise EvalError(f"{FNAME}: عنصر فشردهٔ MAT "
                                    "ماتریس نیست")
                name, value, cls, dims = decode_matrix(
                    payload2, endian)
                variables[name] = (value, cls, dims,
                                   len(payload))
                order.append(name)
            elif mtype == MI_MATRIX:
                name, value, cls, dims = decode_matrix(
                    payload, endian)
                variables[name] = (value, cls, dims, len(payload))
                order.append(name)
            else:
                raise EvalError(f"{FNAME}: عنصر نوع {mtype} در "
                                "سطح بالای MAT ناشناخته است")
        return variables, order, header_text, len(blob)

    def make_info(path, mode, variables, order, header, size):
        rows = [{"name": n,
                 "class": variables[n][1],
                 "size": np.array([variables[n][2]],
                                  dtype=float)
                 if variables[n][2] else np.empty((0, 0)),
                 "bytes": num(variables[n][3])} for n in order]
        fields = ["name", "class", "size", "bytes"]
        var_struct = StructArray(fields, [rows]) if rows else \
            StructArray(fields, [])
        info_fields = ["file", "mode", "bytes", "header",
                       "variables"]
        return StructArray(info_fields, [[{
            "file": path, "mode": mode, "bytes": num(size),
            "header": header, "variables": var_struct}]])

    def matfile(it, a):
        if len(a) < 2 or text_of(a[0]) is None or \
                text_of(a[0]).lower() not in ("write", "read",
                                              "info"):
            raise EvalError(
                f"{FNAME} حالت می‌خواهد: matfile('write', path, S)"
                " یا matfile('read', path) یا matfile('info', path)")
        mode = text_of(a[0]).lower()
        path = text_of(a[1])
        if path is None:
            raise EvalError(f"{FNAME}: نام فایل رشته است")
        if mode == "write":
            if len(a) < 3 or not isinstance(a[2], StructArray) \
                    or a[2].size != 1:
                raise EvalError(f"{FNAME}: write ساختار اسکالری "
                                "می‌خواهد که فیلدهایش متغیرها "
                                "باشند")
            opts = H["name_value"](FNAME, a[3:], ["Compress"])
            compress = True
            if "Compress" in opts:
                v = opts["Compress"]
                if type(v) is not np.ndarray or v.size != 1:
                    raise EvalError(f"{FNAME}: Compress منطقی "
                                    "است")
                compress = bool(v.item())
            d = a[2].data[0][0]
            variables = {f: d[f] for f in a[2].fields}
            n = write_mat(path, variables, compress)
            vars_read, order, header, size = read_mat(path)
            info = make_info(path, mode, vars_read, order, header,
                             size)
            return H["multi_out"](it, [num(n), info])
        variables, order, header, size = read_mat(path)
        info = make_info(path, mode, variables, order, header,
                         size)
        if mode == "info":
            return H["multi_out"](it, [info, info])
        want = []
        for arg in a[2:]:
            t = text_of(arg)
            if t is None:
                raise EvalError(f"{FNAME}: نام متغیر رشته است")
            want.append(t)
        if want:
            missing = [w for w in want if w not in variables]
            if missing:
                raise EvalError(f"{FNAME}: در {path} نیست: "
                                + ", ".join(missing))
            order = want
        fields = order
        data = {n: variables[n][0] for n in order}
        return H["multi_out"](
            it, [StructArray(fields, [[data]]), info])

    help_text = (
        "[S, info] = matfile('read', path) | [n, info] = "
        "matfile('write', path, S) | info = matfile('info', path)\n"
        "فایل MAT واقعی متلب سطح 5 نسخهٔ 7: سربرگ 128 بایتی و "
        "عنصرهای miCOMPRESSED فشرده با zlib، چنان‌که متلب "
        "می‌نویسد؛ خواننده عنصر فشرده‌نشدهٔ نسخهٔ 6 و فایل "
        "big-endian را نیز می‌خواند. رده‌ها: double حقیقی و "
        "مختلط، logical، char، struct، cell و sparse (در خواندن "
        "چگال برمی‌گردد) و رده‌های صحیح و single در خواندن. "
        "فیلدهای S متغیرهای فایل‌اند، خواندن گزینشی با نام "
        "متغیر و info فهرست متغیرها با رده و اندازه است. این با "
        "save و load هسته فرق دارد که قالب متنی خود تراز است.\n"
        "مثال: S = struct('A', [1 2; 3 4], 'name', 'taraz'); "
        "matfile('write', fullfile(tempdir, 'taraz.mat'), S); "
        "T = matfile('read', fullfile(tempdir, 'taraz.mat'))")
    return {FNAME: (matfile, help_text, (-1, 2), "فایل و زمان")}
