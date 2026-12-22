"""Phase 592: parquet -- Apache Parquet read/write (flat schema).

A genuine Parquet implementation, not a private format: Thrift
compact-protocol footer (FileMetaData/SchemaElement/RowGroup/
ColumnChunk/ColumnMetaData/PageHeader), data page v1, PLAIN and
RLE_DICTIONARY encodings, RLE/bit-packed-hybrid definition levels
for nulls, BOOLEAN/INT32/INT64/FLOAT/DOUBLE/BYTE_ARRAY types,
UTF8 logical type, column statistics (min/max/null count), gzip
compression on write and uncompressed/gzip/snappy on read.
Modes: parquet('write', path, T), parquet('read', path),
parquet('info', path).  Nested schemas and data page v2 are
refused with a clear error rather than misread.
"""
import gzip as _gzip
import struct


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StringArray = H["StringArray"]
    TableArray = H["TableArray"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    FNAME = "parquet"

    # Parquet enums
    T_BOOLEAN, T_INT32, T_INT64, T_INT96 = 0, 1, 2, 3
    T_FLOAT, T_DOUBLE, T_BYTE_ARRAY, T_FLBA = 4, 5, 6, 7
    TYPE_NAMES = {0: "BOOLEAN", 1: "INT32", 2: "INT64",
                  3: "INT96", 4: "FLOAT", 5: "DOUBLE",
                  6: "BYTE_ARRAY", 7: "FIXED_LEN_BYTE_ARRAY"}
    ENC_PLAIN, ENC_PLAIN_DICT, ENC_RLE, ENC_RLE_DICT = 0, 2, 3, 8
    ENC_NAMES = {0: "PLAIN", 2: "PLAIN_DICTIONARY", 3: "RLE",
                 4: "BIT_PACKED", 5: "DELTA_BINARY_PACKED",
                 6: "DELTA_LENGTH_BYTE_ARRAY",
                 7: "DELTA_BYTE_ARRAY", 8: "RLE_DICTIONARY",
                 9: "BYTE_STREAM_SPLIT"}
    CODEC_NAMES = {0: "UNCOMPRESSED", 1: "SNAPPY", 2: "GZIP",
                   3: "LZO", 4: "BROTLI", 5: "LZ4", 6: "ZSTD",
                   7: "LZ4_RAW"}
    REQUIRED, OPTIONAL = 0, 1

    def num(x):
        return np.array([[float(x)]])

    # ---------- Thrift compact protocol ----------
    # Values are tagged tuples: ('i32', v) ('i64', v) ('bool', v)
    # ('bin', bytes) ('list', elem_tag, [values]) ('struct', dict)
    _CT = {"bool": None, "byte": 3, "i16": 4, "i32": 5, "i64": 6,
           "double": 7, "bin": 8, "list": 9, "struct": 12}

    def _varint(n):
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            if n:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    def _zigzag(n):
        return (n << 1) ^ (n >> 63) if n < 0 else n << 1

    def thrift_encode(value):
        tag = value[0]
        if tag in ("i16", "i32", "i64", "byte"):
            return _varint(_zigzag(value[1]))
        if tag == "bin":
            data = value[1]
            if isinstance(data, str):
                data = data.encode("utf-8")
            return _varint(len(data)) + data
        if tag == "list":
            elem_tag, items = value[1], value[2]
            ct = _CT[elem_tag]
            if elem_tag == "bool":
                ct = 2
            if len(items) <= 14:
                head = bytes([(len(items) << 4) | ct])
            else:
                head = bytes([0xF0 | ct]) + _varint(len(items))
            return head + b"".join(thrift_encode(x) for x in items)
        if tag == "struct":
            out = bytearray()
            last = 0
            for fid in sorted(value[1]):
                fv = value[1][fid]
                if fv[0] == "bool":
                    ct = 1 if fv[1] else 2
                    delta = fid - last
                    if 0 < delta <= 15:
                        out.append((delta << 4) | ct)
                    else:
                        out.append(ct)
                        out += _varint(_zigzag(fid))
                    last = fid
                    continue
                ct = _CT[fv[0]]
                delta = fid - last
                if 0 < delta <= 15:
                    out.append((delta << 4) | ct)
                else:
                    out.append(ct)
                    out += _varint(_zigzag(fid))
                last = fid
                out += thrift_encode(fv)
            out.append(0)
            return bytes(out)
        raise EvalError(f"{FNAME}: برچسب Thrift ناشناخته {tag}")

    class ThriftReader:
        def __init__(self, blob, offset=0):
            self.blob, self.pos = blob, offset

        def byte(self):
            if self.pos >= len(self.blob):
                raise EvalError(f"{FNAME}: فرادادهٔ Thrift بریده "
                                "است")
            b = self.blob[self.pos]
            self.pos += 1
            return b

        def varint(self):
            result = shift = 0
            while True:
                b = self.byte()
                result |= (b & 0x7F) << shift
                if not b & 0x80:
                    return result
                shift += 7
                if shift > 70:
                    raise EvalError(f"{FNAME}: varint Thrift "
                                    "نامعتبر")

        def zigzag(self):
            n = self.varint()
            return (n >> 1) ^ -(n & 1)

        def value(self, ct):
            if ct in (1, 2):
                return ct == 1
            if ct in (3, 4, 5, 6):
                return self.zigzag()
            if ct == 7:
                raw = self.blob[self.pos:self.pos + 8]
                self.pos += 8
                return struct.unpack("<d", raw)[0]
            if ct == 8:
                n = self.varint()
                raw = self.blob[self.pos:self.pos + n]
                if len(raw) != n:
                    raise EvalError(f"{FNAME}: رشتهٔ Thrift بریده")
                self.pos += n
                return raw
            if ct in (9, 10):
                head = self.byte()
                size, elem_ct = head >> 4, head & 0x0F
                if size == 15:
                    size = self.varint()
                return [self.value(elem_ct) for _ in range(size)]
            if ct == 11:
                size = self.varint()
                if size == 0:
                    return {}
                kv = self.byte()
                return {self.value(kv >> 4): self.value(kv & 0x0F)
                        for _ in range(size)}
            if ct == 12:
                return self.struct()
            raise EvalError(f"{FNAME}: نوع Thrift {ct} ناشناخته")

        def struct(self):
            out, last = {}, 0
            while True:
                head = self.byte()
                if head == 0:
                    return out
                delta, ct = head >> 4, head & 0x0F
                fid = last + delta if delta else self.zigzag()
                last = fid
                out[fid] = self.value(ct)

    # ---------- PLAIN encoding ----------
    def plain_encode(ptype, values, type_length=None):
        if ptype == T_BOOLEAN:
            out = bytearray((len(values) + 7) // 8)
            for i, v in enumerate(values):
                if v:
                    out[i // 8] |= 1 << (i % 8)
            return bytes(out)
        if ptype == T_INT32:
            return struct.pack(f"<{len(values)}i", *values)
        if ptype == T_INT64:
            return struct.pack(f"<{len(values)}q", *values)
        if ptype == T_FLOAT:
            return struct.pack(f"<{len(values)}f", *values)
        if ptype == T_DOUBLE:
            return struct.pack(f"<{len(values)}d", *values)
        if ptype == T_BYTE_ARRAY:
            out = bytearray()
            for v in values:
                out += struct.pack("<i", len(v)) + v
            return bytes(out)
        if ptype == T_FLBA:
            return b"".join(values)
        raise EvalError(f"{FNAME}: نوع {ptype} نوشته نمی‌شود")

    def plain_decode(ptype, blob, count, type_length=None):
        if ptype == T_BOOLEAN:
            return [bool(blob[i // 8] >> (i % 8) & 1)
                    for i in range(count)]
        fmt = {T_INT32: "i", T_INT64: "q", T_FLOAT: "f",
               T_DOUBLE: "d"}.get(ptype)
        if fmt:
            size = struct.calcsize(fmt)
            if len(blob) < count * size:
                raise EvalError(f"{FNAME}: صفحهٔ داده بریده است")
            return list(struct.unpack_from(f"<{count}{fmt}", blob))
        if ptype == T_BYTE_ARRAY:
            out, pos = [], 0
            for _ in range(count):
                if pos + 4 > len(blob):
                    raise EvalError(f"{FNAME}: صفحهٔ داده بریده")
                n = struct.unpack_from("<i", blob, pos)[0]
                pos += 4
                if n < 0 or pos + n > len(blob):
                    raise EvalError(f"{FNAME}: طول BYTE_ARRAY "
                                    "نامعتبر")
                out.append(blob[pos:pos + n])
                pos += n
            return out
        if ptype == T_FLBA:
            if not type_length:
                raise EvalError(f"{FNAME}: type_length برای "
                                "FIXED_LEN_BYTE_ARRAY نیست")
            return [blob[i * type_length:(i + 1) * type_length]
                    for i in range(count)]
        raise EvalError(f"{FNAME}: نوع {TYPE_NAMES.get(ptype)} "
                        "خوانده نمی‌شود")

    # ---------- RLE / bit-packed hybrid ----------
    def rle_encode(values, bit_width):
        """Length-prefixed hybrid encoding (for levels).  Literal
        segments are bit-packed in groups of 8; padding values are
        stolen from the following run so the decoded count is
        exact, never padded in the middle."""
        if bit_width == 0:
            body = _varint(len(values) << 1)
            return struct.pack("<i", len(body)) + body
        byte_width = (bit_width + 7) // 8
        out = bytearray()

        def emit_rle(value, run):
            out.extend(_varint(run << 1))
            out.extend(int(value).to_bytes(byte_width, "little"))

        def emit_literals(group):
            groups = (len(group) + 7) // 8
            out.extend(_varint((groups << 1) | 1))
            padded = list(group) + [0] * (groups * 8 - len(group))
            acc = bits = 0
            for v in padded:
                acc |= int(v) << bits
                bits += bit_width
                while bits >= 8:
                    out.append(acc & 0xFF)
                    acc >>= 8
                    bits -= 8
            if bits:
                out.append(acc & 0xFF)

        literals = []
        i = 0
        while i < len(values):
            run = 1
            while i + run < len(values) \
                    and values[i + run] == values[i]:
                run += 1
            if run >= 8:
                if literals:
                    pad = (-len(literals)) % 8
                    take = min(pad, run)
                    literals.extend([values[i]] * take)
                    run -= take
                    i += take
                    emit_literals(literals)
                    literals = []
                if run:
                    emit_rle(values[i], run)
                    i += run
            else:
                literals.extend(values[i:i + run])
                i += run
                if len(literals) >= 63 * 8:
                    emit_literals(literals[:63 * 8])
                    literals = literals[63 * 8:]
        if literals:
            emit_literals(literals)
        return struct.pack("<i", len(out)) + bytes(out)

    def rle_decode(blob, bit_width, count, length_prefixed=True):
        if length_prefixed:
            if len(blob) < 4:
                raise EvalError(f"{FNAME}: سطوح تعریف بریده است")
            n = struct.unpack_from("<i", blob)[0]
            blob = blob[4:4 + n]
            consumed = 4 + n
        else:
            consumed = len(blob)
        out, pos = [], 0
        byte_width = (bit_width + 7) // 8
        reader = ThriftReader(blob)
        while len(out) < count:
            if reader.pos >= len(blob):
                raise EvalError(f"{FNAME}: کدگذاری RLE بریده است")
            header = reader.varint()
            if header & 1 == 0:
                run = header >> 1
                if bit_width == 0:
                    value = 0
                else:
                    raw = blob[reader.pos:reader.pos + byte_width]
                    reader.pos += byte_width
                    value = int.from_bytes(raw, "little")
                out.extend([value] * run)
            else:
                groups = header >> 1
                total = groups * 8
                nbytes = groups * bit_width
                raw = blob[reader.pos:reader.pos + nbytes]
                reader.pos += nbytes
                acc = int.from_bytes(raw, "little") if raw else 0
                mask = (1 << bit_width) - 1 if bit_width else 0
                for k in range(total):
                    out.append((acc >> (k * bit_width)) & mask)
        return out[:count], consumed

    def dict_indices_encode(indices, bit_width):
        if bit_width == 0:
            return bytes([0]) + _varint(len(indices) << 1)
        body = rle_encode(indices, bit_width)[4:]
        return bytes([bit_width]) + body

    # ---------- compression ----------
    def snappy_decompress(blob):
        reader = ThriftReader(blob)
        total = reader.varint()
        out = bytearray()
        while reader.pos < len(blob):
            tag = reader.byte()
            kind = tag & 3
            if kind == 0:
                n = tag >> 2
                if n >= 60:
                    nbytes = n - 59
                    n = int.from_bytes(
                        blob[reader.pos:reader.pos + nbytes],
                        "little")
                    reader.pos += nbytes
                n += 1
                out += blob[reader.pos:reader.pos + n]
                reader.pos += n
            else:
                if kind == 1:
                    length = 4 + ((tag >> 2) & 7)
                    offset = ((tag & 0xE0) << 3) | reader.byte()
                elif kind == 2:
                    length = 1 + (tag >> 2)
                    offset = struct.unpack_from(
                        "<H", blob, reader.pos)[0]
                    reader.pos += 2
                else:
                    length = 1 + (tag >> 2)
                    offset = struct.unpack_from(
                        "<I", blob, reader.pos)[0]
                    reader.pos += 4
                if offset == 0 or offset > len(out):
                    raise EvalError(f"{FNAME}: آفست snappy نامعتبر")
                for _ in range(length):
                    out.append(out[-offset])
        if len(out) != total:
            raise EvalError(f"{FNAME}: snappy بریده است")
        return bytes(out)

    def decompress(codec, blob, expected):
        if codec == 0:
            out = blob
        elif codec == 2:
            try:
                out = _gzip.decompress(blob)
            except OSError as e:
                raise EvalError(f"{FNAME}: gzip صفحه خراب است "
                                f"({e})") from None
        elif codec == 1:
            out = snappy_decompress(blob)
        else:
            raise EvalError(
                f"{FNAME}: فشرده‌سازی "
                f"{CODEC_NAMES.get(codec, codec)} خوانده نمی‌شود")
        if len(out) != expected:
            raise EvalError(f"{FNAME}: اندازهٔ صفحه پس از بازکردن "
                            "نمی‌خواند")
        return out

    # ---------- table <-> columns ----------
    def table_columns(table):
        cols = []
        for name, col in zip(table.names, table.cols):
            kind = type(col).__name__
            if type(col) is np.ndarray:
                if col.ndim != 2 or col.shape[1] != 1:
                    raise EvalError(f"{FNAME}: متغیر {name} باید "
                                    "یک ستون باشد")
                if col.dtype == bool:
                    cols.append((name, T_BOOLEAN,
                                 [bool(v) for v in col.ravel()],
                                 None))
                elif np.iscomplexobj(col):
                    raise EvalError(f"{FNAME}: متغیر مختلط {name} "
                                    "Parquet نمی‌شود")
                else:
                    vals = [None if v != v else float(v)
                            for v in col.ravel()]
                    present = [v for v in vals if v is not None]
                    if present and all(
                            v == int(v) and abs(v) < 2 ** 63
                            for v in present):
                        cols.append((name, T_INT64,
                                     [None if v is None else int(v)
                                      for v in vals], None))
                    else:
                        cols.append((name, T_DOUBLE, vals, None))
            elif isinstance(col, StringArray):
                if col.shape[1] != 1:
                    raise EvalError(f"{FNAME}: متغیر {name} باید "
                                    "یک ستون باشد")
                cols.append((name, T_BYTE_ARRAY,
                             [None if row[0] is None
                              else row[0].encode("utf-8")
                              for row in col.data], "utf8"))
            elif isinstance(col, CellArray):
                vals = []
                for row in col.data:
                    t = text_of(row[0])
                    if t is not None:
                        vals.append(t.encode("utf-8"))
                    elif type(row[0]) is np.ndarray \
                            and row[0].size == 0:
                        vals.append(None)
                    else:
                        raise EvalError(
                            f"{FNAME}: خانهٔ سلولی {name} رشته "
                            "یا تهی باشد")
                cols.append((name, T_BYTE_ARRAY, vals, "utf8"))
            else:
                raise EvalError(f"{FNAME}: متغیر {name} از نوع "
                                f"{kind} Parquet نمی‌شود")
        return cols

    def stats_bytes(ptype, values):
        present = [v for v in values if v is not None]
        if not present:
            return None, None, len(values)
        lo, hi = min(present), max(present)
        return (plain_encode(ptype, [hi]),
                plain_encode(ptype, [lo]),
                len(values) - len(present))

    def write_parquet(path, table, codec_name, use_dict, metadata):
        cols = table_columns(table)
        n_rows = table.height
        codec = {"none": 0, "gzip": 2}[codec_name]
        blob = bytearray(b"PAR1")
        schema = [("struct", {4: ("bin", "schema"),
                              5: ("i32", len(cols))})]
        chunks = []
        total_size = 0
        for name, ptype, values, logical in cols:
            elem = {1: ("i32", ptype), 3: ("i32", OPTIONAL),
                    4: ("bin", name)}
            if logical == "utf8":
                elem[6] = ("i32", 0)  # converted UTF8
                elem[10] = ("struct", {1: ("struct", {})})
            elif ptype == T_INT64:
                elem[10] = ("struct", {10: ("struct", {
                    1: ("byte", 64), 2: ("bool", True)})})
            schema.append(("struct", elem))

            present = [v for v in values if v is not None]
            def_levels = [0 if v is None else 1 for v in values]
            pages = bytearray()
            uncomp_total = 0
            dict_offset = None
            encodings = [ENC_RLE]
            dictionary = None
            if use_dict and ptype == T_BYTE_ARRAY and present:
                dictionary = sorted(set(present))
                index = {v: i for i, v in enumerate(dictionary)}
                indices = [index[v] for v in present]
                bit_width = max(1, (len(dictionary) - 1)
                                .bit_length())
                dict_body = plain_encode(ptype, dictionary)
                comp = _gzip.compress(dict_body) if codec == 2 \
                    else dict_body
                header = thrift_encode(("struct", {
                    1: ("i32", 2), 2: ("i32", len(dict_body)),
                    3: ("i32", len(comp)),
                    7: ("struct", {1: ("i32", len(dictionary)),
                                   2: ("i32", ENC_PLAIN)})}))
                dict_offset = len(blob)
                pages += header + comp
                uncomp_total += len(header) + len(dict_body)
                data_body = rle_encode(def_levels, 1) + \
                    dict_indices_encode(indices, bit_width)
                data_encoding = ENC_RLE_DICT
                encodings += [ENC_PLAIN, ENC_RLE_DICT]
            else:
                data_body = rle_encode(def_levels, 1) + \
                    plain_encode(ptype, present)
                data_encoding = ENC_PLAIN
                encodings.append(ENC_PLAIN)
            comp = _gzip.compress(data_body) if codec == 2 \
                else data_body
            max_b, min_b, nulls = stats_bytes(ptype, values)
            stats = {3: ("i64", nulls)}
            if max_b is not None:
                stats[1] = ("bin", max_b)
                stats[2] = ("bin", min_b)
                stats[5] = ("bin", max_b)
                stats[6] = ("bin", min_b)
            header = thrift_encode(("struct", {
                1: ("i32", 0), 2: ("i32", len(data_body)),
                3: ("i32", len(comp)),
                5: ("struct", {
                    1: ("i32", n_rows),
                    2: ("i32", data_encoding),
                    3: ("i32", ENC_RLE), 4: ("i32", ENC_RLE),
                    5: ("struct", stats)})}))
            data_offset = len(blob) + len(pages)
            pages += header + comp
            uncomp_total += len(header) + len(data_body)
            meta = {
                1: ("i32", ptype),
                2: ("list", "i32",
                    [("i32", e) for e in encodings]),
                3: ("list", "bin", [("bin", name)]),
                4: ("i32", codec),
                5: ("i64", n_rows),
                6: ("i64", uncomp_total),
                7: ("i64", len(pages)),
                9: ("i64", data_offset),
                12: ("struct", stats),
            }
            if dict_offset is not None:
                meta[11] = ("i64", dict_offset)
            chunks.append(("struct", {
                2: ("i64", dict_offset if dict_offset is not None
                    else data_offset),
                3: ("struct", meta)}))
            blob += pages
            total_size += len(pages)

        row_group = ("struct", {
            1: ("list", "struct", chunks),
            2: ("i64", total_size),
            3: ("i64", n_rows),
            6: ("i64", total_size),
            7: ("i16", 0)})
        footer = {1: ("i32", 1),
                  2: ("list", "struct", schema),
                  3: ("i64", n_rows),
                  4: ("list", "struct", [row_group]),
                  6: ("bin", "Taraz parquet (phase 592)")}
        if metadata:
            footer[5] = ("list", "struct", [
                ("struct", {1: ("bin", k), 2: ("bin", v)})
                for k, v in metadata.items()])
        footer_bytes = thrift_encode(("struct", footer))
        blob += footer_bytes
        blob += struct.pack("<i", len(footer_bytes)) + b"PAR1"
        try:
            with open(path, "wb") as fh:
                fh.write(blob)
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل نوشته نشد: {path} "
                            f"({e.strerror or e})") from None
        return len(blob)

    # ---------- reading ----------
    def read_footer(path):
        try:
            with open(path, "rb") as fh:
                blob = fh.read()
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل خوانده نشد: {path} "
                            f"({e.strerror or e})") from None
        if len(blob) < 12 or blob[:4] != b"PAR1" \
                or blob[-4:] != b"PAR1":
            raise EvalError(f"{FNAME}: {path} فایل Parquet نیست "
                            "(نشان PAR1 نیست)")
        flen = struct.unpack_from("<i", blob, len(blob) - 8)[0]
        if flen <= 0 or flen > len(blob) - 12:
            raise EvalError(f"{FNAME}: طول فرادادهٔ Parquet "
                            "نامعتبر است")
        meta = ThriftReader(blob, len(blob) - 8 - flen).struct()
        return blob, meta

    def schema_leaves(meta):
        schema = meta.get(2, [])
        if not schema:
            raise EvalError(f"{FNAME}: طرحوارهٔ Parquet نیست")
        root = schema[0]
        n_children = root.get(5, 0)
        leaves = schema[1:]
        if len(leaves) != n_children or any(
                5 in leaf and leaf.get(5, 0) for leaf in leaves):
            raise EvalError(f"{FNAME}: طرحوارهٔ تودرتو Parquet "
                            "پشتیبانی نمی‌شود؛ فقط ستون تخت")
        out = []
        for leaf in leaves:
            name = leaf.get(4, b"")
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            logical = leaf.get(10, {})
            is_utf8 = leaf.get(6) == 0 or 1 in logical
            out.append({"name": name, "type": leaf.get(1),
                        "repetition": leaf.get(3, REQUIRED),
                        "type_length": leaf.get(2),
                        "utf8": is_utf8})
        return out

    def read_column(blob, chunk_meta, leaf):
        ptype = chunk_meta[1]
        codec = chunk_meta.get(4, 0)
        total_values = chunk_meta[5]
        start = chunk_meta.get(11, chunk_meta[9])
        end = start + chunk_meta[7]
        pos = start
        dictionary = None
        values = []
        while pos < end and len(values) < total_values:
            reader = ThriftReader(blob, pos)
            header = reader.struct()
            pos = reader.pos
            page_type = header[1]
            uncomp_size, comp_size = header[2], header[3]
            body = decompress(codec, blob[pos:pos + comp_size],
                              uncomp_size)
            pos += comp_size
            if page_type == 2:  # dictionary page
                dh = header[7]
                dictionary = plain_decode(
                    ptype, body, dh[1], leaf["type_length"])
                continue
            if page_type == 3:
                raise EvalError(f"{FNAME}: صفحهٔ دادهٔ نسخهٔ 2 "
                                "Parquet پشتیبانی نمی‌شود")
            if page_type != 0:
                raise EvalError(f"{FNAME}: نوع صفحهٔ {page_type} "
                                "Parquet پشتیبانی نمی‌شود")
            dh = header[5]
            n_values, encoding = dh[1], dh[2]
            offset = 0
            if leaf["repetition"] == OPTIONAL:
                def_levels, consumed = rle_decode(
                    body, 1, n_values)
                offset = consumed
            else:
                def_levels = [1] * n_values
            n_present = sum(def_levels)
            rest = body[offset:]
            if encoding == ENC_PLAIN:
                present = plain_decode(ptype, rest, n_present,
                                       leaf["type_length"])
            elif encoding in (ENC_PLAIN_DICT, ENC_RLE_DICT):
                if dictionary is None:
                    raise EvalError(f"{FNAME}: صفحهٔ دیکشنری پیش "
                                    "از داده نیست")
                if not rest:
                    raise EvalError(f"{FNAME}: شاخص دیکشنری نیست")
                bit_width = rest[0]
                indices, _ = rle_decode(rest[1:], bit_width,
                                        n_present,
                                        length_prefixed=False)
                present = [dictionary[i] for i in indices]
            else:
                raise EvalError(
                    f"{FNAME}: کدگذاری "
                    f"{ENC_NAMES.get(encoding, encoding)} خوانده "
                    "نمی‌شود")
            it = iter(present)
            values.extend(next(it) if d else None
                          for d in def_levels)
        return values[:total_values]

    def column_info(meta, leaves):
        rows = []
        for rg in meta.get(4, []):
            for chunk, leaf in zip(rg.get(1, []), leaves):
                cm = chunk.get(3, {})
                stats = cm.get(12, {})
                rows.append({
                    "name": leaf["name"],
                    "type": TYPE_NAMES.get(leaf["type"], "?"),
                    "codec": CODEC_NAMES.get(cm.get(4, 0), "?"),
                    "encodings": ",".join(
                        ENC_NAMES.get(e, str(e))
                        for e in cm.get(2, [])),
                    "nulls": num(stats.get(3, 0)),
                    "bytes": num(cm.get(7, 0))})
        fields = ["name", "type", "codec", "encodings", "nulls",
                  "bytes"]
        return StructArray(fields, [rows]) if rows else \
            StructArray(fields, [])

    def make_info(path, meta, leaves, mode):
        created = meta.get(6, b"")
        if isinstance(created, bytes):
            created = created.decode("utf-8", "replace")
        kv = {}
        for item in meta.get(5, []):
            k, v = item.get(1, b""), item.get(2, b"")
            kv[k.decode("utf-8", "replace")
               if isinstance(k, bytes) else str(k)] = \
                v.decode("utf-8", "replace") \
                if isinstance(v, bytes) else str(v)
        taken, kv_fields, kv_data = set(), [], {}
        for k, v in kv.items():
            f = k if k.isidentifier() else \
                "".join(c if c.isalnum() or c == "_" else "_"
                        for c in k)
            if not f or f[0].isdigit():
                f = "x" + f
            base, n = f, 1
            while f in taken:
                n += 1
                f = f"{base}_{n}"
            taken.add(f)
            kv_fields.append(f)
            kv_data[f] = v
        fields = ["file", "mode", "version", "rows", "rowGroups",
                  "createdBy", "columns", "keyValues"]
        return StructArray(fields, [[{
            "file": path, "mode": mode,
            "version": num(meta.get(1, 0)),
            "rows": num(meta.get(3, 0)),
            "rowGroups": num(len(meta.get(4, []))),
            "createdBy": created,
            "columns": column_info(meta, leaves),
            "keyValues": StructArray(kv_fields, [[kv_data]])}]])

    def parquet(it, a):
        if len(a) < 2 or text_of(a[0]) is None or \
                text_of(a[0]).lower() not in ("write", "read",
                                              "info"):
            raise EvalError(
                f"{FNAME} حالت می‌خواهد: parquet('write', path, T)"
                " یا parquet('read', path) یا parquet('info', path)")
        mode = text_of(a[0]).lower()
        path = text_of(a[1])
        if path is None:
            raise EvalError(f"{FNAME}: نام فایل رشته است")
        if mode == "write":
            if len(a) < 3 or not isinstance(a[2], TableArray):
                raise EvalError(f"{FNAME}: write جدول می‌خواهد")
            opts = H["name_value"](
                FNAME, a[3:], ["Compression", "Dictionary",
                               "Metadata"])
            codec = (text_of(opts.get("Compression", "gzip"))
                     or "").lower()
            if codec not in ("none", "gzip"):
                raise EvalError(f"{FNAME}: Compression 'none' یا "
                                "'gzip' است")
            use_dict = True
            if "Dictionary" in opts:
                v = opts["Dictionary"]
                if type(v) is not np.ndarray or v.size != 1:
                    raise EvalError(f"{FNAME}: Dictionary منطقی "
                                    "است")
                use_dict = bool(v.item())
            metadata = {}
            if "Metadata" in opts:
                m = opts["Metadata"]
                if not isinstance(m, StructArray) or m.size != 1:
                    raise EvalError(f"{FNAME}: Metadata ساختار "
                                    "اسکالر رشته‌ای است")
                for f in m.fields:
                    t = text_of(m.data[0][0][f])
                    if t is None:
                        raise EvalError(f"{FNAME}: مقدار Metadata "
                                        "رشته است")
                    metadata[f] = t
            n = write_parquet(path, a[2], codec, use_dict,
                              metadata)
            _blob, meta = read_footer(path)
            info = make_info(path, meta, schema_leaves(meta), mode)
            return H["multi_out"](it, [num(n), info])

        blob, meta = read_footer(path)
        leaves = schema_leaves(meta)
        info = make_info(path, meta, leaves, mode)
        if mode == "info":
            return H["multi_out"](it, [info, info])
        # read: concatenate row groups column by column
        columns = [[] for _ in leaves]
        for rg in meta.get(4, []):
            for j, (chunk, leaf) in enumerate(
                    zip(rg.get(1, []), leaves)):
                columns[j].extend(read_column(
                    blob, chunk.get(3, {}), leaf))
        names, cols = [], []
        taken = set()
        for leaf, values in zip(leaves, columns):
            name = leaf["name"]
            if name in taken or not name.isidentifier():
                base = "".join(
                    c if c.isalnum() or c == "_" else "_"
                    for c in name) or "Var"
                if base[0].isdigit():
                    base = "x" + base
                name, k = base, 1
                while name in taken:
                    k += 1
                    name = f"{base}_{k}"
            taken.add(name)
            names.append(name)
            ptype = leaf["type"]
            if ptype == T_BOOLEAN:
                cols.append(np.array(
                    [[bool(v)] for v in values], dtype=bool))
            elif ptype in (T_INT32, T_INT64, T_FLOAT, T_DOUBLE):
                cols.append(np.array(
                    [[np.nan if v is None else float(v)]
                     for v in values], dtype=float))
            elif ptype in (T_BYTE_ARRAY, T_FLBA) and leaf["utf8"]:
                cols.append(StringArray(
                    [[None if v is None
                      else v.decode("utf-8", "replace")]
                     for v in values]))
            elif ptype in (T_BYTE_ARRAY, T_FLBA):
                cols.append(CellArray(
                    [[H["empty_array"]() if v is None else
                      np.array([list(v)], dtype=float)]
                     for v in values]))
            else:
                raise EvalError(
                    f"{FNAME}: نوع ستون {leaf['name']} "
                    f"({TYPE_NAMES.get(ptype)}) خوانده نمی‌شود")
        table = TableArray(names, cols)
        return H["multi_out"](it, [table, info])

    help_text = (
        "[T, info] = parquet('read', path) | [n, info] = "
        "parquet('write', path, T) | info = parquet('info', path)\n"
        "Parquet واقعی آپاچی با طرحوارهٔ تخت: فرادادهٔ Thrift "
        "compact، صفحهٔ دادهٔ نسخهٔ 1، کدگذاری PLAIN و "
        "RLE_DICTIONARY برای رشته‌ها، سطوح تعریف RLE برای null، "
        "نوع‌های BOOLEAN و INT64 و DOUBLE و BYTE_ARRAY با نوع "
        "منطقی UTF8، آمار ستون (کمینه و بیشینه و شمار null) و "
        "فشرده‌سازی gzip در نوشتن و uncompressed و gzip و snappy "
        "در خواندن. ستون عددی صحیح INT64 و اعشاری DOUBLE "
        "می‌شود، NaN و رشتهٔ گمشده null است و info نسخه و سطر و "
        "گروه‌سطر و ستون‌ها و فرادادهٔ کلید-مقدار را گزارش "
        "می‌کند. طرحوارهٔ تودرتو و صفحهٔ نسخهٔ 2 با خطای روشن "
        "رد می‌شود.\n"
        "مثال: T = table([1; 2], [\"a\"; \"b\"], 'VariableNames', "
        "{'id', 's'}); parquet('write', fullfile(tempdir, "
        "'taraz.parquet'), T); U = parquet('read', "
        "fullfile(tempdir, 'taraz.parquet'))")
    return {FNAME: (parquet, help_text, (-1, 2), "فایل و زمان")}
