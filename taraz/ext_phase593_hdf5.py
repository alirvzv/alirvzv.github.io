"""Phase 593: hdf5 -- hierarchical data file read/write.

A genuine HDF5 subset, byte-compatible with the reference library's
default (old-style) format: superblock version 0, version-1 object
headers, symbol-table groups (B-tree + local heap + SNOD),
contiguous datasets, fixed-point/float/string datatypes and
attributes.  Nested structs become groups, numeric matrices and
string arrays become datasets, tables and struct arrays are stored
as groups with a tarazClass attribute and reconstructed on read,
and a struct field named tarazAttrs carries attributes (a dataset with
attributes is a struct with tarazData and tarazAttrs fields).  Modes:
hdf5('write', path, S), hdf5('read', path [, '/group/name']),
hdf5('info', path).  New-style fractal-heap groups, chunked or
compressed datasets and compound/vlen types are refused with a
clear error rather than misread.
"""
import struct

UNDEF = 0xFFFFFFFFFFFFFFFF
MSG_DATASPACE = 0x0001
MSG_DATATYPE = 0x0003
MSG_FILL = 0x0005
MSG_LAYOUT = 0x0008
MSG_ATTRIBUTE = 0x000C
MSG_CONTINUATION = 0x0010
MSG_SYMTAB = 0x0011


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StringArray = H["StringArray"]
    TableArray = H["TableArray"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    FNAME = "hdf5"

    def num(x):
        return np.array([[float(x)]])

    def align8(n):
        return (n + 7) // 8 * 8

    # ---------------- value -> node tree ----------------
    # node: ('group', children dict, attrs dict, taraz_class)
    #       ('dataset', dims list, dtype, data, attrs, taraz_class)
    # dtype: ('f8',) ('u1',) ('str', size)
    def attrs_of(struct_value):
        d = struct_value.data[0][0]
        out = {}
        for f in struct_value.fields:
            v = d[f]
            t = text_of(v)
            if t is not None:
                out[f] = t
            elif type(v) is np.ndarray and v.size >= 1 \
                    and not np.iscomplexobj(v):
                out[f] = [float(x) for x in v.ravel()]
            else:
                raise EvalError(f"{FNAME}: ویژگی {f} رشته یا "
                                "بردار عددی است")
        return out

    def dataset_node(v, attrs=None):
        attrs = dict(attrs or {})
        if isinstance(v, str):
            return ("dataset", [], ("str", max(1, len(
                v.encode("utf-8")))), [v], attrs, None)
        if isinstance(v, StringArray):
            vals = [x if x is not None else ""
                    for x in v.flat_column_major()]
            # store row-major to match dims
            vals = [v.data[i][j] or "" for i in range(v.shape[0])
                    for j in range(v.shape[1])]
            size = max([1] + [len(x.encode("utf-8"))
                              for x in vals])
            dims = [v.shape[1]] if v.shape[0] == 1 and \
                v.shape[1] > 1 else list(v.shape)
            if v.size == 1:
                dims = []
            return ("dataset", dims, ("str", size), vals, attrs,
                    None)
        if type(v) is np.ndarray:
            if np.iscomplexobj(v):
                raise EvalError(f"{FNAME}: عدد مختلط در این "
                                "زیرمجموعهٔ HDF5 نوشته نمی‌شود")
            if v.ndim > 2:
                raise EvalError(f"{FNAME}: آرایهٔ چندبعدی نوشته "
                                "نمی‌شود؛ برش دوبعدی بده")
            if v.size == 0:
                return ("dataset", [0], ("f8",), [], attrs, None)
            if v.shape == (1, 1):
                dims = []
            elif v.shape[0] == 1:
                dims = [v.shape[1]]
            else:
                dims = list(v.shape)
            if v.dtype == bool:
                return ("dataset", dims, ("u1",),
                        [1 if x else 0 for x in v.ravel()],
                        attrs, "logical")
            return ("dataset", dims, ("f8",),
                    [float(x) for x in v.ravel()], attrs, None)
        raise EvalError(f"{FNAME}: مقدار از نوع "
                        f"{type(v).__name__} نوشته نمی‌شود")

    def to_node(v):
        if isinstance(v, StructArray):
            if v.size != 1:
                children = {}
                for i, d in enumerate(v.flat_column_major()):
                    children[f"item{i + 1:04d}"] = to_node(
                        StructArray(v.fields, [[d]]))
                return ("group", children, {}, "structarray")
            d = v.data[0][0]
            if set(v.fields) <= {"tarazData", "tarazAttrs"} \
                    and "tarazData" in v.fields:
                attrs = attrs_of(d["tarazAttrs"]) \
                    if "tarazAttrs" in v.fields else {}
                return dataset_node(d["tarazData"], attrs)
            children, attrs = {}, {}
            for f in v.fields:
                if f == "tarazAttrs":
                    attrs = attrs_of(d[f])
                else:
                    children[f] = to_node(d[f])
            return ("group", children, attrs, None)
        if isinstance(v, TableArray):
            children = {}
            for name, col in zip(v.names, v.cols):
                children[name] = dataset_node(col)
            return ("group", children,
                    {"tarazColumns": ",".join(v.names)}, "table")
        if isinstance(v, CellArray):
            raise EvalError(f"{FNAME}: سلول نوشته نمی‌شود؛ "
                            "ساختار یا جدول بده")
        return dataset_node(v)

    # ---------------- HDF5 messages ----------------
    def dataspace_msg(dims):
        body = bytes([1, len(dims), 0, 0, 0, 0, 0, 0])
        body += b"".join(struct.pack("<Q", d) for d in dims)
        return body

    def datatype_msg(dtype):
        if dtype[0] == "f8":
            # class 1 float, IEEE double properties
            return bytes([0x11, 0x20, 0x3F, 0x00]) + \
                struct.pack("<I", 8) + \
                struct.pack("<HHBBBBI", 0, 64, 52, 11, 0, 52,
                            1023) + b"\x00" * 4
        if dtype[0] == "u1":
            return bytes([0x10, 0x00, 0x00, 0x00]) + \
                struct.pack("<I", 1) + struct.pack("<HH", 0, 8)
        if dtype[0] == "str":
            return bytes([0x13, 0x00, 0x00, 0x00]) + \
                struct.pack("<I", dtype[1])
        raise EvalError(f"{FNAME}: نوع دادهٔ ناشناخته")

    def attribute_msg(name, value):
        name_b = name.encode("utf-8") + b"\x00"
        if isinstance(value, str):
            raw = value.encode("utf-8")
            dtype = ("str", max(1, len(raw) + 1))
            data = raw + b"\x00" * (dtype[1] - len(raw))
            dims = []
        else:
            dtype = ("f8",)
            dims = [] if len(value) == 1 else [len(value)]
            data = struct.pack(f"<{len(value)}d", *value)
        dt = datatype_msg(dtype)
        ds = dataspace_msg(dims)
        head = struct.pack("<BBHHH", 1, 0, len(name_b), len(dt),
                           len(ds))
        body = head + name_b.ljust(align8(len(name_b)), b"\x00") \
            + dt.ljust(align8(len(dt)), b"\x00") \
            + ds.ljust(align8(len(ds)), b"\x00") \
            + data.ljust(align8(len(data)), b"\x00")
        return body

    def message(mtype, body, flags=0):
        padded = body.ljust(align8(len(body)), b"\x00")
        return struct.pack("<HHB", mtype, len(padded), flags) \
            + b"\x00" * 3 + padded

    def node_messages(node, addrs):
        """addrs: dict with btree/heap/data addresses for this
        node.  Returns the object-header message bytes."""
        msgs = []
        if node[0] == "group":
            msgs.append(message(MSG_SYMTAB, struct.pack(
                "<QQ", addrs["btree"], addrs["heap"])))
            attrs = dict(node[2])
            if node[3]:
                attrs["tarazClass"] = node[3]
        else:
            _kind, dims, dtype, tarazData, attrs, tclass = node
            msgs.append(message(MSG_DATASPACE,
                                dataspace_msg(dims)))
            msgs.append(message(MSG_DATATYPE,
                                datatype_msg(dtype), flags=1))
            msgs.append(message(MSG_FILL,
                                bytes([2, 2, 2, 1, 0, 0, 0, 0]),
                                flags=1))
            size = data_size(node)
            msgs.append(message(MSG_LAYOUT, bytes([3, 1]) +
                                struct.pack("<QQ",
                                            addrs["data"], size)))
            attrs = dict(attrs)
            if tclass:
                attrs["tarazClass"] = tclass
        for name in sorted(attrs):
            msgs.append(message(MSG_ATTRIBUTE,
                                attribute_msg(name, attrs[name])))
        return b"".join(msgs), len(msgs)

    def data_size(node):
        _k, _dims, dtype, data, _a, _t = node
        if dtype[0] == "f8":
            return 8 * len(data)
        if dtype[0] == "u1":
            return len(data)
        return dtype[1] * len(data)

    def data_bytes(node):
        _k, _dims, dtype, data, _a, _t = node
        if dtype[0] == "f8":
            return struct.pack(f"<{len(data)}d", *data)
        if dtype[0] == "u1":
            return bytes(data)
        out = bytearray()
        for s in data:
            raw = s.encode("utf-8")[:dtype[1]]
            out += raw.ljust(dtype[1], b"\x00")
        return bytes(out)

    def heap_segment(names):
        """Local heap data segment: 8 zero bytes, names at aligned
        offsets, then a free block.  Returns (segment, offsets)."""
        seg = bytearray(8)
        offsets = {}
        for name in names:
            offsets[name] = len(seg)
            raw = name.encode("utf-8") + b"\x00"
            seg += raw.ljust(align8(len(raw)), b"\x00")
        free_head = len(seg)
        seg += struct.pack("<QQ", 1, 16)
        return bytes(seg), offsets, free_head

    def write_file(path, root):
        # Assign addresses depth-first.
        order = []

        def collect(node):
            order.append(node)
            if node[0] == "group":
                for child in node[1].values():
                    collect(child)
        collect(root)
        addrs = {}
        pos = 96  # superblock
        for node in order:
            a = {}
            # object header size needs message sizes only
            dummy = {"btree": 0, "heap": 0, "data": 0}
            body, _n = node_messages(node, dummy)
            a["oh"] = pos
            pos += 16 + len(body)
            pos = align8(pos)
            if node[0] == "group":
                if len(node[1]) > 256:
                    raise EvalError(
                        f"{FNAME}: گروه بیش از 256 فرزند در این "
                        "زیرمجموعه نوشته نمی‌شود")
                a["btree"] = pos
                # B-tree node size for internal K=16:
                # 24 + (4*16+1)*8 = 544, as the reference
                # library allocates it
                pos += 544
                seg, offsets, free_head = heap_segment(
                    sorted(node[1]))
                a["heap"] = pos
                pos += 32
                a["segment"] = pos
                a["seg_bytes"] = seg
                a["offsets"] = offsets
                a["free_head"] = free_head
                pos += len(seg)
                pos = align8(pos)
                a["snod"] = pos
                a["snod_chunks"] = max(
                    1, (len(node[1]) + 7) // 8)
                # each SNOD holds up to 2*leafK = 8 symbols
                pos += a["snod_chunks"] * (8 + 40 * 8)
                pos = align8(pos)
            else:
                a["data"] = pos
                pos += align8(data_size(node))
            addrs[id(node)] = a
        eof = pos
        blob = bytearray(eof)
        # superblock v0
        root_a = addrs[id(root)]
        sb = bytearray()
        sb += b"\x89HDF\r\n\x1a\n"
        sb += bytes([0, 0, 0, 0, 0, 8, 8, 0])
        sb += struct.pack("<HHI", 4, 16, 0)
        sb += struct.pack("<QQQQ", 0, UNDEF, eof, UNDEF)
        sb += struct.pack("<QQII", 0, root_a["oh"], 1, 0)
        sb += struct.pack("<QQ", root_a.get("btree", UNDEF),
                          root_a.get("heap", UNDEF))
        assert len(sb) == 96, len(sb)
        blob[:96] = sb
        for node in order:
            a = addrs[id(node)]
            body, nmsg = node_messages(node, a)
            oh = bytes([1, 0]) + struct.pack("<HII", nmsg, 1,
                                             len(body)) \
                + b"\x00" * 4 + body
            blob[a["oh"]:a["oh"] + len(oh)] = oh
            if node[0] == "group":
                children = [(k, node[1][k])
                            for k in sorted(node[1])]
                chunks = [children[i:i + 8] for i in
                          range(0, len(children), 8)] or [[]]
                # B-tree v1, type 0, level 0, one child per SNOD
                bt = bytearray(544)
                bt[:4] = b"TREE"
                bt[4] = 0
                bt[5] = 0
                struct.pack_into("<H", bt, 6, len(chunks))
                struct.pack_into("<QQ", bt, 8, UNDEF, UNDEF)
                pos_bt = 24
                struct.pack_into("<Q", bt, pos_bt, 0)
                pos_bt += 8
                for ci, chunk in enumerate(chunks):
                    struct.pack_into(
                        "<Q", bt, pos_bt,
                        a["snod"] + ci * (8 + 40 * 8))
                    pos_bt += 8
                    last_off = a["offsets"][chunk[-1][0]] \
                        if chunk else 0
                    struct.pack_into("<Q", bt, pos_bt, last_off)
                    pos_bt += 8
                blob[a["btree"]:a["btree"] + 544] = bt
                heap = b"HEAP" + b"\x00" * 4 + struct.pack(
                    "<QQQ", len(a["seg_bytes"]), a["free_head"],
                    a["segment"])
                blob[a["heap"]:a["heap"] + 32] = heap
                blob[a["segment"]:a["segment"]
                     + len(a["seg_bytes"])] = a["seg_bytes"]
                for ci, chunk in enumerate(chunks):
                    snod = bytearray()
                    snod += b"SNOD" + bytes([1, 0]) + struct.pack(
                        "<H", len(chunk))
                    for name, child in chunk:
                        ca = addrs[id(child)]
                        cache = 1 if child[0] == "group" else 0
                        snod += struct.pack(
                            "<QQII", a["offsets"][name], ca["oh"],
                            cache, 0)
                        if child[0] == "group":
                            snod += struct.pack(
                                "<QQ", ca["btree"], ca["heap"])
                        else:
                            snod += b"\x00" * 16
                    at = a["snod"] + ci * (8 + 40 * 8)
                    blob[at:at + len(snod)] = snod
            else:
                raw = data_bytes(node)
                blob[a["data"]:a["data"] + len(raw)] = raw
        try:
            with open(path, "wb") as fh:
                fh.write(blob)
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل نوشته نشد: {path} "
                            f"({e.strerror or e})") from None
        return len(blob)

    # ---------------- reading ----------------
    class Reader:
        def __init__(self, blob):
            self.blob = blob

        def u64(self, o):
            return struct.unpack_from("<Q", self.blob, o)[0]

        def object_header(self, addr):
            blob = self.blob
            if addr + 16 > len(blob):
                raise EvalError(f"{FNAME}: سربرگ شیء بیرون از "
                                "فایل است")
            if blob[addr:addr + 4] == b"OHDR":
                raise EvalError(f"{FNAME}: سربرگ شیء نسخهٔ 2 "
                                "(قالب تازه) پشتیبانی نمی‌شود")
            if blob[addr] != 1:
                raise EvalError(f"{FNAME}: نسخهٔ سربرگ شیء "
                                f"{blob[addr]} پشتیبانی نمی‌شود")
            nmsg = struct.unpack_from("<H", blob, addr + 2)[0]
            hsize = struct.unpack_from("<I", blob, addr + 8)[0]
            msgs = []
            self._messages(addr + 16, addr + 16 + hsize, msgs)
            return msgs

        def _messages(self, pos, end, msgs):
            blob = self.blob
            while pos + 8 <= end:
                mtype, size, flags = struct.unpack_from(
                    "<HHB", blob, pos)
                body = blob[pos + 8:pos + 8 + size]
                if mtype == MSG_CONTINUATION and size >= 16:
                    off, length = struct.unpack_from("<QQ", body)
                    self._messages(off, off + length, msgs)
                elif mtype != 0:
                    msgs.append((mtype, body))
                pos += 8 + align8(size)

        def group_children(self, btree_addr, heap_addr):
            blob = self.blob
            if blob[heap_addr:heap_addr + 4] != b"HEAP":
                raise EvalError(f"{FNAME}: heap محلی گروه نیست؛ "
                                "گروه تازه (fractal heap) "
                                "پشتیبانی نمی‌شود")
            seg_addr = self.u64(heap_addr + 24)
            children = []
            self._btree(btree_addr, seg_addr, children)
            return children

        def _btree(self, addr, seg_addr, children):
            blob = self.blob
            if blob[addr:addr + 4] != b"TREE":
                raise EvalError(f"{FNAME}: B-tree گروه خراب است")
            node_type, level = blob[addr + 4], blob[addr + 5]
            entries = struct.unpack_from("<H", blob, addr + 6)[0]
            if node_type != 0:
                raise EvalError(f"{FNAME}: B-tree نوع {node_type} "
                                "پشتیبانی نمی‌شود")
            pos = addr + 24
            for _ in range(entries):
                pos += 8  # key
                child = self.u64(pos)
                pos += 8
                if level == 0:
                    self._snod(child, seg_addr, children)
                else:
                    self._btree(child, seg_addr, children)

        def _snod(self, addr, seg_addr, children):
            blob = self.blob
            if blob[addr:addr + 4] != b"SNOD":
                raise EvalError(f"{FNAME}: گرهٔ نماد گروه خراب "
                                "است")
            count = struct.unpack_from("<H", blob, addr + 6)[0]
            for i in range(count):
                o = addr + 8 + i * 40
                name_off, oh_addr = self.u64(o), self.u64(o + 8)
                start = seg_addr + name_off
                end = blob.index(b"\x00", start)
                name = blob[start:end].decode("utf-8", "replace")
                children.append((name, oh_addr))

    def parsetarazDataspace(body):
        version, ndims, flags = body[0], body[1], body[2]
        if version not in (1, 2):
            raise EvalError(f"{FNAME}: نسخهٔ dataspace {version} "
                            "پشتیبانی نمی‌شود")
        pos = 8 if version == 1 else 4
        dims = [struct.unpack_from("<Q", body, pos + 8 * i)[0]
                for i in range(ndims)]
        return dims

    def parsetarazDatatype(body):
        cls = body[0] & 0x0F
        size = struct.unpack_from("<I", body, 4)[0]
        if cls == 0:  # fixed point
            signed = bool(body[1] & 0x08)
            return ("int", size, signed)
        if cls == 1:
            return ("float", size)
        if cls == 3:
            return ("str", size)
        if cls == 8:  # enum: base type follows properties
            raise EvalError(f"{FNAME}: نوع enum خوانده نمی‌شود")
        raise EvalError(f"{FNAME}: ردهٔ نوع دادهٔ {cls} خوانده "
                        "نمی‌شود (مرکب و vlen پشتیبانی نمی‌شود)")

    def parse_attribute(body):
        _ver, _res, name_size, dt_size, ds_size = \
            struct.unpack_from("<BBHHH", body)
        pos = 8
        name = body[pos:pos + name_size].rstrip(b"\x00") \
            .decode("utf-8", "replace")
        pos += align8(name_size)
        dtype = parsetarazDatatype(body[pos:pos + dt_size])
        pos += align8(dt_size)
        dims = parsetarazDataspace(body[pos:pos + ds_size])
        pos += align8(ds_size)
        count = 1
        for d in dims:
            count *= d
        value = decodetarazData(dtype, body[pos:], count)
        return name, value, dims

    def decodetarazData(dtype, raw, count):
        if dtype[0] == "float":
            fmt = "f" if dtype[1] == 4 else "d"
            return list(struct.unpack_from(f"<{count}{fmt}", raw))
        if dtype[0] == "int":
            fmt = {1: "b", 2: "h", 4: "i", 8: "q"}[dtype[1]]
            if not dtype[2]:
                fmt = fmt.upper()
            return list(struct.unpack_from(f"<{count}{fmt}", raw))
        if dtype[0] == "str":
            size = dtype[1]
            return [raw[i * size:(i + 1) * size]
                    .split(b"\x00")[0].decode("utf-8", "replace")
                    for i in range(count)]
        raise EvalError(f"{FNAME}: نوع داده خوانده نمی‌شود")

    def read_node(reader, oh_addr, path, entries):
        msgs = reader.object_header(oh_addr)
        attrs = {}
        symtab = None
        dataspace = datatype = layout = None
        for mtype, body in msgs:
            if mtype == MSG_SYMTAB:
                symtab = struct.unpack_from("<QQ", body)
            elif mtype == MSG_DATASPACE:
                dataspace = parsetarazDataspace(body)
            elif mtype == MSG_DATATYPE:
                datatype = parsetarazDatatype(body)
            elif mtype == MSG_LAYOUT:
                layout = body
            elif mtype == MSG_ATTRIBUTE:
                name, value, dims = parse_attribute(body)
                attrs[name] = (value, dims)
        tclass = None
        if "tarazClass" in attrs:
            tclass = attrs.pop("tarazClass")[0][0]
        if symtab is not None:
            btree, heap = symtab
            children = reader.group_children(btree, heap)
            entries.append((path or "/", "group", "", tclass
                            or "group", len(attrs)))
            values = {}
            order = []
            for name, child_oh in children:
                order.append(name)
                values[name] = read_node(
                    reader, child_oh,
                    path + "/" + name, entries)
            if tclass == "table":
                if "tarazColumns" in attrs:
                    order = attrs.pop("tarazColumns")[0][0] \
                        .split(",")
                cols = []
                for name in order:
                    v = values[name]
                    if type(v) is np.ndarray:
                        if v.ndim == 1 or v.shape[0] == 1:
                            v = v.reshape(-1, 1)
                        cols.append(v)
                    elif isinstance(v, StringArray):
                        if v.shape[0] == 1 and v.shape[1] > 1:
                            v = StringArray([[x] for x
                                             in v.data[0]])
                        cols.append(v)
                    elif isinstance(v, str):
                        cols.append(StringArray([[v]]))
                    else:
                        raise EvalError(f"{FNAME}: ستون جدول "
                                        f"{name} بازیابی نشد")
                return TableArray(order, cols)
            if tclass == "structarray":
                items = [values[n] for n in order]
                if items and all(isinstance(x, StructArray)
                                 and x.size == 1 for x in items):
                    fields = items[0].fields
                    return StructArray(fields, [[
                        x.data[0][0] for x in items]])
                return CellArray([items])
            fields, data = [], {}
            taken = set()
            for name in order:
                f = name if name.isidentifier() else \
                    "".join(c if c.isalnum() or c == "_" else "_"
                            for c in name)
                if not f or f[0].isdigit():
                    f = "x" + f
                base, k = f, 1
                while f in taken:
                    k += 1
                    f = f"{base}_{k}"
                taken.add(f)
                fields.append(f)
                data[f] = values[name]
            if attrs:
                afields = list(attrs)
                adata = {k: attr_value(attrs[k]) for k in afields}
                fields.append("tarazAttrs")
                data["tarazAttrs"] = StructArray(afields, [[adata]])
            return StructArray(fields, [[data]])
        if dataspace is None or datatype is None \
                or layout is None:
            raise EvalError(f"{FNAME}: شیء {path or '/'} نه گروه "
                            "است نه مجموعه‌دادهٔ کامل")
        dims = dataspace
        count = 1
        for d in dims:
            count *= d
        version, layout_class = layout[0], layout[1]
        if version == 3 and layout_class == 1:
            addr, size = struct.unpack_from("<QQ", layout, 2)
            raw = reader.blob[addr:addr + size]
        elif version == 3 and layout_class == 0:
            raw = layout[2:]
        elif layout_class == 2:
            raise EvalError(f"{FNAME}: مجموعه‌دادهٔ chunked یا "
                            "فشرده خوانده نمی‌شود")
        else:
            raise EvalError(f"{FNAME}: چیدمان داده نسخهٔ "
                            f"{version} ردهٔ {layout_class} "
                            "خوانده نمی‌شود")
        values = decodetarazData(datatype, raw, count)
        shape = "x".join(str(d) for d in dims) or "scalar"
        entries.append((path or "/", "dataset", shape,
                        tclass or datatype[0], len(attrs)))
        if datatype[0] == "str":
            if not dims:
                value = values[0] if values else ""
            elif len(dims) == 1:
                value = StringArray([values])
            else:
                rows = [values[i * dims[1]:(i + 1) * dims[1]]
                        for i in range(dims[0])]
                value = StringArray(rows)
        else:
            arr = np.array(values, dtype=float)
            if tclass == "logical":
                arr = arr.astype(bool)
            if not dims:
                value = arr.reshape(1, 1)
            elif len(dims) == 1:
                value = arr.reshape(1, -1)
            elif len(dims) == 2:
                value = arr.reshape(dims)
            else:
                value = arr.reshape(dims)
        if attrs:
            afields = list(attrs)
            adata = {k: attr_value(attrs[k]) for k in afields}
            return StructArray(
                ["tarazData", "tarazAttrs"],
                [[{"tarazData": value,
                   "tarazAttrs": StructArray(afields, [[adata]])}]])
        return value

    def attr_value(pair):
        value, dims = pair
        if value and isinstance(value[0], str):
            return value[0] if len(value) == 1 else \
                StringArray([value])
        arr = np.array(value, dtype=float)
        return arr.reshape(1, -1) if dims else arr.reshape(1, 1)

    def open_reader(path):
        try:
            with open(path, "rb") as fh:
                blob = fh.read()
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل خوانده نشد: {path} "
                            f"({e.strerror or e})") from None
        if len(blob) < 96 or blob[:8] != b"\x89HDF\r\n\x1a\n":
            raise EvalError(f"{FNAME}: {path} فایل HDF5 نیست")
        version = blob[8]
        if version not in (0, 1):
            raise EvalError(f"{FNAME}: ابربلوک نسخهٔ {version} "
                            "پشتیبانی نمی‌شود")
        reader = Reader(blob)
        # root symbol table entry follows the superblock header;
        # v0 and v1 share this layout for 8-byte offsets
        root_oh = reader.u64(64)
        return reader, root_oh

    def make_info(path, mode, entries, byte_count):
        rows = [{"path": p, "type": t, "shape": s, "class": c,
                 "attributes": num(n)}
                for p, t, s, c, n in entries]
        fields = ["path", "type", "shape", "class", "attributes"]
        entry_struct = StructArray(fields, [rows]) if rows else \
            StructArray(fields, [])
        info_fields = ["file", "mode", "bytes", "entries",
                       "datasets", "groups"]
        return StructArray(info_fields, [[{
            "file": path, "mode": mode, "bytes": num(byte_count),
            "entries": entry_struct,
            "datasets": num(sum(1 for e in entries
                                if e[1] == "dataset")),
            "groups": num(sum(1 for e in entries
                              if e[1] == "group"))}]])

    def hdf5(it, a):
        if len(a) < 2 or text_of(a[0]) is None or \
                text_of(a[0]).lower() not in ("write", "read",
                                              "info"):
            raise EvalError(
                f"{FNAME} حالت می‌خواهد: hdf5('write', path, S) یا "
                "hdf5('read', path) یا hdf5('info', path)")
        mode = text_of(a[0]).lower()
        path = text_of(a[1])
        if path is None:
            raise EvalError(f"{FNAME}: نام فایل رشته است")
        if mode == "write":
            if len(a) < 3:
                raise EvalError(f"{FNAME}: write مقدار می‌خواهد")
            root = to_node(a[2])
            if root[0] != "group":
                root = ("group", {"value": root}, {}, None)
            n = write_file(path, root)
            reader, root_oh = open_reader(path)
            entries = []
            read_node(reader, root_oh, "", entries)
            info = make_info(path, mode, entries, n)
            return H["multi_out"](it, [num(n), info])
        reader, root_oh = open_reader(path)
        entries = []
        value = read_node(reader, root_oh, "", entries)
        info = make_info(path, mode, entries, len(reader.blob))
        if mode == "info":
            return H["multi_out"](it, [info, info])
        if len(a) >= 3:
            want = text_of(a[2])
            if want is None or not want.startswith("/"):
                raise EvalError(f"{FNAME}: مسیر شیء با / آغاز "
                                "می‌شود، مثل '/grp/mat'")
            cur = value
            for part in [p for p in want.split("/") if p]:
                if isinstance(cur, StructArray) and cur.size == 1 \
                        and part in cur.fields:
                    cur = cur.data[0][0][part]
                elif isinstance(cur, TableArray) \
                        and part in cur.names:
                    cur = cur.cols[cur.names.index(part)]
                else:
                    raise EvalError(f"{FNAME}: مسیر {want} در "
                                    "فایل نیست")
            value = cur
        return H["multi_out"](it, [value, info])

    help_text = (
        "[S, info] = hdf5('read', path) | [n, info] = "
        "hdf5('write', path, S) | info = hdf5('info', path)\n"
        "HDF5 واقعی با قالب پیش‌فرض کتابخانهٔ مرجع: ابربلوک "
        "نسخهٔ 0، سربرگ شیء نسخهٔ 1، گروه جدول نماد (B-tree و "
        "heap محلی و SNOD)، مجموعه‌دادهٔ پیوسته و ویژگی‌ها. "
        "ساختار تودرتو گروه، ماتریس عددی و آرایهٔ رشته‌ای "
        "مجموعه‌داده و جدول و struct array گروه با ویژگی "
        "tarazClass می‌شود که در خواندن بازسازی می‌شود؛ فیلد "
        "tarazAttrs ویژگی‌های گروه است و مجموعه‌دادهٔ دارای ویژگی "
        "ساختار tarazData و tarazAttrs برمی‌گردد. خواندن مسیر دلخواه با "
        "hdf5('read', path, '/grp/mat') و فهرست همهٔ اشیا در "
        "info.entries است. گروه fractal-heap و دادهٔ chunked یا "
        "فشرده و نوع مرکب با خطای روشن رد می‌شود.\n"
        "مثال: S = struct('grp', struct('mat', [1 2; 3 4])); "
        "hdf5('write', fullfile(tempdir, 'taraz.h5'), S); "
        "T = hdf5('read', fullfile(tempdir, 'taraz.h5'))")
    return {FNAME: (hdf5, help_text, (-1, 2), "فایل و زمان")}
