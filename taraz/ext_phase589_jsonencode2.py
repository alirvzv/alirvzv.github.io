"""Phase 589: jsonencode2 -- complete JSON encode/decode.

Stronger than the core jsonencode/jsondecode pair: pretty printing
with a chosen indent, sorted keys, ASCII escaping, explicit NaN/Inf
policy (null, string, or error), complex numbers as a tagged object
that decodes back to complex, tables as record arrays, ND arrays,
NDJSON encode/decode, strict decoding (duplicate keys and the
non-standard NaN/Infinity literals are caught, big integers beyond
2^53 are reported or kept as text), and a validate mode.  Every
call also returns an info struct (bytes, depth, node count, renamed
keys), so conversions are never silent.
"""
import datetime as _dt
import json
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StringArray = H["StringArray"]
    TableArray = H["TableArray"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    FNAME = "jsonencode2"
    OPTS = ["Pretty", "Indent", "SortKeys", "EnsureAscii",
            "NaNPolicy", "ComplexPolicy", "DuplicateKeys",
            "BigInt"]
    _MAX_SAFE = 2 ** 53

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
        return when.strftime("%Y-%m-%dT%H:%M:%S")

    class Encoder:
        def __init__(self, nan_policy, complex_policy):
            self.nan_policy = nan_policy
            self.complex_policy = complex_policy
            self.nodes = 0

        def scalar(self, x):
            self.nodes += 1
            if isinstance(x, bool):
                return x
            if isinstance(x, complex):
                if self.complex_policy == "error":
                    raise EvalError(f"{FNAME}: عدد مختلط با "
                                    "ComplexPolicy 'error' "
                                    "نوشته نمی‌شود")
                return {"__complex__": [self.scalar(x.real),
                                        self.scalar(x.imag)]}
            x = float(x)
            if x != x or x in (float("inf"), float("-inf")):
                if self.nan_policy == "error":
                    raise EvalError(f"{FNAME}: NaN و Inf در JSON "
                                    "نیست و NaNPolicy 'error' "
                                    "است")
                if self.nan_policy == "string":
                    return "NaN" if x != x else \
                        ("Inf" if x > 0 else "-Inf")
                return None
            return x

        def encode(self, v):
            kind = type(v).__name__
            if isinstance(v, str):
                self.nodes += 1
                return v
            if isinstance(v, (np.floating, np.integer, np.bool_,
                              np.complexfloating)):
                return self.scalar(v.item())
            if type(v) is np.ndarray:
                if v.size == 0:
                    self.nodes += 1
                    return []
                if v.size == 1 and v.ndim <= 2:
                    return self.scalar(v.item())
                if v.ndim == 1 or (v.ndim == 2
                                   and v.shape[0] == 1):
                    return [self.scalar(x) for x in v.ravel()]
                # nested lists, first dimension outermost
                return [self.encode(v[i]) for i in range(v.shape[0])]
            if isinstance(v, StringArray):
                if v.size == 1:
                    self.nodes += 1
                    return v.data[0][0]
                if v.shape[0] == 1:
                    self.nodes += len(v.data[0])
                    return list(v.data[0])
                self.nodes += v.size
                return [list(row) for row in v.data]
            if isinstance(v, StructArray):
                def one(d):
                    self.nodes += 1
                    return {f: self.encode(d[f]) for f in v.fields}
                if v.size == 1:
                    return one(v.data[0][0])
                if v.shape[0] == 1:
                    return [one(d) for d in v.data[0]]
                return [[one(d) for d in row] for row in v.data]
            if isinstance(v, CellArray):
                if v.size == 0:
                    self.nodes += 1
                    return []
                if v.shape[0] == 1:
                    return [self.encode(x) for x in v.data[0]]
                return [[self.encode(x) for x in row]
                        for row in v.data]
            if isinstance(v, TableArray):
                records = []
                for i in range(v.height):
                    rec = {}
                    for name, col in zip(v.names, v.cols):
                        rec[name] = self._table_cell(col, i, name)
                    records.append(rec)
                return records
            if kind == "DateTimeArray":
                texts = [[datenum_text(x) for x in row]
                         for row in v.data]
                self.nodes += v.size
                return texts[0][0] if v.size == 1 else texts
            if kind == "CategoricalArray":
                self.nodes += v.size
                return v.data[0][0] if v.size == 1 else \
                    [list(row) for row in v.data]
            if kind == "DurationArray":
                vals = [[None if x != x else float(x)
                         for x in row] for row in v.data]
                self.nodes += v.size
                return vals[0][0] if v.size == 1 else vals
            raise EvalError(f"{FNAME}: مقدار از نوع {kind} JSON "
                            "نمی‌شود")

        def _table_cell(self, col, i, name):
            kind = type(col).__name__
            if type(col) is np.ndarray:
                if col.shape[1] == 1:
                    return self.scalar(col[i, 0])
                return [self.scalar(x) for x in col[i]]
            if isinstance(col, StringArray):
                self.nodes += 1
                return col.data[i][0]
            if isinstance(col, CellArray):
                return self.encode(col.data[i][0])
            if kind == "DateTimeArray":
                self.nodes += 1
                return datenum_text(col.data[i][0])
            if kind == "CategoricalArray":
                self.nodes += 1
                return col.data[i][0]
            raise EvalError(f"{FNAME}: ستون {name} از نوع {kind} "
                            "JSON نمی‌شود")

    def depth_of(v, d=0):
        if isinstance(v, dict):
            return max([d + 1] + [depth_of(x, d + 1)
                                  for x in v.values()])
        if isinstance(v, list):
            return max([d + 1] + [depth_of(x, d + 1) for x in v])
        return d

    def valid_field(key, taken, renamed):
        name = re.sub(r"[^A-Za-z0-9_]", "_", str(key))
        if not name or not name[0].isalpha():
            name = "x" + name
        name = name[:63]
        base, k = name, 1
        while name in taken:
            k += 1
            name = f"{base}_{k}"
        if name != key:
            renamed.append(f"{key} -> {name}")
        taken.add(name)
        return name

    class Decoder:
        def __init__(self, dup_policy, bigint_policy):
            self.dup_policy = dup_policy
            self.bigint_policy = bigint_policy
            self.renamed = []
            self.bigints = 0
            self.nodes = 0

        def pairs(self, pairs):
            out = {}
            for k, v in pairs:
                if k in out and self.dup_policy == "error":
                    raise EvalError(f"{FNAME}: کلید تکراری {k!r} "
                                    "در شیء JSON")
                out[k] = v
            return out

        def parse_int(self, text):
            v = int(text)
            if abs(v) > _MAX_SAFE:
                self.bigints += 1
                if self.bigint_policy == "string":
                    return ("__bigint__", text)
                if self.bigint_policy == "error":
                    raise EvalError(
                        f"{FNAME}: عدد صحیح {text} از 2^53 "
                        "بزرگ‌تر است و در double دقیق نمی‌ماند")
            return v

        def convert(self, v):
            self.nodes += 1
            if v is None:
                return H["empty_array"]()
            if isinstance(v, bool):
                return H["logical_scalar"](v)
            if isinstance(v, tuple) and v and v[0] == "__bigint__":
                return v[1]
            if isinstance(v, (int, float)):
                return num(v)
            if isinstance(v, str):
                return v
            if isinstance(v, dict):
                if set(v) == {"__complex__"} and isinstance(
                        v["__complex__"], list) \
                        and len(v["__complex__"]) == 2:
                    re_, im_ = v["__complex__"]
                    return np.array([[complex(re_, im_)]])
                taken, fields, data = set(), [], {}
                for k, val in v.items():
                    f = valid_field(k, taken, self.renamed)
                    fields.append(f)
                    data[f] = self.convert(val)
                return StructArray(fields, [[data]])
            if isinstance(v, list):
                if not v:
                    return H["empty_array"]()
                if all(isinstance(x, (int, float))
                       and not isinstance(x, bool) or x is None
                       for x in v):
                    return np.array(
                        [[np.nan if x is None else float(x)
                          for x in v]])
                if all(isinstance(x, bool) for x in v):
                    return np.array([v], dtype=bool)
                if all(isinstance(x, list) for x in v) and all(
                        all(isinstance(y, (int, float))
                            and not isinstance(y, bool) or y is None
                            for y in x) for x in v) and len(
                        {len(x) for x in v}) == 1:
                    return np.array(
                        [[np.nan if y is None else float(y)
                          for y in x] for x in v])
                if all(isinstance(x, dict) for x in v) and len(
                        {tuple(x) for x in v}) == 1 \
                        and "__complex__" not in v[0]:
                    taken, fields = set(), []
                    for k in v[0]:
                        fields.append(valid_field(
                            k, taken, self.renamed))
                    rows = [{f: self.convert(d[k])
                             for f, k in zip(fields, d)}
                            for d in v]
                    return StructArray(fields, [rows])
                return CellArray([[self.convert(x) for x in v]])
            raise EvalError(f"{FNAME}: مقدار JSON ناشناخته")

    def parse_json(text, dup_policy, bigint_policy):
        dec = Decoder(dup_policy, bigint_policy)

        def bad_constant(c):
            raise EvalError(f"{FNAME}: ثابت {c} در JSON استاندارد "
                            "نیست")

        try:
            value = json.loads(
                text, object_pairs_hook=dec.pairs,
                parse_int=dec.parse_int,
                parse_constant=bad_constant)
        except EvalError:
            raise
        except json.JSONDecodeError as e:
            raise EvalError(f"{FNAME}: JSON نامعتبر است ({e.msg} "
                            f"در نویسهٔ {e.pos})") from None
        return value, dec

    def make_info(mode, byte_count, depth, nodes, renamed,
                  bigints=0):
        fields = ["mode", "bytes", "depth", "nodes",
                  "renamedKeys", "bigInts"]
        return StructArray(fields, [[{
            "mode": mode, "bytes": num(byte_count),
            "depth": num(depth), "nodes": num(nodes),
            "renamedKeys": CellArray([list(renamed)]),
            "bigInts": num(bigints)}]])

    def jsonencode2(it, a):
        if not a:
            raise EvalError(f"{FNAME} یک ورودی می‌خواهد: "
                            "jsonencode2(struct('a', 1))")
        mode = text_of(a[0])
        if mode is not None and mode.lower() in (
                "decode", "validate", "ndjson", "ndjsondecode",
                "encode") and len(a) >= 2:
            mode = mode.lower()
            rest = a[2:]
            value = a[1]
        else:
            mode, value, rest = "encode", a[0], a[1:]
        opts = H["name_value"](FNAME, rest, OPTS)

        nan_policy = (text_of(opts.get("NaNPolicy", "null"))
                      or "").lower()
        if nan_policy not in ("null", "string", "error"):
            raise EvalError(f"{FNAME}: NaNPolicy یکی از 'null' و "
                            "'string' و 'error' است")
        cplx_policy = (text_of(opts.get("ComplexPolicy", "object"))
                       or "").lower()
        if cplx_policy not in ("object", "error"):
            raise EvalError(f"{FNAME}: ComplexPolicy 'object' یا "
                            "'error' است")
        dup_policy = (text_of(opts.get("DuplicateKeys", "error"))
                      or "").lower()
        if dup_policy not in ("error", "last"):
            raise EvalError(f"{FNAME}: DuplicateKeys 'error' یا "
                            "'last' است")
        bigint_policy = (text_of(opts.get("BigInt", "double"))
                         or "").lower()
        if bigint_policy not in ("double", "string", "error"):
            raise EvalError(f"{FNAME}: BigInt یکی از 'double' و "
                            "'string' و 'error' است")

        if mode in ("decode", "validate", "ndjsondecode"):
            text = text_of(value)
            if text is None:
                raise EvalError(f"{FNAME}: حالت {mode} متن JSON "
                                "می‌خواهد")
            if mode == "ndjsondecode":
                lines = [ln for ln in text.splitlines()
                         if ln.strip()]
                values, renamed, bigints, nodes = [], [], 0, 0
                for ln in lines:
                    raw, dec = parse_json(ln, dup_policy,
                                          bigint_policy)
                    values.append(dec.convert(raw))
                    renamed += dec.renamed
                    bigints += dec.bigints
                    nodes += dec.nodes
                if values and all(
                        isinstance(v, StructArray) and v.size == 1
                        for v in values) and len(
                        {tuple(v.fields) for v in values}) == 1:
                    out = StructArray(
                        values[0].fields,
                        [[v.data[0][0] for v in values]])
                else:
                    out = CellArray([values]) if values else \
                        H["empty_array"]()
                info = make_info(mode, len(text.encode()),
                                 1, nodes, renamed, bigints)
                return H["multi_out"](it, [out, info])
            raw, dec = parse_json(text, dup_policy, bigint_policy)
            if mode == "validate":
                info = make_info(mode, len(text.encode()),
                                 depth_of(raw), 0, [], dec.bigints)
                return H["multi_out"](
                    it, [H["logical_scalar"](True), info])
            out = dec.convert(raw)
            info = make_info(mode, len(text.encode()),
                             depth_of(raw), dec.nodes,
                             dec.renamed, dec.bigints)
            return H["multi_out"](it, [out, info])

        # encode / ndjson
        enc = Encoder(nan_policy, cplx_policy)
        pretty = as_bool(opts["Pretty"], "Pretty") \
            if "Pretty" in opts else False
        indent = 2
        if "Indent" in opts:
            try:
                indent = int(H["scalar"](opts["Indent"]))
            except EvalError:
                raise EvalError(f"{FNAME}: Indent عدد اسکالر "
                                "است") from None
            if not 0 <= indent <= 8:
                raise EvalError(f"{FNAME}: Indent میان 0 و 8 است")
            pretty = True
        sort_keys = as_bool(opts["SortKeys"], "SortKeys") \
            if "SortKeys" in opts else False
        ensure_ascii = as_bool(opts["EnsureAscii"], "EnsureAscii") \
            if "EnsureAscii" in opts else False
        if mode == "ndjson":
            if isinstance(value, StructArray) and value.size > 1:
                items = [StructArray(value.fields, [[d]])
                         for d in value.flat_column_major()]
            elif isinstance(value, CellArray):
                items = value.flat_column_major()
            elif isinstance(value, TableArray):
                items = None
                records = enc.encode(value)
                text = "".join(
                    json.dumps(r, ensure_ascii=ensure_ascii,
                               sort_keys=sort_keys) + "\n"
                    for r in records)
                info = make_info(mode, len(text.encode()), 2,
                                 enc.nodes, [])
                return H["multi_out"](it, [text, info])
            else:
                raise EvalError(f"{FNAME}: ndjson آرایهٔ ساختار یا "
                                "سلول یا جدول می‌خواهد")
            lines = [json.dumps(enc.encode(v),
                                ensure_ascii=ensure_ascii,
                                sort_keys=sort_keys)
                     for v in items]
            text = "".join(ln + "\n" for ln in lines)
            info = make_info(mode, len(text.encode()), 2,
                             enc.nodes, [])
            return H["multi_out"](it, [text, info])
        data = enc.encode(value)
        text = json.dumps(data, ensure_ascii=ensure_ascii,
                          sort_keys=sort_keys,
                          indent=indent if pretty else None,
                          separators=None if pretty else (",", ":"))
        info = make_info(mode, len(text.encode()), depth_of(data),
                         enc.nodes, [])
        return H["multi_out"](it, [text, info])

    help_text = (
        "[text, info] = jsonencode2(value, 'Pretty', true, ...)\n"
        "JSON کامل، قوی‌تر از jsonencode و jsondecode هسته: "
        "چاپ زیبا با Indent دلخواه، SortKeys، گریز ASCII، سیاست "
        "NaN و Inf (null یا string یا error)، عدد مختلط به‌صورت "
        "شیء برچسب‌دار که در decode مختلط برمی‌گردد، جدول به‌صورت "
        "آرایهٔ رکورد و آرایهٔ چندبعدی؛ حالت‌های 'decode' و "
        "'validate' و 'ndjson' و 'ndjsondecode'؛ در خواندن، کلید "
        "تکراری و ثابت‌های غیراستاندارد NaN و Infinity گرفته "
        "می‌شوند، عدد صحیح بزرگ‌تر از 2^53 با BigInt گزارش یا "
        "متنی نگه داشته می‌شود و نام کلید نامعتبر در info با "
        "renamedKeys آشکار است.\n"
        "مثال: [text, info] = jsonencode2(struct('a', [1 2], "
        "'b', 'x'), 'Pretty', true); "
        "S = jsonencode2('decode', text)")
    return {FNAME: (jsonencode2, help_text, (-1, 2), "فایل و زمان")}
