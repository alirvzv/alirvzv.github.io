"""Phase 954: sparse Merkle tree (smt).

The existing merkle builtin is an append-only list tree
(RFC 6962).  This is the key-value counterpart used by state
commitments: a binary tree of fixed depth over hashed keys,
where absent keys sit at a known default leaf hash, so one
proof form establishes both membership and non-membership --
the thing a list tree cannot prove.  Leaf =
SHA256(0x00 || SHA256(key) || SHA256(value)), node =
SHA256(0x01 || left || right), default leaf =
SHA256(0x02 || 0^32), defaults folded up level by level.
Only present paths are materialised, so cost is
O(entries * depth), never O(2^depth).  'update' inserts,
overwrites or (with an empty value) deletes a key and returns
the new root with the updated entry cells.
"""
import hashlib


def _h(data):
    return hashlib.sha256(data).digest()


def _defaults(depth):
    out = [_h(b"\x02" + b"\x00" * 32)]
    for _ in range(depth):
        out.append(_h(b"\x01" + out[-1] + out[-1]))
    return out


def _path(key, depth):
    kh = _h(key.encode("utf-8"))
    return int.from_bytes(kh, "big") >> (256 - depth), kh


def _leaf(key, value):
    return _h(b"\x00" + _h(key.encode("utf-8"))
              + _h(value.encode("utf-8")))


def _levels(entries, depth):
    """entries: {path: leaf hash}.  Returns list of dicts,
    level 0 = leaves, level depth = {0: root}."""
    defaults = _defaults(depth)
    levels = [dict(entries)]
    cur = dict(entries)
    for level in range(depth):
        parents = {}
        for idx in cur:
            parent = idx // 2
            if parent in parents:
                continue
            left = cur.get(parent * 2, defaults[level])
            right = cur.get(parent * 2 + 1, defaults[level])
            parents[parent] = _h(b"\x01" + left + right)
        cur = parents
        levels.append(cur)
    return levels, defaults


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"smt: {what} باید رشته باشد")
        return t

    def texts(v, what):
        if isinstance(v, CellArray):
            if not v.data:
                return []
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))]
            out = []
            for item in items:
                t = H["text_of"](item)
                if t is None:
                    raise EvalError(
                        f"smt: هر عضو {what} رشته است")
                out.append(t)
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t]
        raise EvalError(f"smt: {what} آرایهٔ سلولی رشته‌هاست")

    def depth_of(v):
        try:
            d = float(H["scalar"](v))
        except EvalError:
            raise EvalError("smt: depth عدد صحیح است") from None
        if d != int(d) or not 1 <= d <= 64:
            raise EvalError(
                "smt: depth عدد صحیح میان 1 و 64 است")
        return int(d)

    def entries_of(keys_v, values_v, depth):
        keys = texts(keys_v, "keys") \
            if not (isinstance(keys_v, CellArray)
                    and not keys_v.data) else []
        values = texts(values_v, "values") \
            if not (isinstance(values_v, CellArray)
                    and not values_v.data) else []
        if len(keys) != len(values):
            raise EvalError("smt: keys و values هم‌شمارند")
        if len(keys) > 100000:
            raise EvalError("smt: مدخل‌ها بیش از اندازه‌اند")
        if len(set(keys)) != len(keys):
            raise EvalError("smt: کلید تکراری مجاز نیست")
        if any(v == "" for v in values):
            raise EvalError(
                "smt: مقدار تهی یعنی نبودن؛ در فهرست مدخل‌ها "
                "نمی‌آید")
        entries = {}
        for key, value in zip(keys, values):
            path, _ = _path(key, depth)
            if path in entries:
                raise EvalError(
                    "smt: برخورد مسیر در این عمق؛ depth را "
                    "بیشتر کنید")
            entries[path] = _leaf(key, value)
        return keys, values, entries

    def root_of(entries, depth):
        levels, defaults = _levels(entries, depth)
        return levels[depth].get(0, defaults[depth])

    def smt(it, a):
        if not a:
            raise EvalError(
                "smt عمل می‌خواهد: info = smt('root', keys, "
                "values)")
        action = text(a[0], "عمل").strip().lower()
        if action == "root":
            if not 3 <= len(a) <= 4:
                raise EvalError(
                    "smt: root کلیدها و مقدارها و depth "
                    "اختیاری می‌خواهد")
            depth = depth_of(a[3]) if len(a) == 4 else 16
            keys, values, entries = entries_of(a[1], a[2], depth)
            fields = ["root", "count", "depth"]
            row = {"root": root_of(entries, depth).hex(),
                   "count": num(len(keys)), "depth": num(depth)}
            return StructArray(fields, [[row]])
        if action == "proof":
            if not 4 <= len(a) <= 5:
                raise EvalError(
                    "smt: proof کلیدها و مقدارها و کلید و depth "
                    "اختیاری می‌خواهد")
            depth = depth_of(a[4]) if len(a) == 5 else 16
            keys, values, entries = entries_of(a[1], a[2], depth)
            key = text(a[3], "key")
            path, _ = _path(key, depth)
            levels, defaults = _levels(entries, depth)
            siblings = []
            idx = path
            for level in range(depth):
                sibling = levels[level].get(idx ^ 1,
                                            defaults[level])
                siblings.append(sibling.hex())
                idx //= 2
            present = key in keys
            fields = ["root", "siblings", "present", "value",
                      "depth"]
            row = {"root": root_of(entries, depth).hex(),
                   "siblings": CellArray([siblings]),
                   "present": num(1 if present else 0),
                   "value": values[keys.index(key)]
                   if present else "",
                   "depth": num(depth)}
            return StructArray(fields, [[row]])
        if action == "verify":
            if len(a) != 7:
                raise EvalError(
                    "smt: verify کلید و مقدار و present و ریشه "
                    "و خواهرها و depth می‌خواهد")
            key = text(a[1], "key")
            value = text(a[2], "value")
            try:
                present = float(H["scalar"](a[3]))
            except EvalError:
                raise EvalError(
                    "smt: present صفر یا یک است") from None
            if present not in (0.0, 1.0):
                raise EvalError("smt: present صفر یا یک است")
            root = text(a[4], "root").strip().lower()
            if len(root) != 64 or any(
                    c not in "0123456789abcdef" for c in root):
                raise EvalError(
                    "smt: ریشه چکیدهٔ هگزادسیمال 64 نویسه‌ای "
                    "است")
            depth = depth_of(a[6])
            siblings = texts(a[5], "siblings")
            if len(siblings) != depth:
                raise EvalError(
                    "smt: شمار خواهرها برابر depth است")
            sib_bytes = []
            for s in siblings:
                s = s.strip().lower()
                if len(s) != 64 or any(
                        c not in "0123456789abcdef" for c in s):
                    raise EvalError(
                        "smt: هر خواهر چکیدهٔ هگزادسیمال است")
                sib_bytes.append(bytes.fromhex(s))
            defaults = _defaults(depth)
            cur = _leaf(key, value) if present else defaults[0]
            path, _ = _path(key, depth)
            idx = path
            for level in range(depth):
                if idx % 2 == 0:
                    cur = _h(b"\x01" + cur + sib_bytes[level])
                else:
                    cur = _h(b"\x01" + sib_bytes[level] + cur)
                idx //= 2
            return H["logical_scalar"](cur.hex() == root)
        if action == "update":
            if not 5 <= len(a) <= 6:
                raise EvalError(
                    "smt: update کلیدها و مقدارها و کلید و "
                    "مقدار تازه و depth اختیاری می‌خواهد")
            depth = depth_of(a[5]) if len(a) == 6 else 16
            keys, values, _ = entries_of(a[1], a[2], depth)
            key = text(a[3], "key")
            new_value = text(a[4], "newValue")
            if key in keys:
                i = keys.index(key)
                if new_value == "":
                    del keys[i]
                    del values[i]
                else:
                    values[i] = new_value
            elif new_value != "":
                keys.append(key)
                values.append(new_value)
            _, _, entries = entries_of(
                CellArray([keys]) if keys else CellArray([]),
                CellArray([values]) if values else CellArray([]),
                depth)
            fields = ["root", "keys", "values", "count", "depth"]
            row = {"root": root_of(entries, depth).hex(),
                   "keys": CellArray([keys]) if keys
                   else CellArray([]),
                   "values": CellArray([values]) if values
                   else CellArray([]),
                   "count": num(len(keys)), "depth": num(depth)}
            return StructArray(fields, [[row]])
        raise EvalError(
            "smt: عمل یکی از 'root' و 'proof' و 'verify' و "
            "'update' است")

    return {"smt": (
        smt,
        "info = smt('root', keys, values, depth) / pr = "
        "smt('proof', keys, values, key, depth) / ok = "
        "smt('verify', key, pr.value, pr.present, info.root, "
        "pr.siblings, depth) / up = smt('update', keys, values, "
        "key, newValue, depth)\n"
        "درخت مرکل تنک کلید–مقدار با عمق ثابت روی کلیدهای "
        "هش‌شده: کلید غایب برگ پیش‌فرض شناخته‌شده دارد، پس یک "
        "قالب اثبات هم عضویت و هم عدم عضویت را ثابت می‌کند، "
        "همان که درخت فهرستی merkle نمی‌تواند. فقط مسیرهای "
        "حاضر ساخته می‌شوند و update درج و بازنویسی و حذف با "
        "مقدار تهی را با ریشهٔ تازه برمی‌گرداند.\n"
        "مثال: keys = {'alice', 'bob'}; values = {'100', '250'}; "
        "info = smt('root', keys, values, 8); "
        "pr = smt('proof', keys, values, 'alice', 8); "
        "ok = smt('verify', 'alice', pr.value, pr.present, "
        "info.root, pr.siblings, 8);",
        (-1, 1), "رمزنگاری و امنیت داده")}
