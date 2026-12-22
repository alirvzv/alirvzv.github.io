"""Phase 618: handle-class identity and object graphs.

sameHandle / handleId expose reference identity (the thing eq means
for handle classes, made explicit and array-aware), deepCopy clones
an object graph preserving sharing and cycles (stronger than the
core copy, which needs matlab.mixin.Copyable and is shallow), and
objectGraph reports the reachable object nodes and property edges so
aliasing can be inspected instead of guessed.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def is_object(v):
        return type(v).__name__ == "ClassObject"

    # id(element dict) -> (sequence number, dict kept alive so the
    # Python id can never be recycled for a different object)
    id_registry = {}

    def handle_id_of(elem):
        key = id(elem)
        hit = id_registry.get(key)
        if hit is None:
            seq = len(id_registry) + 1
            id_registry[key] = (seq, elem)
            return seq
        return hit[0]

    def need_handle(fname, v):
        if not is_object(v):
            raise EvalError(
                f"{fname}: شیء کلاس handle می‌خواهد، "
                f"{type(v).__name__} آمد")
        if not v.cls.handle:
            raise EvalError(
                f"{fname}: کلاس {v.cls.name} دسته‌ای (handle) نیست؛ "
                "هویت ارجاعی فقط برای handle معنا دارد "
                "(classdef X < handle)")
        return v

    def same_handle(it, a):
        if len(a) != 2:
            raise EvalError(
                "sameHandle دو ورودی می‌خواهد: sameHandle(a, b)")
        x = need_handle("sameHandle", a[0])
        y = need_handle("sameHandle", a[1])
        xs = [d for row in x.data for d in row]
        ys = [d for row in y.data for d in row]
        if len(xs) == 1 and len(ys) > 1:
            xs = xs * len(ys)
            shape = y.shape
        elif len(ys) == 1 and len(xs) > 1:
            ys = ys * len(xs)
            shape = x.shape
        elif x.shape == y.shape:
            shape = x.shape
        else:
            raise EvalError(
                f"sameHandle: اندازه‌ها نمی‌خواند {x.shape} و {y.shape}")
        out = np.array([p is q for p, q in zip(xs, ys)],
                       dtype=bool).reshape(shape, order="F") \
            if xs else np.empty(shape, dtype=bool)
        return out

    def handle_id(it, a):
        if len(a) != 1:
            raise EvalError("handleId یک ورودی می‌خواهد: handleId(obj)")
        obj = need_handle("handleId", a[0])
        ids = [handle_id_of(d) for row in obj.data for d in row]
        return np.array(ids, dtype=float).reshape(obj.shape, order="F") \
            if ids else np.empty(obj.shape)

    def is_handle_class(it, a):
        if len(a) != 1:
            raise EvalError(
                "isHandleClass یک ورودی می‌خواهد: isHandleClass(obj)")
        v = a[0]
        if is_object(v):
            return H["logical_scalar"](v.cls.handle)
        name = text_of(v)
        if name is not None:
            if name in it.classes:
                return H["logical_scalar"](it.classes[name].handle)
            for cls in it.classes.values():
                if name in (cls.name, cls.qualified_name):
                    return H["logical_scalar"](cls.handle)
            if name in ("double", "logical", "char", "string", "cell",
                        "struct", "function_handle", "table",
                        "datetime", "duration", "categorical",
                        "handle"):
                return H["logical_scalar"](name == "handle")
            raise EvalError(
                f"isHandleClass: کلاس '{name}' تعریف نشده است")
        return H["logical_scalar"](False)

    # ---- deep copy --------------------------------------------------
    def deep_copy(it, a):
        if len(a) != 1:
            raise EvalError("deepCopy یک ورودی می‌خواهد: deepCopy(obj)")
        memo = {}

        def cp(v):
            t = type(v).__name__
            if t == "ndarray":
                return v.copy()
            if isinstance(v, str) or t in (
                    "FunctionHandle", "CleanupObject"):
                return v
            if t == "CellArray":
                return CellArray([[cp(x) for x in row]
                                  for row in v.data])
            if t == "StructArray":
                return StructArray(v.fields, [
                    [{f: cp(d[f]) for f in v.fields} for d in row]
                    for row in v.data])
            if t == "ClassObject":
                if v.enum_member is not None:
                    return v  # enumeration members are singletons
                if v.cls.qualified_name == "event.listener":
                    return v  # a copied listener must not re-register
                rows = []
                for row in v.data:
                    new_row = []
                    for elem in row:
                        if v.cls.handle:
                            if id(elem) in it._deleted_handles:
                                raise EvalError(
                                    "deepCopy: شیء handle حذف‌شده "
                                    "(delete) کپی نمی‌شود")
                            hit = memo.get(id(elem))
                            if hit is not None:
                                new_row.append(hit)
                                continue
                            fresh = {}
                            memo[id(elem)] = fresh
                            for k, val in elem.items():
                                fresh[k] = cp(val)
                            new_row.append(fresh)
                        else:
                            new_row.append(
                                {k: cp(val) for k, val in elem.items()})
                    rows.append(new_row)
                # Wrap only after the element dicts exist: the
                # ClassObject constructor copies an incomplete dict,
                # which would break sharing for a cycle whose fresh
                # dict is still being filled.  Placeholder rows give
                # the right shape, then the real dicts take over.
                placeholder = [[{k: H["empty_array"]() for k in elem}
                                for elem in row] for row in v.data]
                out = type(v)(v.cls, placeholder)
                out.data = rows
                out.enum_member = v.enum_member
                return out
            if t in ("StringArray", "DateTimeArray", "DurationArray",
                     "CategoricalArray", "SparseArray", "GpuArray",
                     "TableArray", "MapObject", "DictionaryObject"):
                return v.copy()
            return v

        return cp(a[0])

    # ---- object graph ----------------------------------------------
    def object_graph(it, a):
        if len(a) != 1:
            raise EvalError(
                "objectGraph یک ورودی می‌خواهد: g = objectGraph(root)")
        nodes = []          # (cls, is_handle, enum_member)
        node_of_handle = {}  # id(elem dict) -> node index (0-based)
        edges = []          # (from_idx, to_idx, via)
        cap = 10000

        def add_node(cls, enum_member):
            if len(nodes) >= cap:
                raise EvalError(
                    f"objectGraph: گراف از {cap} گره بزرگ‌تر است")
            nodes.append((cls, enum_member))
            return len(nodes) - 1

        def walk(v, from_idx, via):
            t = type(v).__name__
            if t == "ClassObject":
                for row in v.data:
                    for elem in row:
                        if v.cls.handle and id(elem) in node_of_handle:
                            idx = node_of_handle[id(elem)]
                            if from_idx is not None:
                                edges.append((from_idx, idx, via))
                            continue
                        idx = add_node(v.cls, v.enum_member)
                        if v.cls.handle:
                            node_of_handle[id(elem)] = idx
                        if from_idx is not None:
                            edges.append((from_idx, idx, via))
                        for prop, val in elem.items():
                            walk(val, idx, prop)
                return
            if t == "CellArray":
                for i, row in enumerate(v.data):
                    for j, x in enumerate(row):
                        label = f"{via}{{{i + 1},{j + 1}}}" if via \
                            else f"{{{i + 1},{j + 1}}}"
                        walk(x, from_idx, label)
                return
            if t == "StructArray":
                for row in v.data:
                    for d in row:
                        for f in v.fields:
                            label = f"{via}.{f}" if via else f
                            walk(d[f], from_idx, label)
                return
            # numbers, text, handles, tables: leaves

        root = a[0]
        root_id = 0
        if is_object(root) and root.size == 1:
            walk(root, None, "")
            root_id = 1
        else:
            walk(root, None, "")
        node_fields = ["Id", "Class", "IsHandle", "EnumMember"]
        node_rows = [{
            "Id": num(i + 1),
            "Class": cls.qualified_name,
            "IsHandle": H["logical_scalar"](cls.handle),
            "EnumMember": enum_member or "",
        } for i, (cls, enum_member) in enumerate(nodes)]
        edge_fields = ["From", "To", "Via"]
        edge_rows = [{
            "From": num(f + 1), "To": num(t + 1), "Via": via,
        } for f, t, via in edges]
        fields = ["Nodes", "Edges", "NodeCount", "EdgeCount", "RootId"]
        row = {
            "Nodes": StructArray(node_fields, [[r] for r in node_rows]),
            "Edges": StructArray(edge_fields, [[r] for r in edge_rows]),
            "NodeCount": num(len(nodes)),
            "EdgeCount": num(len(edges)),
            "RootId": num(root_id),
        }
        return StructArray(fields, [[row]])

    demo = ("classdef Node < handle; properties; v = 0; next = []; "
            "end; end; a = Node(); b = a; ")
    return {
        "sameHandle": (
            same_handle,
            "tf = sameHandle(a, b)\n"
            "هویت ارجاعی دو شیء handle: درست فقط وقتی هر دو نام به یک "
            "شیء اشاره کنند (نه دو شیء هم‌مقدار). آرایه‌ها عنصرعنصر "
            "سنجیده می‌شوند و اسکالر پخش می‌شود؛ کلاس مقداری خطاست.\n"
            f"مثال: {demo}tf = sameHandle(a, b)",
            (2, 1), "کلاس و شیء"),
        "handleId": (
            handle_id,
            "id = handleId(obj)\n"
            "شناسهٔ عددی پایدار هر عنصر شیء handle در نشست جاری: دو نام "
            "یک شیء شناسهٔ یکسان می‌گیرند و شیءهای جدا شناسهٔ جدا. برای "
            "آرایهٔ شیء، ماتریس هم‌اندازه برمی‌گردد.\n"
            f"مثال: {demo}id = handleId(a)",
            (1, 1), "کلاس و شیء"),
        "isHandleClass": (
            is_handle_class,
            "tf = isHandleClass(obj)  یا  tf = isHandleClass('Node')\n"
            "آیا کلاس شیء (یا کلاس نام‌برده) دسته‌ای (handle) است؛ برای "
            "نوع‌های پایه نادرست است.\n"
            f"مثال: {demo}tf = isHandleClass(a)",
            (1, 1), "کلاس و شیء"),
        "deepCopy": (
            deep_copy,
            "cp = deepCopy(obj)\n"
            "کپی ژرف گراف شیء: ویژگی‌های شیءی و سلول و ساختار بازگشتی "
            "کپی می‌شوند، اشتراک handle حفظ می‌شود (دو ارجاع به یک شیء "
            "در کپی هم یک شیء می‌شوند) و چرخه‌ها سالم می‌مانند. برخلاف "
            "copy نیازی به matlab.mixin.Copyable نیست و سطحی هم نیست؛ "
            "عضو enumeration و شنوندهٔ رویداد همان نمونه می‌مانند و شیء "
            "حذف‌شده خطاست.\n"
            f"مثال: {demo}a.v = 5; cp = deepCopy(a); cp.v = 9",
            (1, 1), "کلاس و شیء"),
        "objectGraph": (
            object_graph,
            "g = objectGraph(root)\n"
            "گراف شیءهای دسترس‌پذیر از root: g.Nodes (Id و Class و "
            "IsHandle و EnumMember) و g.Edges (From و To و Via نام "
            "ویژگی) و شمارها و RootId. شیء handle مشترک یک گره می‌شود، "
            "پس نام‌مستعار و چرخه دیده می‌شود؛ root می‌تواند سلول یا "
            "ساختار حاوی شیء هم باشد.\n"
            f"مثال: {demo}a.next = b; g = objectGraph(a)",
            (1, 1), "کلاس و شیء"),
    }
