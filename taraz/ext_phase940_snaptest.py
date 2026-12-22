"""Phase 940: snapshot testing (snaptest).

snaptest(name, value, ...) serialises a value (numeric or
logical matrix, char, string array, cell or struct, nested)
canonically at full precision and compares it with the stored
snapshot file <Dir>/<name>.snap.  Mode 'auto' (default) creates
a missing snapshot and passes; 'ci' fails on a missing snapshot
without writing anything; 'update' (or 'Update', 1) rewrites
the snapshot.  Numeric snapshots compare elementwise under
'Tol' with a diff report (count, worst difference, first
differing index, expected and actual matrices); everything
else compares by exact canonical text.  SHA-256 hashes of both
sides are reported.
"""
import hashlib
import json
import os
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

    def num(x):
        return np.array([[float(x)]])

    def serialize(value, depth=0):
        if depth > 20:
            raise EvalError("snaptest: مقدار بیش از اندازه تودرتو است")
        pad = "  " * depth
        if isinstance(value, str):
            return [f"{pad}char {json.dumps(value, ensure_ascii=False)}"]
        if isinstance(value, StringArray):
            lines = [f"{pad}string {value.shape[0]}x"
                     f"{value.shape[1]}"]
            for row in value.data:
                lines.append(pad + " ".join(
                    "<missing>" if x is None else
                    json.dumps(x, ensure_ascii=False)
                    for x in row))
            return lines
        if isinstance(value, CellArray):
            lines = [f"{pad}cell {value.shape[0]}x"
                     f"{value.shape[1]}"]
            for i, row in enumerate(value.data):
                for j, cell in enumerate(row):
                    lines.append(f"{pad}[{i + 1},{j + 1}]")
                    lines += serialize(cell, depth + 1)
            return lines
        if isinstance(value, StructArray):
            lines = [f"{pad}struct {value.shape[0]}x"
                     f"{value.shape[1]} fields "
                     + " ".join(value.fields)]
            for i, row in enumerate(value.data):
                for j, element in enumerate(row):
                    lines.append(f"{pad}({i + 1},{j + 1})")
                    for field in value.fields:
                        lines.append(f"{pad}.{field}")
                        lines += serialize(
                            element[field], depth + 1)
            return lines
        arr = H["as_array"](value)
        if not isinstance(arr, np.ndarray) or arr.ndim != 2:
            raise EvalError(
                "snaptest: مقدار ماتریس عددی یا منطقی، رشته، "
                "سلول یا ساختار است")
        if np.iscomplexobj(arr):
            lines = [f"{pad}complex {arr.shape[0]}x"
                     f"{arr.shape[1]}"]
            for row in arr:
                lines.append(pad + " ".join(
                    f"{z.real:.17g}{z.imag:+.17g}i" for z in row))
            return lines
        if arr.dtype == bool:
            lines = [f"{pad}logical {arr.shape[0]}x"
                     f"{arr.shape[1]}"]
            for row in arr:
                lines.append(pad + " ".join(
                    "1" if v else "0" for v in row))
            return lines
        arr = np.asarray(arr, dtype=float)
        lines = [f"{pad}double {arr.shape[0]}x{arr.shape[1]}"]
        for row in arr:
            lines.append(pad + " ".join(
                f"{v:.17g}" for v in row))
        return lines

    def parse_numeric(lines):
        """Stored top-level double matrix, or None."""
        if not lines:
            return None
        m = re.match(r"^double (\d+)x(\d+)$", lines[0])
        if not m:
            return None
        rows, cols = int(m.group(1)), int(m.group(2))
        if len(lines) < 1 + rows:
            return None
        try:
            values = [[float(v) for v in
                       lines[1 + i].split()] for i in range(rows)]
        except ValueError:
            return None
        if any(len(r) != cols for r in values):
            return None
        return np.array(values, dtype=float).reshape(rows, cols)

    def snaptest(it, a):
        if len(a) < 2:
            raise EvalError(
                "snaptest دو ورودی می‌خواهد: [ok, info] = "
                "snaptest(name, value, 'Dir', d, 'Mode', m, "
                "'Tol', t)")
        name = H["text_of"](a[0])
        if name is None or not re.match(
                r"^[A-Za-z0-9][A-Za-z0-9_-]*$", name) \
                or len(name) > 100:
            raise EvalError(
                "snaptest: name شناسهٔ ساده است (حرف و عدد و "
                "- و _) تا مسیر پرونده امن بماند")
        opts = H["name_value"](
            "snaptest", list(a[2:]),
            ["Dir", "Mode", "Update", "Tol"]) \
            if len(a) > 2 else {}
        directory = "snapshots"
        if "Dir" in opts:
            directory = H["text_of"](opts["Dir"])
            if directory is None or not directory:
                raise EvalError("snaptest: Dir مسیر رشته‌ای است")
        mode = "auto"
        if "Mode" in opts:
            mode = H["text_of"](opts["Mode"])
            if mode is None or mode.strip().lower() not in (
                    "auto", "ci", "update"):
                raise EvalError(
                    "snaptest: Mode یکی از 'auto' و 'ci' و "
                    "'update' است")
            mode = mode.strip().lower()
        if "Update" in opts:
            arr = H["as_array"](opts["Update"])
            if arr.size != 1 or float(arr.ravel()[0]) not in (0, 1):
                raise EvalError("snaptest: Update صفر یا یک است")
            if float(arr.ravel()[0]) == 1:
                mode = "update"
        tol = 0.0
        if "Tol" in opts:
            arr = H["as_array"](opts["Tol"])
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError("snaptest: Tol عدد نامنفی است")
            tol = float(arr.ravel()[0])
            if not np.isfinite(tol) or tol < 0:
                raise EvalError("snaptest: Tol عدد نامنفی است")

        lines = serialize(a[1])
        body = "\n".join(lines) + "\n"
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        path = os.path.join(directory, name + ".snap")

        created = updated = missing = matched = 0
        stored_hash = ""
        max_diff = float("nan")
        n_diff = 0
        first_diff = np.zeros((1, 0))
        expected = np.zeros((1, 0))
        actual = np.zeros((1, 0))
        actual_numeric = parse_numeric(lines)
        if actual_numeric is not None:
            actual = actual_numeric

        stored_body = None
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    content = fh.read()
            except OSError as e:
                raise EvalError(
                    f"snaptest: نماگرفت خوانده نشد: {e}") from None
            head, _, stored_body = content.partition("\n")
            if head != "taraz-snapshot 1":
                raise EvalError(
                    "snaptest: پروندهٔ نماگرفت قالب شناخته ندارد")
            # Drop the name line; the rest is the canonical body.
            _, _, stored_body = stored_body.partition("\n")
            stored_hash = hashlib.sha256(
                stored_body.encode("utf-8")).hexdigest()

        def write_snapshot():
            try:
                os.makedirs(directory, exist_ok=True)
                tmp = path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write("taraz-snapshot 1\n")
                    fh.write(f"name: {name}\n")
                    fh.write(body)
                os.replace(tmp, path)
            except OSError as e:
                raise EvalError(
                    f"snaptest: نماگرفت نوشته نشد: {e}") from None

        if stored_body is None:
            if mode == "ci":
                missing = 1
                ok = False
            else:
                write_snapshot()
                created = 1
                updated = 1 if mode == "update" else 0
                matched = 1
                stored_hash = digest
                ok = True
        elif mode == "update":
            write_snapshot()
            updated = 1
            matched = 1
            stored_hash = digest
            ok = True
        else:
            stored_lines = stored_body.rstrip("\n").split("\n") \
                if stored_body.strip() else []
            expected_numeric = parse_numeric(stored_lines)
            if expected_numeric is not None:
                expected = expected_numeric
            if stored_body == body:
                matched = 1
                ok = True
                if actual_numeric is not None:
                    max_diff = 0.0
            elif actual_numeric is not None \
                    and expected_numeric is not None:
                if actual_numeric.shape \
                        != expected_numeric.shape:
                    n_diff = max(actual_numeric.size,
                                 expected_numeric.size)
                    ok = False
                else:
                    with np.errstate(invalid="ignore"):
                        diff = np.abs(
                            actual_numeric - expected_numeric)
                    both_nan = np.isnan(actual_numeric) \
                        & np.isnan(expected_numeric)
                    same_inf = np.isinf(actual_numeric) \
                        & (actual_numeric == expected_numeric)
                    diff = np.where(
                        both_nan | same_inf, 0.0, diff)
                    bad = diff > tol * (
                        1 + np.abs(expected_numeric))
                    n_diff = int(bad.sum())
                    finite = diff[np.isfinite(diff)]
                    max_diff = float(finite.max()) \
                        if finite.size else float("inf")
                    if n_diff:
                        idx = np.argwhere(bad)[0]
                        first_diff = np.array(
                            [[idx[0] + 1, idx[1] + 1]],
                            dtype=float)
                    matched = 1 if n_diff == 0 else 0
                    ok = n_diff == 0
            else:
                n_diff = 1
                ok = False

        fields = ["matched", "created", "updated", "missing",
                  "hash", "storedHash", "maxAbsDiff", "nDiff",
                  "firstDiff", "expected", "actual", "path"]
        row = {
            "matched": num(matched),
            "created": num(created),
            "updated": num(updated),
            "missing": num(missing),
            "hash": digest,
            "storedHash": stored_hash,
            "maxAbsDiff": num(max_diff),
            "nDiff": num(n_diff),
            "firstDiff": first_diff,
            "expected": expected,
            "actual": actual,
            "path": path,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [H["logical_scalar"](ok), info])

    help_text = (
        "[ok, info] = snaptest(name, value, 'Dir', d, 'Mode', m, "
        "'Tol', t, 'Update', 0)\n"
        "آزمون نماگرفت: مقدار (ماتریس عددی یا منطقی، رشته، آرایهٔ "
        "رشته‌ای، سلول یا ساختار تودرتو) به صورت متعارف با دقت کامل "
        "سریال و با نماگرفت ذخیره‌شده در پروندهٔ <Dir>/<name>.snap "
        "سنجیده می‌شود. حالت 'auto' (پیش‌فرض) نماگرفت گمشده را "
        "می‌سازد و می‌گذرد، 'ci' بر نماگرفت گمشده بی‌آنکه چیزی "
        "بنویسد شکست می‌خورد و 'update' یا Update برابر یک نماگرفت "
        "را بازنویسی می‌کند. نماگرفت عددی عنصر‌به‌عنصر با Tol و "
        "گزارش اختلاف سنجیده می‌شود (شمار اختلاف، بدترین اختلاف، "
        "نخستین اندیس ناهمخوان و ماتریس‌های مورد انتظار و واقعی) و "
        "بقیه با متن متعارف دقیق؛ هش SHA-256 هر دو سو در info است.\n"
        "مثال: [ok, info] = snaptest('demo', [1 2; 3 4], 'Dir', "
        "tempdir, 'Update', 1)")
    return {"snaptest": (snaptest, help_text, (-1, 2),
                         "آزمون و راستی‌آزمایی")}
