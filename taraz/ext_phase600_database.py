"""Phase 600: database -- SQLite access.

Real SQLite through the standard library: parameterised queries
returning typed tables (numeric columns as double with NaN for
NULL, text columns as string arrays with missing for NULL,
mixed/blob columns as cells), statement execution with bound
parameters only (never string-spliced SQL), table insert from a
Taraz table with append/replace/fail modes and automatic table
creation, atomic multi-statement transactions, table listing,
schema introspection and database info.  Identifiers are
validated and quoted.
"""
import os
import re
import sqlite3


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    TableArray = H["TableArray"]
    FNAME = "database"

    def num(x):
        return np.array([[float(x)]])

    def connect(path, read_only=False):
        try:
            if read_only:
                uri = "file:" + path.replace("?", "%3f") + \
                    "?mode=ro"
                conn = sqlite3.connect(uri, uri=True)
            else:
                conn = sqlite3.connect(path)
        except sqlite3.Error as e:
            raise EvalError(f"{FNAME}: پایگاه داده باز نشد: "
                            f"{path} ({e})") from None
        conn.text_factory = str
        return conn

    def params_of(values):
        params = []
        for value in values:
            text = text_of(value)
            if text is not None:
                params.append(text)
            elif type(value) is np.ndarray and value.size == 1:
                fv = float(value.ravel()[0])
                if fv != fv:
                    params.append(None)
                elif fv == int(fv) and abs(fv) < 2 ** 53:
                    params.append(int(fv))
                else:
                    params.append(fv)
            elif isinstance(value, StringArray) \
                    and value.size == 1:
                item = value.data[0][0]
                params.append(None if item is None else str(item))
            else:
                raise EvalError(f"{FNAME}: پارامتر SQL رشته یا "
                                "عدد اسکالر است")
        return params

    def valid_ident(name, what="نام"):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise EvalError(f"{FNAME}: {what} {name!r} شناسهٔ "
                            "معتبر SQL نیست")
        return '"' + name + '"'

    def column_values(value, field):
        if isinstance(value, StringArray):
            return [None if v is None else str(v)
                    for row in value.data for v in row], "TEXT"
        if isinstance(value, CellArray):
            items = value.flat_column_major()
            if all(text_of(v) is not None or
                   (type(v) is np.ndarray and v.size == 1
                    and float(v.ravel()[0]) !=
                    float(v.ravel()[0])) for v in items):
                return [text_of(v) for v in items], "TEXT"
            raise EvalError(f"{FNAME}: ستون سلولی {field} برای "
                            "درج پشتیبانی نمی‌شود")
        arr = H["as_array"](value)
        if type(arr) is not np.ndarray:
            raise EvalError(f"{FNAME}: ستون {field} عددی یا "
                            "رشته‌ای باشد")
        flat = arr.ravel(order="F")
        if getattr(arr, "dtype", None) == bool or \
                (arr.size and set(np.unique(arr).tolist())
                 <= {0.0, 1.0} and field.endswith("_flag")):
            return [int(v) for v in flat], "INTEGER"
        values = []
        all_int = True
        for v in flat:
            fv = float(v)
            if fv != fv:
                values.append(None)
            elif fv == int(fv) and abs(fv) < 2 ** 53:
                values.append(int(fv))
            else:
                values.append(fv)
                all_int = False
        return values, "INTEGER" if all_int and values else "REAL"

    def table_from_rows(names, rows):
        fields = []
        data = {}
        used = set()
        for index, raw_name in enumerate(names):
            name = "".join(c if c.isalnum() or c == "_" else "_"
                           for c in str(raw_name))
            if not name or not name[0].isalpha():
                name = "x_" + name
            base, suffix = name, 2
            while name in used:
                name = f"{base}_{suffix}"
                suffix += 1
            used.add(name)
            fields.append(name)
            values = [row[index] for row in rows]
            non_null = [v for v in values if v is not None]
            if all(isinstance(v, (int, float))
                   and not isinstance(v, bool)
                   for v in non_null):
                data[name] = np.array(
                    [[float(v) if v is not None
                      else float("nan")] for v in values],
                    dtype=float).reshape(len(values), 1) \
                    if values else np.zeros((0, 1))
            elif all(isinstance(v, str) for v in non_null):
                data[name] = StringArray([[v] for v in values])
            else:
                cells = []
                for v in values:
                    if v is None:
                        cells.append(np.array([[float("nan")]]))
                    elif isinstance(v, bytes):
                        cells.append(np.array(
                            [[float(b) for b in v]]))
                    elif isinstance(v, (int, float)):
                        cells.append(np.array([[float(v)]]))
                    else:
                        cells.append(str(v))
                data[name] = CellArray([[c] for c in cells]) \
                    if cells else CellArray([])
        return TableArray(fields,
                          [data[f] for f in fields])

    def database(it, a):
        if len(a) < 2 or text_of(a[0]) is None or \
                text_of(a[0]).lower() not in (
                    "query", "exec", "insert", "tables",
                    "schema", "transaction", "info"):
            raise EvalError(
                f"{FNAME} حالت می‌خواهد: database('query', "
                "db, sql, params...) یا 'exec' یا 'insert' یا "
                "'tables' یا 'schema' یا 'transaction' یا "
                "'info'")
        mode = text_of(a[0]).lower()
        path = text_of(a[1])
        if path is None:
            raise EvalError(f"{FNAME}: نام فایل پایگاه داده رشته "
                            "است")

        if mode == "query":
            if len(a) < 3 or text_of(a[2]) is None:
                raise EvalError(f"{FNAME}: query متن SQL می‌خواهد")
            rest = a[3:]
            read_only = False
            if len(rest) >= 2 and text_of(rest[-2]) == "ReadOnly":
                read_only = bool(H["scalar"](rest[-1]))
                rest = rest[:-2]
            conn = connect(path, read_only)
            try:
                cursor = conn.execute(text_of(a[2]),
                                      params_of(rest))
                names = [d[0] for d in cursor.description or []]
                rows = cursor.fetchall()
            except sqlite3.Error as e:
                raise EvalError(f"{FNAME}: پرس‌وجو شکست خورد: "
                                f"{e}") from None
            finally:
                conn.close()
            table = table_from_rows(names, rows)
            info = StructArray(
                ["rows", "columns", "columnNames"],
                [[{"rows": num(len(rows)),
                   "columns": num(len(names)),
                   "columnNames": StringArray([names])}]])
            return H["multi_out"](it, [table, info])

        if mode == "exec":
            if len(a) < 3 or text_of(a[2]) is None:
                raise EvalError(f"{FNAME}: exec متن SQL می‌خواهد")
            conn = connect(path)
            try:
                with conn:
                    cursor = conn.execute(text_of(a[2]),
                                          params_of(a[3:]))
                affected = cursor.rowcount
            except sqlite3.Error as e:
                raise EvalError(f"{FNAME}: دستور شکست خورد: {e}") \
                    from None
            finally:
                conn.close()
            return H["multi_out"](it, [num(affected),
                                       num(affected)])

        if mode == "insert":
            if len(a) < 4 or text_of(a[2]) is None:
                raise EvalError(f"{FNAME}: insert نام جدول و جدول "
                                "می‌خواهد")
            table_name = text_of(a[2])
            quoted = valid_ident(table_name, "نام جدول")
            table = a[3]
            if not isinstance(table, TableArray):
                raise EvalError(f"{FNAME}: insert جدول تراز "
                                "می‌خواهد")
            opts = H["name_value"](FNAME, a[4:], ["Mode"])
            insert_mode = (text_of(opts.get("Mode", "append"))
                           or "append").lower()
            if insert_mode not in ("append", "replace", "fail"):
                raise EvalError(f"{FNAME}: Mode 'append' یا "
                                "'replace' یا 'fail' است")
            columns = []
            column_data = []
            types = []
            for field, column in zip(table.names, table.cols):
                values, sql_type = column_values(column, field)
                columns.append(valid_ident(field, "نام ستون"))
                column_data.append(values)
                types.append(sql_type)
            n_rows = len(column_data[0]) if column_data else 0
            rows = [tuple(column_data[c][r]
                           for c in range(len(columns)))
                    for r in range(n_rows)]
            conn = connect(path)
            try:
                with conn:
                    exists = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE "
                        "type='table' AND name=?",
                        (table_name,)).fetchone()
                    if exists and insert_mode == "fail":
                        raise EvalError(
                            f"{FNAME}: جدول {table_name} هست و "
                            "Mode 'fail' است")
                    if exists and insert_mode == "replace":
                        conn.execute(f"DROP TABLE {quoted}")
                        exists = None
                    if not exists:
                        defs = ", ".join(
                            f"{columns[i]} {types[i]}"
                            for i in range(len(columns)))
                        conn.execute(
                            f"CREATE TABLE {quoted} ({defs})")
                    placeholders = ", ".join(
                        "?" * len(columns))
                    conn.executemany(
                        f"INSERT INTO {quoted} "
                        f"({', '.join(columns)}) VALUES "
                        f"({placeholders})", rows)
            except EvalError:
                raise
            except sqlite3.Error as e:
                raise EvalError(f"{FNAME}: درج شکست خورد: {e}") \
                    from None
            finally:
                conn.close()
            return H["multi_out"](it, [num(n_rows), num(n_rows)])

        if mode == "tables":
            conn = connect(path, read_only=True)
            try:
                rows = conn.execute(
                    "SELECT name FROM sqlite_master WHERE "
                    "type IN ('table','view') AND name NOT LIKE "
                    "'sqlite_%' ORDER BY name").fetchall()
            except sqlite3.Error as e:
                raise EvalError(f"{FNAME}: فهرست جدول‌ها خوانده "
                                f"نشد: {e}") from None
            finally:
                conn.close()
            names = [r[0] for r in rows]
            return H["multi_out"](it, [
                StringArray([names]),
                num(len(names))])

        if mode == "schema":
            if len(a) < 3 or text_of(a[2]) is None:
                raise EvalError(f"{FNAME}: schema نام جدول "
                                "می‌خواهد")
            quoted = valid_ident(text_of(a[2]), "نام جدول")
            conn = connect(path, read_only=True)
            try:
                rows = conn.execute(
                    f"PRAGMA table_info({quoted})").fetchall()
            except sqlite3.Error as e:
                raise EvalError(f"{FNAME}: طرحواره خوانده نشد: "
                                f"{e}") from None
            finally:
                conn.close()
            if not rows:
                raise EvalError(f"{FNAME}: جدول {text_of(a[2])} "
                                "نیست")
            table = TableArray(
                ["name", "type", "notNull", "primaryKey"],
                [StringArray([[r[1]] for r in rows]),
                 StringArray([[r[2]] for r in rows]),
                 np.array([[float(r[3])] for r in rows]),
                 np.array([[float(r[5])] for r in rows])])
            return H["multi_out"](it, [table, num(len(rows))])

        if mode == "transaction":
            if len(a) < 3 or not isinstance(a[2], CellArray):
                raise EvalError(f"{FNAME}: transaction سلول متن "
                                "دستورها می‌خواهد")
            statements = []
            for item in a[2].flat_column_major():
                text = text_of(item)
                if text is None:
                    raise EvalError(f"{FNAME}: هر دستور تراکنش "
                                    "رشته است")
                statements.append(text)
            conn = connect(path)
            conn.isolation_level = None
            try:
                conn.execute("BEGIN")
                for statement in statements:
                    conn.execute(statement)
                conn.execute("COMMIT")
            except sqlite3.Error as e:
                conn.execute("ROLLBACK")
                raise EvalError(
                    f"{FNAME}: تراکنش برگشت خورد و هیچ دستوری "
                    f"ننشست: {e}") from None
            finally:
                conn.close()
            return H["multi_out"](it, [num(len(statements)),
                                       num(len(statements))])

        # info
        if not os.path.exists(path):
            raise EvalError(f"{FNAME}: فایل پایگاه داده نیست: "
                            f"{path}")
        conn = connect(path, read_only=True)
        try:
            version = sqlite3.sqlite_version
            page_size = conn.execute(
                "PRAGMA page_size").fetchone()[0]
            page_count = conn.execute(
                "PRAGMA page_count").fetchone()[0]
            journal = conn.execute(
                "PRAGMA journal_mode").fetchone()[0]
            tables = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE "
                "type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchone()[0]
        except sqlite3.Error as e:
            raise EvalError(f"{FNAME}: اطلاعات پایگاه داده "
                            f"خوانده نشد: {e}") from None
        finally:
            conn.close()
        info = StructArray(
            ["file", "sqliteVersion", "pageSize", "pageCount",
             "tables", "bytes", "journalMode"],
            [[{"file": path, "sqliteVersion": version,
               "pageSize": num(page_size),
               "pageCount": num(page_count),
               "tables": num(tables),
               "bytes": num(os.path.getsize(path)),
               "journalMode": str(journal)}]])
        return H["multi_out"](it, [info, info])

    help_text = (
        "[T, info] = database('query', db, sql, params...) | "
        "n = database('exec', db, sql, params...) | n = "
        "database('insert', db, table, T)\n"
        "دسترسی واقعی به SQLite: پرس‌وجوی پارامتری با جدول "
        "تایپ‌دار (ستون عددی double با NaN برای NULL، ستون "
        "متنی رشته با missing، ستون مختلط سلول)، اجرای دستور "
        "فقط با پارامتر مقید و بی‌چسباندن رشته‌ای SQL، درج "
        "جدول تراز با حالت append و replace و fail و ساخت خودکار "
        "جدول، تراکنش اتمی چنددستوری، فهرست جدول‌ها، طرحواره و "
        "اطلاعات پایگاه داده. شناسه‌ها اعتبارسنجی و نقل‌قول "
        "می‌شوند.\n"
        "مثال: db = fullfile(tempdir, 'taraz.db'); "
        "database('exec', db, 'DROP TABLE IF EXISTS items'); "
        "database('insert', db, 'items', table([1; 2], "
        "string({'a'; 'b'}), 'VariableNames', {'id', 'name'})); "
        "T = database('query', db, 'SELECT * FROM items WHERE "
        "id > ?', 1)")
    return {FNAME: (database, help_text, (-1, 2), "فایل و زمان")}
