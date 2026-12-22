"""Phase 230: per-column summary statistics of a CSV file.

The first row is the header. A column is numeric when every
non-missing cell parses as a number (empty, NA, NaN and null are
missing); other columns are reported as text columns in info and
excluded from the table. Each table row is
[columnIndex count missing mean std min q1 median q3 max]
with the sample standard deviation (n-1) and linear-interpolation
quartiles, matching MATLAB's std and prctile conventions."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    import csv as _csv

    _MISSING = {"", "na", "n/a", "nan", "null", "none", "."}

    def csvsummary(it, a):
        if len(a) < 1:
            raise EvalError(
                "csvsummary یک ورودی می‌خواهد: "
                "[tbl, info] = csvsummary(path, 'Delimiter', ',')")
        path = H["text_of"](a[0])
        if path is None or not path.strip():
            raise EvalError("csvsummary: مسیر فایل رشتهٔ ناتهی است")
        opts = H["name_value"]("csvsummary", list(a[1:]),
                               ["Delimiter"]) if len(a) > 1 else {}
        delim = ","
        if "Delimiter" in opts:
            delim = H["text_of"](opts["Delimiter"])
            if delim is None or len(delim) != 1:
                raise EvalError(
                    "csvsummary: Delimiter یک نویسه است؛ مثل ';' "
                    "یا '\\t'")
            delim = {"\\t": "\t"}.get(delim, delim)
        try:
            with open(path, newline="", encoding="utf-8-sig") as fh:
                rows = [row for row in _csv.reader(fh, delimiter=delim)
                        if row and any(c.strip() for c in row)]
        except OSError as e:
            raise EvalError(
                f"csvsummary: فایل خوانده نشد: {path} ({e.strerror})")
        except UnicodeDecodeError:
            raise EvalError(
                f"csvsummary: فایل {path} متن UTF-8 نیست")
        if len(rows) < 2:
            raise EvalError(
                "csvsummary: فایل دست‌کم سطر سرستون و یک سطر داده "
                "می‌خواهد")
        header = [c.strip() for c in rows[0]]
        ncols = len(header)
        if any(not h for h in header):
            raise EvalError("csvsummary: سرستون تهی در فایل هست")
        if len(set(header)) != ncols:
            raise EvalError("csvsummary: نام ستون تکراری در فایل هست")
        data = rows[1:]
        for i, row in enumerate(data, 2):
            if len(row) != ncols:
                raise EvalError(
                    f"csvsummary: سطر {i} {len(row)} خانه دارد و "
                    f"سرستون {ncols} ستون؛ فایل ناهموار است")
        tbl_rows, numeric_cols, text_cols = [], [], []
        for j in range(ncols):
            values, missing, numeric = [], 0, True
            for row in data:
                cell = row[j].strip()
                if cell.lower() in _MISSING:
                    missing += 1
                    continue
                try:
                    values.append(float(cell))
                except ValueError:
                    numeric = False
                    break
            if not numeric or not values:
                text_cols.append(j + 1)
                continue
            numeric_cols.append(j + 1)
            v = np.array(values)
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            tbl_rows.append([
                j + 1, len(v), missing, float(v.mean()),
                float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                float(v.min()), float(q1), float(med), float(q3),
                float(v.max())])
        if not tbl_rows:
            raise EvalError(
                "csvsummary: هیچ ستون عددی در فایل نیست")
        info = H["StructArray"](
            ["names", "nRows", "nCols", "numericCols", "textCols",
             "columns"],
            [[{"names": H["CellArray"]([[h for h in header]]),
               "nRows": np.array([[float(len(data))]]),
               "nCols": np.array([[float(ncols)]]),
               "numericCols": np.array([numeric_cols], dtype=float),
               "textCols": np.array([text_cols], dtype=float)
               if text_cols else H["empty_array"](),
               "columns": "col count missing mean std min q1 "
                          "median q3 max"}]])
        return H["multi_out"](
            it, [np.array(tbl_rows, dtype=float), info])

    help_text = (
        "[tbl, info] = csvsummary(path, 'Delimiter', ',')\n"
        "خلاصهٔ آماری ستون‌های عددی CSV: سطر نخست سرستون است و "
        "ستونی عددی شمرده می‌شود که هر خانهٔ نامفقودش عدد باشد "
        "(تهی و NA و NaN و null مفقودند)؛ ستون متنی در info "
        "گزارش و از جدول کنار گذاشته می‌شود. هر سطر tbl برابر "
        "[شمارهٔ ستون، شمار، مفقود، میانگین، انحراف معیار نمونه، "
        "کمینه، چارک اول، میانه، چارک سوم، بیشینه] با درون‌یابی "
        "خطی چارک‌هاست و info نام ستون‌ها، شمار سطر و ستون و "
        "شمارهٔ ستون‌های عددی و متنی را دارد. فایل ناهموار یا "
        "بی‌ستون‌عددی خطای روشن می‌دهد. خروجی تکی همان tbl است.\n"
        "مثال: fid = fopen('tmp_csv.csv', 'w'); "
        "fprintf(fid, 'a,b\\n1,2\\n3,4\\n'); fclose(fid); "
        "[tbl, info] = csvsummary('tmp_csv.csv')")
    return {"csvsummary": (csvsummary, help_text, (-1, 2),
                           "فایل و زمان")}
