"""Phase 595: excelio -- multi-sheet Excel .xlsx read/write.

Stronger than the core single-sheet xlsx support: workbooks with
several sheets (a struct whose fields are sheets, each a table,
cell array or matrix), shared strings, typed cells (number,
string, boolean, date as Excel serial with a date style), formula
cells, a bold header row with freeze panes, auto-filter and column
widths; reading by sheet name or index, A1 ranges, sheet listing,
and table reconstruction with type inference.  Modes:
excelio('write', path, sheets), excelio('read', path [, sheet]),
excelio('sheets', path), excelio('info', path).
"""
import datetime as _dt
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
RNS = ("http://schemas.openxmlformats.org/officeDocument/2006/"
       "relationships")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StringArray = H["StringArray"]
    TableArray = H["TableArray"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    FNAME = "excelio"
    _EXCEL_EPOCH = _dt.datetime(1899, 12, 30)

    def num(x):
        return np.array([[float(x)]])

    def col_letters(j):
        s = ""
        j += 1
        while j:
            j, r = divmod(j - 1, 26)
            s = chr(65 + r) + s
        return s

    def col_index(letters):
        n = 0
        for ch in letters:
            n = n * 26 + (ord(ch.upper()) - 64)
        return n - 1

    def parse_a1(ref):
        m = re.fullmatch(r"([A-Za-z]+)(\d+)", ref.strip())
        if not m:
            raise EvalError(f"{FNAME}: مرجع خانهٔ {ref!r} به "
                            "صورت A1 نیست")
        return int(m.group(2)) - 1, col_index(m.group(1))

    def datenum_to_serial(x):
        # MATLAB datenum 719529 = 1970-01-01; Excel serial for
        # 1970-01-01 is 25569 (with the 1900 leap-year bug baked
        # into the 1899-12-30 epoch for dates after 1900-03-01).
        return x - 693960

    def serial_to_datenum(s):
        return s + 693960

    # ---------------- writing ----------------
    def sheet_rows(value, sheet_name):
        """-> (header or None, rows of typed values).  Values:
        float/str/bool/None/('date', serial)/('formula', text)."""
        if isinstance(value, TableArray):
            header = list(value.names)
            columns = []
            for name, col in zip(value.names, value.cols):
                kind = type(col).__name__
                if type(col) is np.ndarray:
                    if col.shape[1] != 1:
                        raise EvalError(
                            f"{FNAME}: متغیر {name} در برگهٔ "
                            f"{sheet_name} باید یک ستون باشد")
                    if col.dtype == bool:
                        columns.append([bool(v)
                                        for v in col.ravel()])
                    elif np.iscomplexobj(col):
                        raise EvalError(f"{FNAME}: متغیر مختلط "
                                        f"{name} اکسل نمی‌شود")
                    else:
                        columns.append(
                            [None if v != v else float(v)
                             for v in col.ravel()])
                elif isinstance(col, StringArray):
                    columns.append([row[0] for row in col.data])
                elif kind == "DateTimeArray":
                    columns.append(
                        [None if row[0] != row[0] else
                         ("date", datenum_to_serial(row[0]))
                         for row in col.data])
                elif isinstance(col, CellArray):
                    columns.append([cell_value(row[0])
                                    for row in col.data])
                else:
                    raise EvalError(f"{FNAME}: متغیر {name} از "
                                    f"نوع {kind} اکسل نمی‌شود")
            rows = [[columns[j][i] for j in range(len(columns))]
                    for i in range(value.height)]
            return header, rows
        if isinstance(value, CellArray):
            rows = [[cell_value(value.data[i][j])
                     for j in range(value.shape[1])]
                    for i in range(value.shape[0])]
            return None, rows
        if type(value) is np.ndarray:
            if value.ndim > 2 or np.iscomplexobj(value):
                raise EvalError(f"{FNAME}: برگهٔ {sheet_name} "
                                "ماتریس حقیقی دوبعدی باشد")
            rows = [[None if v != v else float(v) for v in row]
                    for row in value]
            return None, rows
        raise EvalError(f"{FNAME}: برگهٔ {sheet_name} جدول یا "
                        "سلول یا ماتریس باشد")

    def cell_value(v):
        t = text_of(v)
        if t is not None:
            if t.startswith("="):
                return ("formula", t[1:])
            return t
        if type(v) is np.ndarray:
            if v.size == 0:
                return None
            if v.size == 1:
                if v.dtype == bool:
                    return bool(v.item())
                x = float(v.item())
                return None if x != x else x
        if isinstance(v, StringArray) and v.size == 1:
            return v.data[0][0]
        raise EvalError(f"{FNAME}: خانهٔ سلولی اسکالر یا رشته "
                        "باشد")

    def write_workbook(path, sheets):
        """sheets: [(name, header, rows)]"""
        shared, shared_index = [], {}

        def shared_id(s):
            if s not in shared_index:
                shared_index[s] = len(shared)
                shared.append(s)
            return shared_index[s]

        sheet_xmls = []
        for name, header, rows in sheets:
            all_rows = ([header] if header else []) + rows
            widths = [0] * max([len(r) for r in all_rows] + [0])
            body = []
            for i, row in enumerate(all_rows):
                cells = []
                for j, v in enumerate(row):
                    ref = f"{col_letters(j)}{i + 1}"
                    style = ""
                    if header and i == 0:
                        style = ' s="1"'  # bold header
                    if v is None:
                        continue
                    if isinstance(v, bool):
                        cells.append(
                            f'<c r="{ref}" t="b"{style}>'
                            f'<v>{1 if v else 0}</v></c>')
                        widths[j] = max(widths[j], 5)
                    elif isinstance(v, tuple) and v[0] == "date":
                        cells.append(
                            f'<c r="{ref}" s="2">'
                            f'<v>{v[1]!r}</v></c>')
                        widths[j] = max(widths[j], 12)
                    elif isinstance(v, tuple) \
                            and v[0] == "formula":
                        cells.append(
                            f'<c r="{ref}"><f>'
                            f'{xml_escape(v[1])}</f></c>')
                        widths[j] = max(widths[j], 10)
                    elif isinstance(v, (int, float)):
                        if v != v:
                            continue
                        if v in (float("inf"), float("-inf")):
                            raise EvalError(
                                f"{FNAME}: اکسل Inf ندارد")
                        cells.append(
                            f'<c r="{ref}"{style}>'
                            f'<v>{float(v)!r}</v></c>')
                        widths[j] = max(widths[j],
                                        len(f"{v:.6g}"))
                    else:
                        s = str(v)
                        cells.append(
                            f'<c r="{ref}" t="s"{style}>'
                            f'<v>{shared_id(s)}</v></c>')
                        widths[j] = max(widths[j], len(s))
                body.append(f'<row r="{i + 1}">'
                            + "".join(cells) + "</row>")
            cols_xml = ""
            if widths:
                cols_xml = "<cols>" + "".join(
                    f'<col min="{j + 1}" max="{j + 1}" '
                    f'width="{min(60, max(8, w + 2))}" '
                    'customWidth="1"/>'
                    for j, w in enumerate(widths)) + "</cols>"
            freeze = ('<sheetViews><sheetView workbookViewId="0">'
                      '<pane ySplit="1" topLeftCell="A2" '
                      'activePane="bottomLeft" state="frozen"/>'
                      '</sheetView></sheetViews>') if header else ""
            autofilter = ""
            if header and rows:
                last = f"{col_letters(len(header) - 1)}" \
                       f"{len(rows) + 1}"
                autofilter = f'<autoFilter ref="A1:{last}"/>'
            sheet_xmls.append(
                '<?xml version="1.0" encoding="UTF-8" '
                'standalone="yes"?>\n'
                f'<worksheet xmlns="{NS}">{freeze}{cols_xml}'
                "<sheetData>" + "".join(body) + "</sheetData>"
                + autofilter + "</worksheet>")

        shared_xml = (
            '<?xml version="1.0" encoding="UTF-8" '
            'standalone="yes"?>\n'
            f'<sst xmlns="{NS}" count="{len(shared)}" '
            f'uniqueCount="{len(shared)}">'
            + "".join(f'<si><t xml:space="preserve">'
                      f'{xml_escape(s)}</t></si>' for s in shared)
            + "</sst>")
        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" '
            'standalone="yes"?>\n'
            f'<styleSheet xmlns="{NS}">'
            '<fonts count="2"><font><sz val="11"/><name '
            'val="Calibri"/></font><font><b/><sz val="11"/>'
            '<name val="Calibri"/></font></fonts>'
            '<fills count="2"><fill><patternFill '
            'patternType="none"/></fill><fill><patternFill '
            'patternType="gray125"/></fill></fills>'
            '<borders count="1"><border/></borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" '
            'fillId="0" borderId="0"/></cellStyleXfs>'
            '<cellXfs count="3">'
            '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" '
            'xfId="0"/>'
            '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" '
            'xfId="0" applyFont="1"/>'
            '<xf numFmtId="14" fontId="0" fillId="0" borderId="0" '
            'xfId="0" applyNumberFormat="1"/>'
            '</cellXfs></styleSheet>')
        workbook_xml = (
            '<?xml version="1.0" encoding="UTF-8" '
            'standalone="yes"?>\n'
            f'<workbook xmlns="{NS}" xmlns:r="{RNS}"><sheets>'
            + "".join(
                f'<sheet name="{xml_escape(name)}" '
                f'sheetId="{i + 1}" r:id="rId{i + 1}"/>'
                for i, (name, _h, _r) in enumerate(sheets))
            + "</sheets></workbook>")
        wb_rels = (
            '<?xml version="1.0" encoding="UTF-8" '
            'standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.'
            'org/package/2006/relationships">'
            + "".join(
                f'<Relationship Id="rId{i + 1}" Type="{RNS}/'
                f'worksheet" Target="worksheets/sheet{i + 1}.xml"/>'
                for i in range(len(sheets)))
            + f'<Relationship Id="rId{len(sheets) + 1}" '
              f'Type="{RNS}/sharedStrings" '
              'Target="sharedStrings.xml"/>'
            + f'<Relationship Id="rId{len(sheets) + 2}" '
              f'Type="{RNS}/styles" Target="styles.xml"/>'
              "</Relationships>")
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" '
            'standalone="yes"?>\n'
            '<Types xmlns="http://schemas.openxmlformats.org/'
            'package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/'
            'vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/'
            'xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType='
            '"application/vnd.openxmlformats-officedocument.'
            'spreadsheetml.sheet.main+xml"/>'
            + "".join(
                f'<Override PartName="/xl/worksheets/sheet'
                f'{i + 1}.xml" ContentType="application/vnd.'
                'openxmlformats-officedocument.spreadsheetml.'
                'worksheet+xml"/>'
                for i in range(len(sheets)))
            + '<Override PartName="/xl/sharedStrings.xml" '
              'ContentType="application/vnd.openxmlformats-'
              'officedocument.spreadsheetml.sharedStrings+xml"/>'
              '<Override PartName="/xl/styles.xml" '
              'ContentType="application/vnd.openxmlformats-'
              'officedocument.spreadsheetml.styles+xml"/>'
              "</Types>")
        rels = (
            '<?xml version="1.0" encoding="UTF-8" '
            'standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.'
            'org/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{RNS}/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>')
        try:
            with zipfile.ZipFile(path, "w",
                                 zipfile.ZIP_DEFLATED) as z:
                z.writestr("[Content_Types].xml", content_types)
                z.writestr("_rels/.rels", rels)
                z.writestr("xl/workbook.xml", workbook_xml)
                z.writestr("xl/_rels/workbook.xml.rels", wb_rels)
                z.writestr("xl/sharedStrings.xml", shared_xml)
                z.writestr("xl/styles.xml", styles_xml)
                for i, xml in enumerate(sheet_xmls):
                    z.writestr(f"xl/worksheets/sheet{i + 1}.xml",
                               xml)
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل نوشته نشد: {path} "
                            f"({e.strerror or e})") from None
        return os.path.getsize(path)

    # ---------------- reading ----------------
    def open_workbook(path):
        try:
            z = zipfile.ZipFile(path)
        except FileNotFoundError:
            raise EvalError(f"{FNAME}: فایل پیدا نشد: {path}") \
                from None
        except (zipfile.BadZipFile, OSError) as e:
            raise EvalError(f"{FNAME}: فایل اکسل خوانده نشد: "
                            f"{path} ({e})") from None
        names = set(z.namelist())
        if "xl/workbook.xml" not in names:
            z.close()
            raise EvalError(f"{FNAME}: {path} فایل xlsx نیست")
        rels = {}
        if "xl/_rels/workbook.xml.rels" in names:
            root = ET.fromstring(
                z.read("xl/_rels/workbook.xml.rels"))
            for rel in root:
                rels[rel.get("Id")] = rel.get("Target")
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        sheets = []
        for sh in wb.iter(f"{{{NS}}}sheet"):
            rid = sh.get(f"{{{RNS}}}id")
            target = rels.get(rid, "worksheets/sheet1.xml")
            target = target.lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            sheets.append((sh.get("name"), target))
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{{{NS}}}si"):
                shared.append("".join(
                    t.text or "" for t in si.iter(f"{{{NS}}}t")))
        date_styles = set()
        if "xl/styles.xml" in names:
            root = ET.fromstring(z.read("xl/styles.xml"))
            xfs = root.find(f"{{{NS}}}cellXfs")
            if xfs is not None:
                for i, xf in enumerate(xfs):
                    fmt = int(xf.get("numFmtId", "0"))
                    if fmt in (14, 15, 16, 17, 22, 27, 30, 36,
                               45, 46, 47, 50, 57) or fmt >= 164:
                        date_styles.add(i)
        return z, sheets, shared, date_styles

    def read_sheet(z, target, shared, date_styles):
        """-> rectangular rows of float/str/bool/None/('date', x)/
        ('formula', text, cached)."""
        try:
            root = ET.fromstring(z.read(target))
        except KeyError:
            raise EvalError(f"{FNAME}: برگهٔ {target} در فایل "
                            "نیست") from None
        cells = {}
        max_row = max_col = -1
        for c in root.iter(f"{{{NS}}}c"):
            ref = c.get("r", "")
            m = re.fullmatch(r"([A-Za-z]+)(\d+)", ref)
            if not m:
                continue
            r, col = int(m.group(2)) - 1, col_index(m.group(1))
            ctype = c.get("t", "n")
            style = c.get("s")
            formula = c.find(f"{{{NS}}}f")
            v_elem = c.find(f"{{{NS}}}v")
            is_elem = c.find(f"{{{NS}}}is")
            if formula is not None:
                cached = None
                if v_elem is not None and v_elem.text is not None:
                    cached = float(v_elem.text) \
                        if ctype != "str" else v_elem.text
                value = ("formula", formula.text or "", cached)
            elif ctype == "s":
                idx = int(v_elem.text) if v_elem is not None \
                    and v_elem.text else 0
                value = shared[idx] if idx < len(shared) else ""
            elif ctype == "inlineStr":
                value = "".join(t.text or "" for t in
                                is_elem.iter(f"{{{NS}}}t")) \
                    if is_elem is not None else ""
            elif ctype == "b":
                value = bool(int(v_elem.text)) \
                    if v_elem is not None and v_elem.text else False
            elif ctype in ("str", "e"):
                value = v_elem.text if v_elem is not None else ""
            elif v_elem is None or v_elem.text is None:
                value = None
            else:
                value = float(v_elem.text)
                if style is not None \
                        and int(style) in date_styles:
                    value = ("date", serial_to_datenum(value))
            cells[(r, col)] = value
            max_row, max_col = max(max_row, r), max(max_col, col)
        return [[cells.get((r, c)) for c in range(max_col + 1)]
                for r in range(max_row + 1)]

    def rows_to_table(rows, header):
        if not rows:
            return TableArray([], [])
        if header:
            names_raw, data = rows[0], rows[1:]
        else:
            names_raw = [f"Var{k + 1}" for k in range(len(rows[0]))]
            data = rows
        taken, names = set(), []
        for raw in names_raw:
            name = re.sub(r"[^A-Za-z0-9_]", "_", str(raw or "Var"))
            if not name or not name[0].isalpha():
                name = "x" + name
            base, k = name[:63], 1
            name = base
            while name in taken:
                k += 1
                name = f"{base}_{k}"
            taken.add(name)
            names.append(name)
        cols = []
        width = len(names)
        for j in range(width):
            cells = [r[j] if j < len(r) else None for r in data]
            present = [c for c in cells if c is not None]
            if present and all(isinstance(c, bool)
                               for c in present):
                cols.append(np.array(
                    [[bool(c)] for c in cells], dtype=bool))
            elif present and all(
                    isinstance(c, (int, float))
                    and not isinstance(c, bool) for c in present):
                cols.append(np.array(
                    [[np.nan if c is None else float(c)]
                     for c in cells], dtype=float))
            elif present and all(isinstance(c, tuple)
                                 and c[0] == "date"
                                 for c in present):
                cols.append(np.array(
                    [[np.nan if c is None else c[1]]
                     for c in cells], dtype=float))
            else:
                cols.append(StringArray(
                    [[None if c is None else
                      c[1] if isinstance(c, tuple)
                      and c[0] == "formula" else
                      str(c)] for c in cells]))
        return TableArray(names, cols)

    def rows_to_cell(rows):
        grid = []
        for row in rows:
            out = []
            for v in row:
                if v is None:
                    out.append(H["empty_array"]())
                elif isinstance(v, bool):
                    out.append(H["logical_scalar"](v))
                elif isinstance(v, tuple) and v[0] == "formula":
                    out.append("=" + v[1])
                elif isinstance(v, tuple) and v[0] == "date":
                    out.append(num(v[1]))
                elif isinstance(v, (int, float)):
                    out.append(num(v))
                else:
                    out.append(str(v))
            grid.append(out)
        return CellArray(grid) if grid else CellArray([])

    def make_info(path, mode, sheet_dims):
        rows = [{"name": n, "rows": num(r), "cols": num(c)}
                for n, r, c in sheet_dims]
        fields = ["name", "rows", "cols"]
        sheets_struct = StructArray(fields, [rows]) if rows else \
            StructArray(fields, [])
        info_fields = ["file", "mode", "bytes", "sheets"]
        return StructArray(info_fields, [[{
            "file": path, "mode": mode,
            "bytes": num(os.path.getsize(path))
            if os.path.exists(path) else num(0),
            "sheets": sheets_struct}]])

    def excelio(it, a):
        if len(a) < 2 or text_of(a[0]) is None or \
                text_of(a[0]).lower() not in (
                    "write", "read", "sheets", "info"):
            raise EvalError(
                f"{FNAME} حالت می‌خواهد: excelio('write', path, "
                "sheets) یا excelio('read', path) یا "
                "excelio('sheets', path)")
        mode = text_of(a[0]).lower()
        path = text_of(a[1])
        if path is None:
            raise EvalError(f"{FNAME}: نام فایل رشته است")
        if mode == "write":
            if len(a) < 3:
                raise EvalError(f"{FNAME}: write برگه‌ها را "
                                "می‌خواهد")
            value = a[2]
            if isinstance(value, StructArray) and value.size == 1:
                d = value.data[0][0]
                sheet_values = [(f, d[f]) for f in value.fields]
            else:
                sheet_values = [("Sheet1", value)]
            sheets = []
            for name, v in sheet_values:
                if not re.fullmatch(r"[^\\/?*\[\]:]{1,31}", name):
                    raise EvalError(f"{FNAME}: نام برگهٔ {name!r} "
                                    "نامعتبر است")
                header, rows = sheet_rows(v, name)
                sheets.append((name, header, rows))
            n = write_workbook(path, sheets)
            dims = [(name, len(rows) + (1 if header else 0),
                     len(header) if header else
                     max([len(r) for r in rows] + [0]))
                    for name, header, rows in sheets]
            info = make_info(path, mode, dims)
            return H["multi_out"](it, [num(n), info])

        z, sheets, shared, date_styles = open_workbook(path)
        try:
            if mode == "sheets":
                names = CellArray([[n for n, _t in sheets]])
                dims = []
                for name, target in sheets:
                    rows = read_sheet(z, target, shared,
                                      date_styles)
                    dims.append((name, len(rows),
                                 max([len(r) for r in rows]
                                     + [0])))
                info = make_info(path, mode, dims)
                return H["multi_out"](it, [names, info])
            opts = H["name_value"](
                FNAME, a[3:] if len(a) > 3 else [],
                ["Range", "Mode", "Header"])
            sheet_sel = a[2] if len(a) > 2 else None
            if sheet_sel is None:
                name, target = sheets[0]
            elif text_of(sheet_sel) is not None:
                want = text_of(sheet_sel)
                match = [(n, t) for n, t in sheets if n == want]
                if not match:
                    raise EvalError(
                        f"{FNAME}: برگهٔ {want!r} نیست؛ برگه‌ها: "
                        + ", ".join(n for n, _t in sheets))
                name, target = match[0]
            else:
                try:
                    idx = int(H["scalar"](sheet_sel))
                except EvalError:
                    raise EvalError(f"{FNAME}: برگه نام یا شماره "
                                    "است") from None
                if not 1 <= idx <= len(sheets):
                    raise EvalError(f"{FNAME}: برگهٔ شمارهٔ {idx} "
                                    "نیست")
                name, target = sheets[idx - 1]
            rows = read_sheet(z, target, shared, date_styles)
            dims = [(name, len(rows),
                     max([len(r) for r in rows] + [0]))]
            info = make_info(path, mode, dims)
            if mode == "info":
                all_dims = []
                for n2, t2 in sheets:
                    r2 = read_sheet(z, t2, shared, date_styles)
                    all_dims.append(
                        (n2, len(r2),
                         max([len(r) for r in r2] + [0])))
                info = make_info(path, mode, all_dims)
                return H["multi_out"](it, [info, info])
            if "Range" in opts:
                ref = text_of(opts["Range"])
                if ref is None or ":" not in ref:
                    raise EvalError(f"{FNAME}: Range به صورت "
                                    "'B2:D5' است")
                lo, hi = ref.split(":", 1)
                r1, c1 = parse_a1(lo)
                r2, c2 = parse_a1(hi)
                rows = [row[c1:c2 + 1] for row in rows[r1:r2 + 1]]
            out_mode = (text_of(opts.get("Mode", "table"))
                        or "").lower()
            header = True
            if "Header" in opts:
                v = opts["Header"]
                if type(v) is not np.ndarray or v.size != 1:
                    raise EvalError(f"{FNAME}: Header منطقی است")
                header = bool(v.item())
            if out_mode == "table":
                value = rows_to_table(rows, header)
            elif out_mode == "cell":
                value = rows_to_cell(rows)
            elif out_mode == "matrix":
                value = np.array(
                    [[np.nan if not isinstance(v, (int, float))
                      or isinstance(v, bool) else float(v)
                      for v in row] for row in rows], dtype=float) \
                    if rows else np.empty((0, 0))
            else:
                raise EvalError(f"{FNAME}: Mode خواندن یکی از "
                                "'table' و 'cell' و 'matrix' است")
            return H["multi_out"](it, [value, info])
        finally:
            z.close()

    help_text = (
        "[T, info] = excelio('read', path, sheet) | [n, info] = "
        "excelio('write', path, sheets) | names = "
        "excelio('sheets', path)\n"
        "اکسل xlsx چندبرگی، قوی‌تر از پشتیبانی تک‌برگی هسته: "
        "ساختار برگه‌ها که هر فیلدش جدول یا سلول یا ماتریس است، "
        "رشتهٔ اشتراکی، خانهٔ تایپ‌دار (عدد و رشته و منطقی و "
        "تاریخ با سبک تاریخ و فرمول با پیشوند =)، سرستون پررنگ "
        "با freeze و auto-filter و پهنای ستون؛ خواندن با نام یا "
        "شمارهٔ برگه، بازهٔ A1 مانند 'B2:D5'، خروجی جدول با "
        "استنتاج نوع یا سلول یا ماتریس و فهرست برگه‌ها با "
        "ابعادشان در info.\n"
        "مثال: sheets = struct('data', table([1; 2], "
        "[\"a\"; \"b\"], 'VariableNames', {'id', 's'})); "
        "excelio('write', fullfile(tempdir, 'taraz.xlsx'), "
        "sheets); T = excelio('read', fullfile(tempdir, "
        "'taraz.xlsx'), 'data')")
    return {FNAME: (excelio, help_text, (-1, 2), "فایل و زمان")}
