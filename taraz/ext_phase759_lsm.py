"""Phase 759: LSM-tree storage engine simulation (lsm).

Writes land in a sorted memtable; when it fills it flushes to an
immutable SSTable in L0.  Size-tiered compaction merges runs when
a level accumulates `fanout` tables, keeping the newest version
of each key and dropping tombstones only at the deepest level.
Reads check memtable, then L0 newest-first, then deeper levels.
The report includes the final sorted contents, per-level table
counts, flush/compaction counts and write amplification (entries
written to disk per user write), the metric LSM design trades
against read amplification.
"""
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def rowvec(xs):
        return np.array([list(xs)], dtype=float) if xs else \
            np.empty((1, 0))

    def ops_of(v):
        if isinstance(v, CellArray):
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))] if v.data else []
            out = []
            for it in items:
                t = H["text_of"](it)
                if t is None:
                    raise EvalError("lsm: هر عمل رشته است")
                out.append(t.strip())
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t.strip()]
        raise EvalError("lsm: عمل‌ها آرایهٔ سلولی رشته‌ها هستند: "
                        "{'put:a:1', 'get:a', 'del:a'}")

    TOMB = None

    def lsm(it, a):
        if len(a) not in (1, 2, 3):
            raise EvalError("lsm عمل‌ها، اندازهٔ memtable و fanout "
                            "می‌خواهد: out = lsm({'put:a:1', "
                            "'put:b:2', 'get:a'}, 2, 2)")
        ops = ops_of(a[0])
        if not ops:
            raise EvalError("lsm: دست‌کم یک عمل لازم است")
        if len(ops) > 100000:
            raise EvalError("lsm: بیش از 100000 عمل پذیرفته نمی‌شود")
        mem_cap = 4
        fanout = 2
        for idx, what in ((1, "اندازهٔ memtable"), (2, "fanout")):
            if len(a) > idx:
                try:
                    vv = float(H["scalar"](a[idx]))
                except EvalError:
                    raise EvalError(f"lsm: {what} عدد صحیح مثبت "
                                    "است") from None
                if vv != int(vv) or not 1 <= vv <= 10000:
                    raise EvalError(f"lsm: {what} میان 1 و 10000 "
                                    "است")
                if idx == 1:
                    mem_cap = int(vv)
                else:
                    fanout = int(vv)

        memtable = {}                 # key -> value or TOMB
        levels = []                   # list of levels; level = [tables]
        # Each table: dict key -> value/TOMB, plus a sequence stamp.
        seq = 0
        flushes = 0
        compactions = 0
        disk_writes = 0               # entries written to SSTables
        user_writes = 0
        get_results = []
        get_found = []
        tables_read = 0

        def merge_tables(tables, deepest):
            # tables newest-first; newest version of a key wins.
            merged = {}
            for table in reversed(tables):
                merged.update(table)
            if deepest:
                merged = {k: v for k, v in merged.items()
                          if v is not TOMB}
            return merged

        def maybe_compact():
            nonlocal compactions, disk_writes
            level = 0
            while level < len(levels) and \
                    len(levels[level]) >= fanout:
                tables = levels[level]
                levels[level] = []
                deepest = level + 1 >= len(levels) or all(
                    not levels[l] for l in range(level + 1,
                                                 len(levels)))
                merged = merge_tables(tables, deepest)
                compactions += 1
                disk_writes += len(merged)
                while len(levels) <= level + 1:
                    levels.append([])
                levels[level + 1].insert(0, merged)
                level += 1

        def flush():
            nonlocal flushes, disk_writes
            if not memtable:
                return
            while not levels:
                levels.append([])
            table = dict(sorted(memtable.items()))
            levels[0].insert(0, table)
            flushes += 1
            disk_writes += len(table)
            memtable.clear()
            maybe_compact()

        for op in ops:
            m = re.fullmatch(r"put:([^:]+):(.+)", op)
            if m:
                key, raw = m.group(1), m.group(2)
                try:
                    value = float(raw)
                except ValueError:
                    raise EvalError("lsm: مقدار put عدد است: "
                                    "'put:a:1.5'") from None
                memtable[key] = value
                user_writes += 1
                seq += 1
                if len(memtable) >= mem_cap:
                    flush()
                continue
            m = re.fullmatch(r"del:([^:]+)", op)
            if m:
                memtable[m.group(1)] = TOMB
                user_writes += 1
                seq += 1
                if len(memtable) >= mem_cap:
                    flush()
                continue
            m = re.fullmatch(r"get:([^:]+)", op)
            if m:
                key = m.group(1)
                if key in memtable:
                    v = memtable[key]
                    get_found.append(v is not TOMB)
                    get_results.append(v if v is not TOMB
                                       else float("nan"))
                    continue
                found_v = None
                seen = False
                for level in levels:
                    for table in level:   # newest first
                        tables_read += 1
                        if key in table:
                            found_v = table[key]
                            seen = True
                            break
                    if seen:
                        break
                get_found.append(seen and found_v is not TOMB)
                get_results.append(found_v if seen
                                   and found_v is not TOMB
                                   else float("nan"))
                continue
            raise EvalError(f"lsm: عمل ناشناخته '{op}'؛ صورت درست "
                            "'put:key:value' یا 'del:key' یا "
                            "'get:key' است")
        flush()

        # Final logical contents: newest version per key overall.
        final = {}
        for level in reversed(levels):
            for table in reversed(level):
                final.update(table)
        final = {k: v for k, v in final.items() if v is not TOMB}
        keys = sorted(final)
        fields = ["keys", "values", "getResults", "getFound",
                  "levelTables", "flushes", "compactions",
                  "userWrites", "diskWrites", "writeAmplification",
                  "tablesRead", "memtableSize", "fanout"]
        row = {
            "keys": CellArray([[k for k in keys]]) if keys
            else CellArray([[]]),
            "values": rowvec([final[k] for k in keys]),
            "getResults": rowvec(get_results),
            "getFound": np.array([get_found], dtype=bool)
            if get_found else np.empty((1, 0), dtype=bool),
            "levelTables": rowvec([len(l) for l in levels]),
            "flushes": num(flushes),
            "compactions": num(compactions),
            "userWrites": num(user_writes),
            "diskWrites": num(disk_writes),
            "writeAmplification": num(disk_writes / user_writes
                                      if user_writes else 0),
            "tablesRead": num(tables_read),
            "memtableSize": num(mem_cap),
            "fanout": num(fanout),
        }
        return StructArray(fields, [[row]])

    return {"lsm": (
        lsm,
        "out = lsm(ops, memtableSize, fanout)\n"
        "موتور ذخیرهٔ درخت LSM: نوشتن در memtable مرتب می‌نشیند و "
        "چون پر شود به جدول تغییرناپذیر SSTable در L0 سرازیر "
        "می‌شود؛ فشرده‌سازی اندازه‌رده‌ای (size-tiered) هرگاه سطحی "
        "fanout جدول انباشت، آن‌ها را ادغام می‌کند، تازه‌ترین نسخهٔ "
        "هر کلید را نگه می‌دارد و سنگ‌قبرها را فقط در ژرف‌ترین سطح "
        "می‌اندازد. خواندن memtable و سپس سطح‌ها را از تازه‌ترین "
        "جدول می‌جوید. خروجی محتوای پایانی مرتب، نتیجهٔ getها، شمار "
        "جدول هر سطح، شمار سرازیر و فشرده‌سازی و تقویت نوشتن "
        "(write amplification) را دارد.\n"
        "مثال: out = lsm({'put:a:1', 'put:b:2', 'put:c:3', "
        "'put:a:9', 'get:a', 'del:b', 'get:b'}, 2, 2);",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
