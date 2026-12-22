"""Phase 912: Robin Hood hashing (robinhoodhash).

Open addressing with linear probing, but insertion keeps probe
distances balanced: a travelling key that has probed farther
than the occupant of a slot swaps with it (take from the rich,
give to the poor), so displacement variance stays tiny and
lookups can stop early.  Keys are integers, home slot is
key mod capacity; info.table shows the final layout (NaN for
empty slots) with max/mean displacement.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def int_vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(
                f"robinhoodhash: {name} بردار عدد صحیح است")
        arr = np.asarray(H["as_array"](value), dtype=float)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(
                    f"robinhoodhash: {name} مختلط نیست")
            arr = arr.real
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(
                f"robinhoodhash: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)) \
                or np.any(arr != np.floor(arr)) \
                or np.any(np.abs(arr) > 2 ** 53):
            raise EvalError(
                f"robinhoodhash: {name} عددهای صحیح متناهی است")
        return [int(v) for v in arr]

    def robinhoodhash(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "robinhoodhash دو یا سه ورودی می‌خواهد: "
                "[found, info] = robinhoodhash(keys, queries, "
                "capacity)")
        keys = int_vector(a[0], "keys")
        queries = int_vector(a[1], "queries")
        if len(keys) > 200000 or len(queries) > 200000:
            raise EvalError(
                "robinhoodhash: ورودی بیش از اندازه است")
        unique = len(set(keys))
        capacity = 1
        while capacity <= 2 * unique:
            capacity *= 2
        if len(a) == 3:
            raw = int_vector(a[2], "capacity")
            if len(raw) != 1 or raw[0] <= unique \
                    or raw[0] > 4000000:
                raise EvalError(
                    "robinhoodhash: capacity از شمار کلیدهای "
                    "یکتا بزرگ‌تر است تا خانهٔ خالی بماند")
            capacity = raw[0]
        table = [None] * capacity
        disp = [0] * capacity
        inserted = 0
        for key in keys:
            cur_key = key
            cur_disp = 0
            slot = key % capacity
            while True:
                if table[slot] is None:
                    table[slot] = cur_key
                    disp[slot] = cur_disp
                    inserted += 1
                    break
                if table[slot] == cur_key:
                    break  # duplicate: already stored
                if disp[slot] < cur_disp:
                    # Robin Hood swap: the poorer traveller
                    # takes the slot, the rich occupant travels.
                    table[slot], cur_key = cur_key, table[slot]
                    disp[slot], cur_disp = cur_disp, disp[slot]
                slot = (slot + 1) % capacity
                cur_disp += 1
        found = []
        for q in queries:
            slot = q % capacity
            dist = 0
            hit = 0.0
            while table[slot] is not None and disp[slot] >= dist:
                if table[slot] == q:
                    hit = 1.0
                    break
                slot = (slot + 1) % capacity
                dist += 1
            found.append(hit)
        displacements = [disp[i] for i in range(capacity)
                         if table[i] is not None]
        fields = ["table", "capacity", "loadFactor",
                  "maxDisplacement", "meanDisplacement", "nKeys",
                  "nDuplicates"]
        row = {
            "table": np.array(
                [[float(v) if v is not None else np.nan
                  for v in table]]),
            "capacity": num(capacity),
            "loadFactor": num(inserted / capacity),
            "maxDisplacement": num(max(displacements)),
            "meanDisplacement": num(
                sum(displacements) / len(displacements)),
            "nKeys": num(inserted),
            "nDuplicates": num(len(keys) - inserted),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([found], dtype=float), info])

    return {
        "robinhoodhash": (
            robinhoodhash,
            "[found, info] = robinhoodhash(keys, queries, capacity)\n"
            "درهم‌سازی رابین‌هود: نشانی‌دهی باز با کاوش خطی، اما "
            "درج فاصله‌های کاوش را متوازن نگه می‌دارد؛ کلید مسافری "
            "که از ساکن خانه دورتر کاویده باشد جایش را با او عوض "
            "می‌کند (از غنی بگیر و به فقیر بده) تا پراکندگی جابه‌جایی "
            "ناچیز بماند. کلیدها صحیح‌اند و خانهٔ آغازین key mod "
            "capacity است؛ info چیدمان پایانی جدول (NaN خانهٔ خالی) "
            "و بیشینه و میانگین جابه‌جایی را دارد.\n"
            "مثال: [found, info] = robinhoodhash([8 1 16], "
            "[16 2 8], 8)",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
