"""Phase 926: generational GC simulator (gengc).

Deterministic trace: object i (size sizes(i)) is allocated at
step i and stays live through step deaths(i).  Young generation
is eden + survivor space; caps = [eden, survivor, old, tenure].
Allocation bump-allocates in eden; when it does not fit, a
minor GC runs first: live young objects age by one, those
reaching the tenure age -- or overflowing survivor space --
promote to the old generation, dead young bytes are reclaimed.
An object larger than eden goes straight to old.  When old
exceeds its capacity a major GC reclaims dead old objects;
still over capacity is an out-of-memory error.  No final GC.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"gengc: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"gengc: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"gengc: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"gengc: {name} متناهی است")
        return arr

    def gengc(it, a):
        if len(a) != 3:
            raise EvalError(
                "gengc سه ورودی می‌خواهد: [minor, info] = "
                "gengc(sizes, deaths, caps)")
        sizes = vector(a[0], "sizes")
        deaths = vector(a[1], "deaths")
        caps = vector(a[2], "caps")
        n = sizes.size
        if n > 100000:
            raise EvalError("gengc: اشیا بیش از اندازه‌اند")
        if deaths.size != n:
            raise EvalError("gengc: deaths هم‌طول sizes است")
        if caps.size != 4:
            raise EvalError(
                "gengc: caps چهار عضوی است: "
                "[eden, survivor, old, tenure]")
        if np.any(sizes <= 0):
            raise EvalError("gengc: اندازه‌ها مثبت‌اند")
        if np.any(deaths != np.floor(deaths)) \
                or np.any(deaths < np.arange(1, n + 1)):
            raise EvalError(
                "gengc: deaths(i) گام صحیحی دست‌کم i است "
                "(شیء در گام تولدش زنده است)")
        eden_cap, surv_cap, old_cap, tenure = caps
        if eden_cap <= 0 or surv_cap < 0 or old_cap <= 0:
            raise EvalError("gengc: ظرفیت‌ها مثبت‌اند (survivor نامنفی)")
        if tenure != int(tenure) or tenure < 1:
            raise EvalError("gengc: tenure عدد صحیح مثبت است")
        tenure = int(tenure)
        # Object record: [size, death, age, generation]
        # generation: 'eden', 'survivor', 'old', 'dead'
        objects = []
        eden_used = surv_used = old_used = 0.0
        minor = major = 0
        promoted_bytes = reclaimed_bytes = direct_old = 0.0
        peak_young = 0.0

        def major_gc(step):
            nonlocal old_used, major, reclaimed_bytes
            major += 1
            for obj in objects:
                if obj[3] == "old" and obj[1] < step:
                    obj[3] = "dead"
                    old_used -= obj[0]
                    reclaimed_bytes += obj[0]
            if old_used > old_cap:
                raise EvalError(
                    "gengc: حافظهٔ نسل پیر سرریز شد؛ پس از زباله‌"
                    "روبی بزرگ هم اشیای زنده در ظرفیت نمی‌گنجند")

        def minor_gc(step):
            nonlocal eden_used, surv_used, old_used, minor
            nonlocal promoted_bytes, reclaimed_bytes
            minor += 1
            new_surv = 0.0
            for obj in objects:
                if obj[3] not in ("eden", "survivor"):
                    continue
                if obj[1] < step:
                    obj[3] = "dead"
                    reclaimed_bytes += obj[0]
                    continue
                obj[2] += 1
                if obj[2] >= tenure \
                        or new_surv + obj[0] > surv_cap:
                    obj[3] = "old"
                    old_used += obj[0]
                    promoted_bytes += obj[0]
                else:
                    obj[3] = "survivor"
                    new_surv += obj[0]
            eden_used = 0.0
            surv_used = new_surv
            if old_used > old_cap:
                major_gc(step)

        for i in range(n):
            step = i + 1
            size = float(sizes[i])
            if size > eden_cap:
                objects.append([size, float(deaths[i]), 0, "old"])
                old_used += size
                direct_old += size
                if old_used > old_cap:
                    major_gc(step)
            else:
                if eden_used + size > eden_cap:
                    minor_gc(step)
                objects.append([size, float(deaths[i]), 0, "eden"])
                eden_used += size
            peak_young = max(peak_young, eden_used + surv_used)
        fields = ["minorGC", "majorGC", "promotedBytes",
                  "reclaimedBytes", "directOldBytes", "youngBytes",
                  "edenBytes", "survivorBytes", "oldBytes",
                  "peakYoungBytes", "nObjects"]
        row = {
            "minorGC": num(minor),
            "majorGC": num(major),
            "promotedBytes": num(promoted_bytes),
            "reclaimedBytes": num(reclaimed_bytes),
            "directOldBytes": num(direct_old),
            "youngBytes": num(eden_used + surv_used),
            "edenBytes": num(eden_used),
            "survivorBytes": num(surv_used),
            "oldBytes": num(old_used),
            "peakYoungBytes": num(peak_young),
            "nObjects": num(n),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(minor), info])

    return {
        "gengc": (
            gengc,
            "[minor, info] = gengc(sizes, deaths, caps)\n"
            "شبیه‌ساز زباله‌روب نسلی با رد قطعی: شیء i با اندازهٔ "
            "sizes(i) در گام i زاده می‌شود و تا گام deaths(i) زنده "
            "است؛ caps برابر [eden, survivor, old, tenure] است. "
            "تخصیص در eden است و چون نگنجد نخست زباله‌روبی کوچک: "
            "زنده‌های جوان یک سال پیرتر می‌شوند، رسیده‌ها به سن "
            "tenure یا سرریزشده‌ها از فضای survivor به نسل پیر "
            "ارتقا می‌یابند و مرده‌ها بازپس گرفته می‌شوند. شیء "
            "بزرگ‌تر از eden راست به نسل پیر می‌رود و سرریز نسل "
            "پیر زباله‌روبی بزرگ را می‌خواند؛ ماندن سرریز خطای "
            "کمبود حافظه است.\n"
            "مثال: [minor, info] = gengc([10 10 10 10], "
            "[4 4 4 4], [30 100 1000 2])",
            (3, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
