"""Phase 994: roadmap generator (roadmapgen).

Each item is 'phase|title|status|targetVersion' with status
done/in-progress/planned/blocked.  Items are ordered by target
version (numeric semver, so 1.10 follows 1.9), then phase number;
progress is the plain done fraction and the next milestone is
the first unfinished item in that order.
"""
import re

_STATUS = {"done": "انجام‌شده", "in-progress": "در جریان",
           "planned": "برنامه‌ریزی‌شده", "blocked": "مسدود"}
_ALIAS = {"in_progress": "in-progress", "doing": "in-progress",
          "todo": "planned", "complete": "done",
          "completed": "done"}
_SEMVER = re.compile(
    r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z.-]+))?$")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

    def num(x):
        return np.array([[float(x)]])

    def texts(value):
        text = H["text_of"](value)
        if text is not None:
            return [text]
        if isinstance(value, CellArray):
            out = []
            for item in value.flat_column_major():
                t = H["text_of"](item)
                if t is None:
                    raise EvalError(
                        "roadmapgen: ورودی‌ها فهرست متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("roadmapgen: ورودی‌ها فهرست متنی‌اند")

    def roadmapgen(it, a):
        if len(a) != 1:
            raise EvalError(
                "roadmapgen یک ورودی می‌خواهد: "
                "[md, info] = roadmapgen(items)")
        items = texts(a[0])
        if not items or len(items) > 10000:
            raise EvalError(
                "roadmapgen: فهرست موردها ناتهی و محدود است")
        rows, phases = [], set()
        for entry in items:
            parts = [p.strip() for p in entry.split("|")]
            if len(parts) != 4 or not all(parts):
                raise EvalError(
                    "roadmapgen: قالب هر مورد "
                    "'phase|title|status|targetVersion' است: "
                    + entry[:50])
            phase_s, title, status, target = parts
            if not re.match(r"^[1-9]\d*$", phase_s):
                raise EvalError(
                    "roadmapgen: شمارهٔ فاز عدد صحیح مثبت است: "
                    + phase_s)
            phase = int(phase_s)
            if phase in phases:
                raise EvalError(
                    f"roadmapgen: فاز {phase} تکراری است")
            phases.add(phase)
            status = _ALIAS.get(status.lower(), status.lower())
            if status not in _STATUS:
                raise EvalError(
                    "roadmapgen: وضعیت یکی از done و in-progress "
                    "و planned و blocked است: " + status)
            m = _SEMVER.match(target)
            if not m:
                raise EvalError(
                    "roadmapgen: نسخهٔ هدف معنایی است: " + target)
            vkey = (int(m.group(1)), int(m.group(2)),
                    int(m.group(3)), 0 if m.group(4) else 1)
            rows.append((vkey, phase, title, status,
                         target.lstrip("v")))
        rows.sort(key=lambda r: (r[0], r[1]))
        counts = {s: sum(1 for r in rows if r[3] == s)
                  for s in _STATUS}
        pct = 100.0 * counts["done"] / len(rows)
        nxt = next((r for r in rows if r[3] != "done"), None)
        out = ["# نقشهٔ راه", "",
               f"پیشرفت: {counts['done']} از {len(rows)} "
               f"({pct:.1f}٪)", "",
               "| فاز | عنوان | وضعیت | نسخهٔ هدف |",
               "| --- | --- | --- | --- |"]
        for _v, phase, title, status, target in rows:
            out.append(
                f"| {phase} | {title.replace('|', chr(92)+'|')} "
                f"| {_STATUS[status]} | {target} |")
        md = "\n".join(out) + "\n"
        fields = ["nTotal", "nDone", "nInProgress", "nPlanned",
                  "nBlocked", "progressPct", "nextPhase",
                  "nextTitle", "nextTarget", "blockedTitles"]
        row = {
            "nTotal": num(len(rows)), "nDone": num(counts["done"]),
            "nInProgress": num(counts["in-progress"]),
            "nPlanned": num(counts["planned"]),
            "nBlocked": num(counts["blocked"]),
            "progressPct": num(pct),
            "nextPhase": num(nxt[1] if nxt else 0),
            "nextTitle": nxt[2] if nxt else "",
            "nextTarget": nxt[4] if nxt else "",
            "blockedTitles": CellArray(
                [[r[2]] for r in rows if r[3] == "blocked"]),
        }
        return multi_out(it, [md, StructArray(fields, [[row]])])

    return {
        "roadmapgen": (
            roadmapgen,
            "[md, info] = roadmapgen(items)\n"
            "نقشهٔ راه را می‌سازد: هر مورد قالب "
            "'phase|title|status|targetVersion' دارد و وضعیت یکی "
            "از done و in-progress و planned و blocked است؛ "
            "ترتیب بر پایهٔ نسخهٔ هدف عددی است (1.10 پس از 1.9) و "
            "سپس شمارهٔ فاز. پیشرفت سهم سادهٔ انجام‌شده‌هاست و "
            "نقطهٔ عطف بعدی نخستین مورد ناتمام در همان ترتیب است.\n"
            "مثال: [md, info] = roadmapgen({'991|release notes|done|1.0.0', '1000|certificate|planned|1.0.0'})",
            (1, 2), "ابزار توسعه"),
    }
