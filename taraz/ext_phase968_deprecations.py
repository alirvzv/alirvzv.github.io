"""Phase 968: deprecation manager (deprecations).

A session registry of deprecated names: add (name, since,
removeIn, replacement), check a name against a current version
(active / deprecated / removed / unknown), list, remove and reset.
removeIn must be strictly after since, so a deprecation always
gives users at least one release of warning.
"""
import re

_REGISTRY = {}
_SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_NAME = re.compile(r"^[A-Za-z]\w*$")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def version_tuple(value, label):
        text = H["text_of"](value)
        if text is None or not _SEMVER.match(text.strip()):
            raise EvalError(
                f"deprecations: {label} نسخهٔ معنایی است، مانند 1.60.0")
        return tuple(int(p) for p in text.strip().split("."))

    def result(msg, status, name="", entry=None):
        fields = ["status", "name", "since", "removeIn",
                  "replacement", "nRegistered", "names"]
        row = {
            "status": status,
            "name": name,
            "since": entry["since"] if entry else "",
            "removeIn": entry["removeIn"] if entry else "",
            "replacement": entry["replacement"] if entry else "",
            "nRegistered": num(len(_REGISTRY)),
            "names": CellArray([[n] for n in sorted(_REGISTRY)]),
        }
        return msg, StructArray(fields, [[row]])

    def deprecations(it, a):
        if not a or H["text_of"](a[0]) is None:
            raise EvalError(
                "deprecations عملیات متنی می‌خواهد: add یا check "
                "یا list یا remove یا reset")
        op = H["text_of"](a[0]).strip().lower()
        if op == "reset":
            if len(a) != 1:
                raise EvalError("deprecations: reset ورودی دیگری ندارد")
            _REGISTRY.clear()
            msg, info = result("ثبت منسوخ‌سازی‌ها پاک شد", "reset")
            return multi_out(it, [msg, info])
        if op == "list":
            if len(a) != 1:
                raise EvalError("deprecations: list ورودی دیگری ندارد")
            lines = [
                f"{n}: منسوخ از {e['since']}، حذف در {e['removeIn']}"
                + (f"، جایگزین {e['replacement']}"
                   if e["replacement"] else "")
                for n, e in sorted(_REGISTRY.items())]
            msg, info = result(
                "\n".join(lines) if lines else "منسوخ‌سازی ثبت نشده است",
                "list")
            return multi_out(it, [msg, info])
        if op in ("add", "check", "remove"):
            if len(a) < 2 or H["text_of"](a[1]) is None \
                    or not _NAME.match(H["text_of"](a[1]).strip()):
                raise EvalError("deprecations: نام تابع نامعتبر است")
            name = H["text_of"](a[1]).strip()
        else:
            raise EvalError(
                "deprecations: عملیات add یا check یا list یا "
                "remove یا reset است")
        if op == "add":
            if not 4 <= len(a) <= 5:
                raise EvalError(
                    "deprecations: add نام و since و removeIn و "
                    "جایگزین اختیاری می‌خواهد")
            if name in _REGISTRY:
                raise EvalError(
                    f"deprecations: {name} پیش‌تر ثبت شده است")
            since = version_tuple(a[2], "since")
            remove_in = version_tuple(a[3], "removeIn")
            if remove_in <= since:
                raise EvalError(
                    "deprecations: removeIn باید پس از since باشد "
                    "تا دست‌کم یک انتشار هشدار داده شود")
            replacement = ""
            if len(a) == 5:
                replacement = H["text_of"](a[4])
                if replacement is None or not _NAME.match(
                        replacement.strip()):
                    raise EvalError(
                        "deprecations: نام جایگزین نامعتبر است")
                replacement = replacement.strip()
            entry = {
                "since": H["text_of"](a[2]).strip(),
                "removeIn": H["text_of"](a[3]).strip(),
                "replacement": replacement,
            }
            _REGISTRY[name] = entry
            msg, info = result(
                f"{name} از نسخهٔ {entry['since']} منسوخ و در "
                f"{entry['removeIn']} حذف می‌شود"
                + (f"؛ جایگزین: {replacement}" if replacement else ""),
                "deprecated", name, entry)
            return multi_out(it, [msg, info])
        if op == "remove":
            if len(a) != 2:
                raise EvalError("deprecations: remove فقط نام می‌خواهد")
            if name not in _REGISTRY:
                raise EvalError(
                    f"deprecations: {name} در ثبت نیست")
            del _REGISTRY[name]
            msg, info = result(f"{name} از ثبت برداشته شد",
                               "removed-from-registry", name)
            return multi_out(it, [msg, info])
        # check
        if len(a) != 3:
            raise EvalError(
                "deprecations: check نام و نسخهٔ کنونی می‌خواهد")
        current = version_tuple(a[2], "currentVersion")
        entry = _REGISTRY.get(name)
        if entry is None:
            msg, info = result(f"{name} منسوخ ثبت نشده است",
                               "unknown", name)
            return multi_out(it, [msg, info])
        since = tuple(int(p) for p in entry["since"].split("."))
        remove_in = tuple(
            int(p) for p in entry["removeIn"].split("."))
        if current < since:
            status = "active"
            msg = f"{name} هنوز فعال است؛ منسوخ‌سازی از {entry['since']}"
        elif current < remove_in:
            status = "deprecated"
            msg = (f"{name} منسوخ است و در {entry['removeIn']} "
                   "حذف می‌شود"
                   + (f"؛ جایگزین: {entry['replacement']}"
                      if entry["replacement"] else ""))
        else:
            status = "removed"
            msg = (f"{name} در {entry['removeIn']} حذف شده است"
                   + (f"؛ جایگزین: {entry['replacement']}"
                      if entry["replacement"] else ""))
        msg, info = result(msg, status, name, entry)
        return multi_out(it, [msg, info])

    return {
        "deprecations": (
            deprecations,
            "[msg, info] = deprecations(op, ...)\n"
            "مدیر منسوخ‌سازی نشست: add با نام و since و removeIn و "
            "جایگزین اختیاری ثبت می‌کند، check وضعیت نام را در "
            "نسخهٔ کنونی می‌گوید (active یا deprecated یا removed "
            "یا unknown) و list و remove و reset ثبت را اداره "
            "می‌کنند. removeIn باید پس از since باشد تا دست‌کم یک "
            "انتشار هشدار به کاربر داده شود.\n"
            "مثال: deprecations('reset'); [msg, info] = deprecations('add', 'oldfn', '1.60.0', '2.0.0', 'newfn')",
            (-1, 2), "ابزار توسعه"),
    }
