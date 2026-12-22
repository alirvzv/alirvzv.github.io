"""Phase 977: update checker (updatecheck).

Compares the installed version against candidate releases with
PEP 440 ordering: epoch, release tuple, a/b/rc pre-releases,
.post and .dev.  Reports the newest candidate, the newest
stable, whether an update exists, and its kind (major, minor,
patch, prerelease, none).  Pre-releases never count as an
available update unless no stable is newer and the caller
passes 'prerelease' as third input.
"""
import re

_VERSION = re.compile(
    r"^(?:(\d+)!)?(\d+(?:\.\d+)*)"
    r"(?:(a|b|c|rc|alpha|beta|pre|preview)(\d*))?"
    r"(?:\.post(\d+))?(?:\.dev(\d+))?$")
_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1,
             "c": 2, "rc": 2, "pre": 2, "preview": 2}


def _parse(text):
    m = _VERSION.match(text.strip().lower())
    if not m:
        return None
    epoch = int(m.group(1) or 0)
    release = tuple(int(x) for x in m.group(2).split("."))
    pre = m.group(3)
    pre_num = int(m.group(4) or 0) if pre else 0
    post = int(m.group(5)) if m.group(5) else None
    dev = int(m.group(6)) if m.group(6) else None
    return epoch, release, pre, pre_num, post, dev


def _key(parsed):
    epoch, release, pre, pre_num, post, dev = parsed
    # Pad release to 4 segments for stable comparison.
    rel = release + (0,) * max(0, 4 - len(release))
    if pre is None and post is None and dev is not None:
        phase = (-1, 0)          # 1.0.dev1 < 1.0a1
    elif pre is not None:
        phase = (_PRE_RANK[pre], pre_num)
    elif post is not None:
        phase = (4, post)        # 1.0.post1 > 1.0
    else:
        phase = (3, 0)           # final release
    dev_key = dev if dev is not None else 10 ** 9
    return (epoch, rel, phase, dev_key)


def _is_stable(parsed):
    return parsed[2] is None and parsed[5] is None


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
                        "updatecheck: نسخه‌ها متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("updatecheck: نسخه‌ها فهرست متنی‌اند")

    def updatecheck(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "updatecheck دو یا سه ورودی می‌خواهد: "
                "[available, info] = updatecheck(current, "
                "candidates)")
        current = H["text_of"](a[0])
        if current is None or _parse(current) is None:
            raise EvalError(
                "updatecheck: نسخهٔ جاری مانند 1.61.0 است")
        current = current.strip()
        allow_pre = False
        if len(a) == 3:
            flag = H["text_of"](a[2])
            if flag is None or flag.strip().lower() not in (
                    "stable", "prerelease"):
                raise EvalError(
                    "updatecheck: ورودی سوم stable یا "
                    "prerelease است")
            allow_pre = flag.strip().lower() == "prerelease"
        candidates = texts(a[1])
        if not candidates or len(candidates) > 1000:
            raise EvalError(
                "updatecheck: میان یک تا هزار نامزد لازم است")
        parsed = []
        for cand in candidates:
            p = _parse(cand)
            if p is None:
                raise EvalError(
                    f"updatecheck: نسخهٔ نامعتبر: {cand}")
            parsed.append((cand.strip(), p))
        cur_key = _key(_parse(current))
        latest = max(parsed, key=lambda cp: _key(cp[1]))
        stables = [cp for cp in parsed if _is_stable(cp[1])]
        latest_stable = (max(stables, key=lambda cp: _key(cp[1]))
                         if stables else None)
        target = latest if allow_pre else latest_stable
        available = 1 if target and _key(target[1]) > cur_key else 0
        kind = "none"
        if available:
            cur_rel = _parse(current)[1]
            new_rel = target[1][1]
            pad = max(len(cur_rel), len(new_rel), 3)
            cur_rel += (0,) * (pad - len(cur_rel))
            new_rel += (0,) * (pad - len(new_rel))
            if not _is_stable(target[1]):
                kind = "prerelease"
            elif new_rel[0] != cur_rel[0]:
                kind = "major"
            elif new_rel[1] != cur_rel[1]:
                kind = "minor"
            else:
                kind = "patch"
        fields = ["current", "latest", "latestStable", "kind",
                  "nCandidates", "target"]
        row = {
            "current": current,
            "latest": latest[0],
            "latestStable": (latest_stable[0]
                             if latest_stable else ""),
            "kind": kind,
            "nCandidates": num(len(parsed)),
            "target": target[0] if available else current,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(available), info])

    return {
        "updatecheck": (
            updatecheck,
            "[available, info] = updatecheck(current, candidates)\n"
            "نسخهٔ نصب‌شده را با نامزدهای انتشار بر ترتیب PEP 440 "
            "می‌سنجد: epoch و چندتایی انتشار و پیش‌انتشارهای a و "
            "b و rc و پسوندهای post و dev. تازه‌ترین نامزد، "
            "تازه‌ترین پایدار، بودن به‌روزرسانی و گونهٔ آن "
            "(major یا minor یا patch) گزارش می‌شود. پیش‌انتشار "
            "به‌روزرسانی شمرده نمی‌شود مگر ورودی سوم prerelease "
            "باشد.\n"
            "مثال: [available, info] = updatecheck('1.61.0', {'1.61.1', '1.62.0a1'})",
            (-1, 2), "ابزار توسعه"),
    }
