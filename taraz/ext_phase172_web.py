"""Phase 172: webfetch / webpost on urllib.

Note: webread/webwrite landed in the core mid-campaign, so this
phase registers the same capability under webfetch/webpost
instead of redefining them.

Only http/https (plus data: for offline tests). JSON responses
become structs/cells/doubles, other text stays char. Every network
failure is a clear Persian EvalError, never a raw urllib traceback.
"""
import json
import urllib.error
import urllib.parse
import urllib.request


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    text_of = H["text_of"]

    def check_url(name, v):
        url = text_of(v)
        if url is None or not url.strip():
            raise EvalError(f"{name} نشانی رشته‌ای می‌خواهد: "
                            f"{name}('https://example.com/data.json')")
        url = url.strip()
        scheme = urllib.parse.urlsplit(url).scheme.lower()
        if scheme not in ("http", "https", "data"):
            raise EvalError(
                f"{name}: طرح نشانی '{scheme or '—'}' پشتیبانی "
                "نمی‌شود؛ فقط http و https (و data: برای آزمون)")
        if scheme in ("http", "https") and \
                not urllib.parse.urlsplit(url).netloc:
            raise EvalError(f"{name}: نشانی '{url}' میزبان ندارد")
        return url

    def opts_of(name, args):
        opts = H["name_value"](name, args,
                               ["Timeout", "ContentType", "Header"])
        timeout = 10.0
        if "Timeout" in opts:
            timeout = float(H["scalar"](opts["Timeout"]))
            if not 0 < timeout <= 300:
                raise EvalError(f"{name}: Timeout میان 0 و 300 ثانیه است")
        ctype = None
        if "ContentType" in opts:
            ctype = text_of(opts["ContentType"])
            if ctype is None:
                raise EvalError(f"{name}: ContentType رشته است")
        headers = {}
        if "Header" in opts:
            h = opts["Header"]
            if not isinstance(h, CellArray) or h.size % 2:
                raise EvalError(
                    f"{name}: Header سلول جفت نام-مقدار است: "
                    "{'Accept', 'application/json'}")
            flat = h.flat_column_major()
            # cellstr written as a row reads column-major the same
            # only for 1xN; take row order for a row cell.
            if h.shape[0] == 1:
                flat = list(h.data[0])
            for i in range(0, len(flat), 2):
                k, val = text_of(flat[i]), text_of(flat[i + 1])
                if k is None or val is None:
                    raise EvalError(f"{name}: Header رشته می‌خواهد")
                headers[k] = val
        return timeout, ctype, headers

    def json_to_value(obj):
        if isinstance(obj, dict):
            fields = []
            data = {}
            for k, v in obj.items():
                name = "".join(c if c.isalnum() or c == "_" else "_"
                               for c in str(k))
                if not name or name[0].isdigit():
                    name = "x" + name
                fields.append(name[:63])
                data[fields[-1]] = json_to_value(v)
            return StructArray(fields, [[data]])
        if isinstance(obj, list):
            if obj and all(isinstance(x, (int, float))
                           and not isinstance(x, bool) for x in obj):
                return np.array([[float(x) for x in obj]])
            if not obj:
                return H["empty_array"]()
            return CellArray([[json_to_value(x)] for x in obj])
        if isinstance(obj, bool):
            return H["logical_scalar"](obj)
        if isinstance(obj, (int, float)):
            return np.array([[float(obj)]])
        if obj is None:
            return H["empty_array"]()
        return str(obj)

    def value_to_json(v):
        if isinstance(v, StructArray):
            if v.size != 1:
                raise EvalError(
                    "webpost: آرایهٔ ساختار JSON نمی‌شود؛ "
                    "ساختار تکی بده")
            return {f: value_to_json(v.data[0][0][f])
                    for f in v.fields}
        if isinstance(v, CellArray):
            return [value_to_json(x) for x in v.flat_column_major()]
        if text_of(v) is not None:
            return text_of(v)
        arr = H["as_array"](v)
        if isinstance(arr, str):
            return arr
        if arr.size == 1:
            return float(arr.ravel()[0])
        return [[float(x) for x in row] for row in arr]

    def fetch(name, request, timeout):
        try:
            with urllib.request.urlopen(request,
                                        timeout=timeout) as resp:
                raw = resp.read()
                ctype = resp.headers.get_content_type() \
                    if resp.headers else ""
                status = getattr(resp, "status", 200)
        except urllib.error.HTTPError as exc:
            raise EvalError(
                f"{name}: سرور پاسخ {exc.code} داد "
                f"({exc.reason})") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise EvalError(
                f"{name}: شبکه در دسترس نیست یا نشانی پاسخ "
                f"نمی‌دهد ({reason})؛ اتصال و نشانی را بررسی کن"
            ) from None
        return raw, ctype, status

    def decode(name, raw, ctype):
        text = raw.decode("utf-8", errors="replace")
        stripped = text.strip()
        if "json" in ctype or stripped[:1] in ("{", "["):
            try:
                return json_to_value(json.loads(stripped))
            except (ValueError, TypeError):
                if "json" in ctype:
                    raise EvalError(
                        f"{name}: پاسخ JSON نامعتبر است") from None
        return text

    def webfetch(it, a):
        if len(a) < 1 or len(a) % 2 == 0:
            raise EvalError(
                "webfetch نشانی و گزینه‌های جفتی می‌خواهد: "
                "d = webfetch(url, 'Timeout', 5)")
        url = check_url("webfetch", a[0])
        timeout, _ct, headers = opts_of("webfetch", a[1:])
        req = urllib.request.Request(
            url, headers={"User-Agent": "Taraz/1.0", **headers})
        raw, ctype, _status = fetch("webfetch", req, timeout)
        return decode("webfetch", raw, ctype)

    def webpost(it, a):
        if len(a) < 2 or len(a) % 2 == 1:
            raise EvalError(
                "webpost نشانی و داده می‌خواهد: "
                "r = webpost(url, data, 'ContentType', "
                "'application/json')")
        url = check_url("webpost", a[0])
        timeout, ctype, headers = opts_of("webpost", a[2:])
        data = a[1]
        if text_of(data) is not None:
            body = text_of(data).encode("utf-8")
            ctype = ctype or "text/plain; charset=utf-8"
        elif isinstance(data, StructArray) and \
                ctype and "form" in ctype:
            if data.size != 1:
                raise EvalError("webpost: فرم ساختار تکی می‌خواهد")
            pairs = {}
            for f in data.fields:
                v = data.data[0][0][f]
                pairs[f] = text_of(v) if text_of(v) is not None \
                    else repr(float(H["scalar"](v)))
            body = urllib.parse.urlencode(pairs).encode("utf-8")
            ctype = "application/x-www-form-urlencoded"
        else:
            body = json.dumps(value_to_json(data)).encode("utf-8")
            ctype = ctype or "application/json"
        if url.startswith("data:"):
            # Offline dry-run: nothing is sent; report what would go.
            return StructArray(
                ["Status", "Bytes", "ContentType", "Body"],
                [[{"Status": np.array([[0.0]]),
                   "Bytes": np.array([[float(len(body))]]),
                   "ContentType": ctype,
                   "Body": body.decode("utf-8", "replace")}]])
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={"User-Agent": "Taraz/1.0",
                     "Content-Type": ctype, **headers})
        raw, resp_ctype, status = fetch("webpost", req, timeout)
        if not raw.strip():
            return StructArray(
                ["Status"], [[{"Status": np.array([[float(status)]])}]])
        return decode("webpost", raw, resp_ctype)

    return {
        "webfetch": (webfetch,
                    "d = webfetch(url)  یا  webfetch(url, 'Timeout', 5)\n"
                    "از نشانی http/https می‌خواند: پاسخ JSON ساختار/سلول/عدد و متن دیگر char می‌شود. بی‌شبکه یا پاسخ خطای سرور، خطای فارسی روشن است نه traceback. طرح data: برای آزمون بی‌شبکه پذیرفته است.\n"
                    "مثال: d = webfetch('data:application/json,%7B%22a%22%3A1%7D')",
                    (-1, 1), "فایل و زمان"),
        "webpost": (webpost,
                     "r = webpost(url, data)  یا  webpost(url, s, 'ContentType', 'application/x-www-form-urlencoded')\n"
                     "داده را با POST می‌فرستد: ساختار به JSON (یا فرم با ContentType فرمی) و رشته همان‌گونه؛ پاسخ JSON ساختار و پاسخ تهی ساختار Status می‌شود. نشانی data: آزمون خشک بی‌شبکه است و چیزی نمی‌فرستد.\n"
                     "مثال: r = webpost('data:text/plain,ok', struct('a', 1))",
                     (-1, 1), "فایل و زمان"),
    }
