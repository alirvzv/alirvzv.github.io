"""Phase 599: webapi -- HTTP/REST client.

Real HTTP through urllib: GET/POST/PUT/PATCH/DELETE/HEAD,
query parameters from a struct, custom headers, JSON bodies from
structs and tables, bearer and basic auth, redirects, timeouts,
retries with delay on connection errors and 5xx, and a response
decoded by content type (JSON -> struct/cell/matrix, text ->
char, binary -> byte vector) with an info struct (status,
headers, bytes, elapsed, attempts, final URL).  A 'build' mode
assembles the exact request without touching the network, which
keeps the help example self-contained.  Localhost bypasses any
environment proxy; other hosts use the HTTP(S)_PROXY variables.
"""
import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    FNAME = "webapi"
    METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD")

    def num(x):
        return np.array([[float(x)]])

    def struct_fields(value):
        if isinstance(value, StructArray) and value.data \
                and value.data[0]:
            return value.fields, value.data[0][0]
        return None, None

    def jsonable(value):
        fields, data = struct_fields(value)
        if fields is not None:
            return {f: jsonable(data[f]) for f in fields}
        if isinstance(value, CellArray):
            rows = []
            for row in value.data:
                rows.append([jsonable(c) for c in row])
            if len(rows) == 1:
                return rows[0]
            return rows
        if type(value) is np.ndarray:
            if value.size == 1:
                v = value.ravel()[0]
                if np.iscomplexobj(value):
                    return {"__complex__": [float(v.real),
                                            float(v.imag)]}
                fv = float(v)
                if fv != fv or fv in (float("inf"),
                                       float("-inf")):
                    return None
                return int(fv) if fv == int(fv) and \
                    abs(fv) < 2 ** 53 else fv
            return [[jsonable(np.array([[value[i, j]]]))
                     for j in range(value.shape[1])]
                    for i in range(value.shape[0])]
        text = text_of(value)
        if text is not None:
            return text
        return value

    def from_json(value):
        if isinstance(value, dict):
            if set(value) == {"__complex__"}:
                re, im = value["__complex__"]
                return np.array([[complex(re, im)]])
            fields = []
            data = {}
            for key, item in value.items():
                name = "".join(c if c.isalnum() or c == "_"
                               else "_" for c in key)
                if not name or not (name[0].isalpha()):
                    name = "x_" + name
                fields.append(name)
                data[name] = from_json(item)
            return StructArray(fields, [[data]])
        if isinstance(value, list):
            if value and all(isinstance(v, (int, float))
                             and not isinstance(v, bool)
                             for v in value):
                return np.array([value], dtype=float)
            if value and all(isinstance(v, list) for v in value) \
                    and all(all(isinstance(x, (int, float))
                                and not isinstance(x, bool)
                                for x in v) for v in value) \
                    and len({len(v) for v in value}) == 1:
                return np.array(value, dtype=float)
            return CellArray([[from_json(v) for v in value]])
        if isinstance(value, bool):
            return np.array([[1.0 if value else 0.0]])
        if isinstance(value, (int, float)):
            return np.array([[float(value)]])
        if value is None:
            return np.array([[float("nan")]])
        return value

    def build_request(method, url, opts):
        query = opts.get("Query")
        if query is not None:
            fields, data = struct_fields(query)
            if fields is None:
                raise EvalError(f"{FNAME}: Query ساختار است")
            params = []
            for field in fields:
                value = data[field]
                text = text_of(value)
                if text is not None:
                    params.append((field, text))
                elif type(value) is np.ndarray \
                        and value.size == 1:
                    fv = float(value.ravel()[0])
                    params.append((field, str(int(fv))
                                   if fv == int(fv) else repr(fv)))
                elif isinstance(value, CellArray):
                    for item in value.flat_column_major():
                        t = text_of(item)
                        if t is None:
                            raise EvalError(
                                f"{FNAME}: مقدار Query رشته یا "
                                "عدد است")
                        params.append((field, t))
                else:
                    raise EvalError(f"{FNAME}: مقدار Query رشته "
                                    "یا عدد است")
            separator = "&" if "?" in url else "?"
            url = url + separator + urllib.parse.urlencode(params)
        headers = {}
        raw_headers = opts.get("Headers")
        if raw_headers is not None:
            fields, data = struct_fields(raw_headers)
            if fields is not None:
                for field in fields:
                    text = text_of(data[field])
                    if text is None:
                        raise EvalError(f"{FNAME}: مقدار سربرگ "
                                        "رشته است")
                    headers[field.replace("_", "-")] = text
            elif isinstance(raw_headers, CellArray):
                for row in raw_headers.data:
                    if len(row) != 2 or text_of(row[0]) is None \
                            or text_of(row[1]) is None:
                        raise EvalError(
                            f"{FNAME}: Headers سلول Nx2 از جفت "
                            "نام و مقدار است")
                    headers[text_of(row[0])] = text_of(row[1])
            else:
                raise EvalError(f"{FNAME}: Headers ساختار یا سلول "
                                "Nx2 است")
        body = None
        content_type = text_of(opts.get("ContentType", "")) or ""
        if "Body" in opts:
            raw = opts["Body"]
            text = text_of(raw)
            if text is not None:
                body = text.encode("utf-8")
                content_type = content_type or \
                    "text/plain; charset=utf-8"
            elif type(raw) is np.ndarray and raw.ndim <= 2 \
                    and raw.size and not np.iscomplexobj(raw) \
                    and content_type == "application/octet-stream":
                body = bytes(int(v) & 0xFF for v in raw.ravel())
            else:
                payload = jsonable(raw)
                body = json.dumps(payload,
                                  ensure_ascii=False).encode()
                content_type = content_type or "application/json"
        if content_type and body is not None:
            headers.setdefault("Content-Type", content_type)
        accept = text_of(opts.get("Accept", "")) or ""
        if accept:
            headers.setdefault("Accept", accept)
        bearer = text_of(opts.get("BearerToken", "")) or ""
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        username = text_of(opts.get("Username", "")) or ""
        if username:
            password = text_of(opts.get("Password", "")) or ""
            token = base64.b64encode(
                f"{username}:{password}".encode()).decode()
            headers["Authorization"] = f"Basic {token}"
        headers.setdefault("User-Agent", "Taraz-webapi/1.0")
        return url, headers, body

    def opener_for(url):
        host = urllib.parse.urlparse(url).hostname or ""
        if host in ("localhost", "127.0.0.1", "::1"):
            return urllib.request.build_opener(
                urllib.request.ProxyHandler({}))
        proxies = {}
        for scheme in ("http", "https"):
            value = os.environ.get(f"{scheme}_proxy") or \
                os.environ.get(f"{scheme.upper()}_PROXY")
            if value:
                proxies[scheme] = value
        handlers = []
        if proxies:
            handlers.append(urllib.request.ProxyHandler(proxies))
        return urllib.request.build_opener(*handlers)

    def webapi(it, a):
        if not a or text_of(a[0]) is None:
            raise EvalError(f"{FNAME}: webapi(url) یا "
                            "webapi(method, url, ...) یا "
                            "webapi('build', method, url, ...)")
        first = text_of(a[0])
        build_only = False
        if first.lower() == "build":
            build_only = True
            if len(a) < 3 or text_of(a[1]) is None or \
                    text_of(a[2]) is None:
                raise EvalError(f"{FNAME}: build روش و نشانی "
                                "می‌خواهد")
            method = text_of(a[1]).upper()
            url = text_of(a[2])
            rest = a[3:]
        elif first.upper() in METHODS:
            method = first.upper()
            if len(a) < 2 or text_of(a[1]) is None:
                raise EvalError(f"{FNAME}: نشانی رشته است")
            url = text_of(a[1])
            rest = a[2:]
        else:
            method = "GET"
            url = first
            rest = a[1:]
        if method not in METHODS:
            raise EvalError(f"{FNAME}: روش {method} پشتیبانی "
                            "نمی‌شود")
        if not url.lower().startswith(("http://", "https://")):
            raise EvalError(f"{FNAME}: نشانی با http:// یا "
                            "https:// آغاز می‌شود")
        opts = H["name_value"](FNAME, rest, [
            "Query", "Headers", "Body", "ContentType", "Accept",
            "BearerToken", "Username", "Password", "Timeout",
            "Retries", "RetryDelay", "ThrowOnError"])
        full_url, headers, body = build_request(method, url, opts)
        if build_only:
            fields = ["method", "url", "headers", "body",
                      "bodyBytes"]
            header_fields = []
            header_data = {}
            for key, value in headers.items():
                name = key.replace("-", "_")
                header_fields.append(name)
                header_data[name] = value
            request = StructArray(fields, [[{
                "method": method, "url": full_url,
                "headers": StructArray(header_fields,
                                       [[header_data]]),
                "body": body.decode("utf-8", "replace")
                if body else "",
                "bodyBytes": num(len(body) if body else 0)}]])
            return H["multi_out"](it, [request, request])

        timeout = 30.0
        if "Timeout" in opts:
            timeout = float(H["scalar"](opts["Timeout"]))
        retries = 0
        if "Retries" in opts:
            retries = int(H["scalar"](opts["Retries"]))
        retry_delay = 0.5
        if "RetryDelay" in opts:
            retry_delay = float(H["scalar"](opts["RetryDelay"]))
        throw = True
        if "ThrowOnError" in opts:
            throw = bool(H["scalar"](opts["ThrowOnError"]))
        opener = opener_for(full_url)
        started = time.monotonic()
        attempts = 0
        status, status_text, resp_headers, payload = 0, "", {}, b""
        final_url = full_url
        last_error = None
        while attempts <= retries:
            attempts += 1
            request = urllib.request.Request(
                full_url, data=body, headers=headers,
                method=method)
            try:
                with opener.open(request,
                                 timeout=timeout) as response:
                    status = response.status
                    status_text = response.reason or ""
                    resp_headers = dict(response.headers.items())
                    payload = response.read()
                    final_url = response.geturl()
                last_error = None
                break
            except urllib.error.HTTPError as e:
                status = e.code
                status_text = e.reason or ""
                resp_headers = dict(e.headers.items()) \
                    if e.headers else {}
                payload = e.read() if e.fp else b""
                final_url = e.geturl()
                last_error = None
                if status < 500 or attempts > retries:
                    break
                time.sleep(retry_delay)
            except (urllib.error.URLError, TimeoutError,
                    ConnectionError) as e:
                last_error = e
                if attempts > retries:
                    break
                time.sleep(retry_delay)
        elapsed = time.monotonic() - started
        if last_error is not None:
            raise EvalError(
                f"{FNAME}: درخواست به {full_url} نرسید: "
                f"{last_error}") from None
        content_type = ""
        for key, value in resp_headers.items():
            if key.lower() == "content-type":
                content_type = value
                break
        header_fields, header_data = [], {}
        for key, value in resp_headers.items():
            name = "".join(c if c.isalnum() or c == "_" else "_"
                           for c in key)
            if name in header_data:
                continue
            header_fields.append(name)
            header_data[name] = value
        info = StructArray(
            ["status", "statusText", "headers", "contentType",
             "bytes", "elapsed", "url", "attempts"],
            [[{"status": num(status), "statusText": status_text,
               "headers": StructArray(header_fields,
                                      [[header_data]]),
               "contentType": content_type,
               "bytes": num(len(payload)),
               "elapsed": num(elapsed), "url": final_url,
               "attempts": num(attempts)}]])
        if status >= 400 and throw:
            raise EvalError(
                f"{FNAME}: سرور {status} {status_text} داد برای "
                f"{full_url}؛ با 'ThrowOnError', false پاسخ را "
                "بگیر") from None
        lowered = content_type.lower()
        if "json" in lowered or (payload[:1] in (b"{", b"[")
                                 and "text" not in lowered):
            try:
                data = from_json(json.loads(
                    payload.decode("utf-8")))
            except (ValueError, UnicodeDecodeError):
                data = payload.decode("utf-8", "replace")
        elif lowered.startswith("text/") or "xml" in lowered \
                or "html" in lowered or not lowered:
            data = payload.decode("utf-8", "replace")
        else:
            data = np.array([[float(b) for b in payload]])
        return H["multi_out"](it, [data, info])

    help_text = (
        "[data, info] = webapi(url) | [data, info] = "
        "webapi(method, url, 'Query', q, 'Headers', h, 'Body', "
        "b, 'BearerToken', token, 'Timeout', 10, 'Retries', 2)\n"
        "کلاینت REST واقعی: GET و POST و PUT و PATCH و DELETE و "
        "HEAD با پارامتر پرس‌وجو از ساختار، سربرگ سفارشی، بدنهٔ "
        "JSON از ساختار یا جدول، احراز Bearer و Basic، دنبال "
        "کردن redirect، مهلت و تلاش دوباره روی خطای شبکه و "
        "5xx. پاسخ بر پایهٔ content-type رمزگشایی می‌شود: JSON "
        "به ساختار و سلول و ماتریس، متن به رشته و باینری به "
        "بردار بایت؛ info وضعیت و سربرگ‌ها و بایت و زمان و "
        "شمار تلاش را دارد. حالت 'build' درخواست دقیق را بدون "
        "شبکه می‌سازد.\n"
        "مثال: req = webapi('build', 'POST', "
        "'https://api.example.com/items', 'Query', "
        "struct('page', 2), 'Body', struct('name', 'taraz', "
        "'count', 3))")
    return {FNAME: (webapi, help_text, (-1, 2), "فایل و زمان")}
