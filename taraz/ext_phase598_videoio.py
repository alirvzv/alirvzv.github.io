"""Phase 598: videoio -- video frame read/write (AVI and GIF).

A genuine uncompressed AVI (RIFF) codec: avih/strh/strf headers,
'movi' frame chunks and an idx1 index, 24/32-bit BI_RGB DIB frames
(bottom-up, row-padded) at a chosen frame rate, readable by
standard players; and animated GIF with LZW compression, a global
palette built by median-cut quantisation, per-frame delays and
loop count.  Frames are a cell array of HxWx3 double images in
0..255 (or an HxWx3xN array on write).  Modes:
videoio('write', path, frames, 'FrameRate', fps),
videoio('read', path) -> [frames, info],
videoio('info', path), videoio('frame', path, k).
"""
import os
import struct


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    FNAME = "videoio"

    def num(x):
        return np.array([[float(x)]])

    def frames_of(value):
        """-> list of uint8 HxWx3 arrays."""
        if isinstance(value, CellArray):
            items = value.flat_column_major()
        elif type(value) is np.ndarray and value.ndim == 4:
            items = [value[:, :, :, i]
                     for i in range(value.shape[3])]
        elif type(value) is np.ndarray and value.ndim in (2, 3):
            items = [value]
        else:
            raise EvalError(f"{FNAME}: فریم‌ها سلول تصویر یا "
                            "آرایهٔ HxWx3xN است")
        frames = []
        shape = None
        for item in items:
            arr = H["as_array"](item)
            if type(arr) is not np.ndarray \
                    or arr.ndim not in (2, 3):
                raise EvalError(f"{FNAME}: هر فریم تصویر دوبعدی "
                                "یا HxWx3 است")
            if arr.ndim == 2:
                arr = np.dstack([arr] * 3)
            elif arr.shape[2] == 4:
                arr = arr[:, :, :3]
            elif arr.shape[2] != 3:
                raise EvalError(f"{FNAME}: فریم سه کانال دارد")
            if shape is None:
                shape = arr.shape
            elif arr.shape != shape:
                raise EvalError(f"{FNAME}: همهٔ فریم‌ها هم‌اندازه "
                                "باشند")
            if arr.size and arr.min() >= 0 and arr.max() <= 1:
                arr = arr * 255
            frames.append(np.clip(np.round(arr), 0, 255)
                          .astype(np.uint8))
        if not frames:
            raise EvalError(f"{FNAME}: دست‌کم یک فریم بده")
        return frames

    # ---------------- AVI ----------------
    def chunk(tag, data):
        return tag + struct.pack("<I", len(data)) + data + \
            (b"\x00" if len(data) & 1 else b"")

    def list_chunk(kind, data):
        return chunk(b"LIST", kind + data)

    def avi_write(path, frames, fps):
        height, width = frames[0].shape[:2]
        row_bytes = (width * 3 + 3) // 4 * 4
        frame_bytes = row_bytes * height
        rate = int(round(fps * 1000))
        scale = 1000
        avih = struct.pack(
            "<IIIIIIIIII4I",
            int(1e6 / fps), frame_bytes * int(fps), 0, 0x10,
            len(frames), 0, 1, frame_bytes, width, height,
            0, 0, 0, 0)
        strh = struct.pack(
            "<4s4sIHHIIIIIIIIhhhh",
            b"vids", b"DIB ", 0, 0, 0, 0, scale, rate, 0,
            len(frames), frame_bytes, 0xFFFFFFFF, 0,
            0, 0, width, height)
        strf = struct.pack(
            "<IiiHH4sIiiII", 40, width, height, 1, 24, b"\x00" * 4,
            frame_bytes, 0, 0, 0, 0)
        hdrl = list_chunk(b"hdrl", chunk(b"avih", avih) +
                          list_chunk(b"strl",
                                     chunk(b"strh", strh) +
                                     chunk(b"strf", strf)))
        movi_data = bytearray()
        index = []
        offset = 4  # relative to 'movi' list data start
        for frame in frames:
            # DIB: bottom-up BGR rows padded to 4 bytes
            bgr = frame[::-1, :, ::-1]
            padded = np.zeros((height, row_bytes), dtype=np.uint8)
            padded[:, :width * 3] = bgr.reshape(height, width * 3)
            data = padded.tobytes()
            index.append((offset, len(data)))
            movi_data += chunk(b"00db", data)
            offset += 8 + len(data) + (len(data) & 1)
        movi = list_chunk(b"movi", bytes(movi_data))
        idx1 = b"".join(
            b"00db" + struct.pack("<III", 0x10, off, size)
            for off, size in index)
        body = b"AVI " + hdrl + movi + chunk(b"idx1", idx1)
        blob = b"RIFF" + struct.pack("<I", len(body)) + body
        with open(path, "wb") as fh:
            fh.write(blob)
        return len(blob)

    def avi_read(blob, path):
        if len(blob) < 12 or blob[:4] != b"RIFF" \
                or blob[8:12] != b"AVI ":
            raise EvalError(f"{FNAME}: {path} فایل AVI نیست")
        info = {"width": None, "height": None, "fps": None,
                "codec": "", "frames": 0}
        frames = []
        strf = None
        pos = 12

        def walk(start, end, depth=0):
            nonlocal strf
            p = start
            while p + 8 <= end:
                tag = blob[p:p + 4]
                size = struct.unpack_from("<I", blob, p + 4)[0]
                body = blob[p + 8:p + 8 + size]
                if tag == b"LIST":
                    kind = body[:4]
                    if kind == b"movi":
                        q = p + 12
                        movi_end = p + 8 + size
                        while q + 8 <= movi_end:
                            ctag = blob[q:q + 4]
                            csize = struct.unpack_from(
                                "<I", blob, q + 4)[0]
                            if ctag[2:4] in (b"db", b"dc"):
                                frames.append(
                                    blob[q + 8:q + 8 + csize])
                            q += 8 + csize + (csize & 1)
                    else:
                        walk(p + 12, p + 8 + size, depth + 1)
                elif tag == b"avih" and len(body) >= 40:
                    usec = struct.unpack_from("<I", body, 0)[0]
                    info["fps"] = 1e6 / usec if usec else 0
                    info["frames"] = struct.unpack_from(
                        "<I", body, 16)[0]
                    info["width"] = struct.unpack_from(
                        "<I", body, 32)[0]
                    info["height"] = struct.unpack_from(
                        "<I", body, 36)[0]
                elif tag == b"strh" and len(body) >= 56:
                    scale, rate = struct.unpack_from(
                        "<II", body, 20)
                    if scale:
                        info["fps"] = rate / scale
                    info["codec"] = body[4:8].decode(
                        "ascii", "replace").strip()
                elif tag == b"strf" and len(body) >= 40:
                    strf = body
                p += 8 + size + (size & 1)

        walk(12, len(blob))
        if strf is not None:
            _sz, width, height, _planes, bpp = struct.unpack_from(
                "<IiiHH", strf, 0)
            compression = strf[16:20]
            info["width"], info["height"] = width, abs(height)
            info["bpp"] = bpp
            info["compression"] = compression
        if info["width"] is None:
            raise EvalError(f"{FNAME}: سربرگ AVI کامل نیست")
        width, height = info["width"], info["height"]
        bpp = info.get("bpp", 24)
        compression = info.get("compression", b"\x00" * 4)
        if compression not in (b"\x00" * 4, b"DIB ", b"RGB "):
            raise EvalError(
                f"{FNAME}: کدک AVI "
                f"{compression.decode('ascii', 'replace')!r} "
                "خوانده نمی‌شود؛ فقط فشرده‌نشده (DIB)")
        if bpp not in (24, 32):
            raise EvalError(f"{FNAME}: عمق بیت AVI {bpp} خوانده "
                            "نمی‌شود")
        channels = bpp // 8
        row_bytes = (width * channels + 3) // 4 * 4
        top_down = strf is not None and struct.unpack_from(
            "<i", strf, 8)[0] < 0
        decoded = []
        for raw in frames:
            if len(raw) < row_bytes * height:
                raise EvalError(f"{FNAME}: فریم AVI بریده است")
            arr = np.frombuffer(raw, dtype=np.uint8) \
                .reshape(height, row_bytes)[:, :width * channels] \
                .reshape(height, width, channels)
            if not top_down:
                arr = arr[::-1]
            rgb = arr[:, :, [2, 1, 0]].astype(float)
            decoded.append(rgb)
        info["frames"] = len(decoded)
        return decoded, info

    # ---------------- GIF ----------------
    def median_cut_palette(frames, max_colors=256):
        pixels = np.concatenate(
            [f.reshape(-1, 3) for f in frames]).astype(int)
        # sample for speed on large inputs
        if len(pixels) > 200000:
            idx = np.linspace(0, len(pixels) - 1, 200000) \
                .astype(int)
            pixels = pixels[idx]
        boxes = [pixels]
        while len(boxes) < max_colors:
            # split the box with the largest channel range
            best, best_range, best_ch = None, -1, 0
            for i, box in enumerate(boxes):
                if len(box) < 2:
                    continue
                ranges = box.max(axis=0) - box.min(axis=0)
                ch = int(np.argmax(ranges))
                if ranges[ch] > best_range:
                    best, best_range, best_ch = i, ranges[ch], ch
            if best is None or best_range == 0:
                break
            box = boxes.pop(best)
            order = np.argsort(box[:, best_ch])
            box = box[order]
            mid = len(box) // 2
            boxes.append(box[:mid])
            boxes.append(box[mid:])
        palette = np.array([box.mean(axis=0) for box in boxes],
                           dtype=float)
        return np.clip(np.round(palette), 0, 255).astype(np.uint8)

    def quantize(frame, palette):
        pixels = frame.reshape(-1, 3).astype(int)
        # nearest palette colour, chunked
        out = np.zeros(len(pixels), dtype=np.uint8)
        pal = palette.astype(int)
        for start in range(0, len(pixels), 8192):
            chunk_px = pixels[start:start + 8192]
            dist = ((chunk_px[:, None, :] - pal[None, :, :])
                    ** 2).sum(axis=2)
            out[start:start + 8192] = np.argmin(dist, axis=1)
        return out.reshape(frame.shape[:2])

    def lzw_encode(indices, min_code_size):
        clear = 1 << min_code_size
        eoi = clear + 1
        out = bytearray()
        acc, nbits = 0, 0

        def emit(code, size):
            nonlocal acc, nbits
            acc |= code << nbits
            nbits += size
            while nbits >= 8:
                out.append(acc & 0xFF)
                acc >>= 8
                nbits -= 8

        table = {(i,): i for i in range(clear)}
        next_code = eoi + 1
        code_size = min_code_size + 1
        emit(clear, code_size)
        prefix = ()
        for value in indices:
            candidate = prefix + (int(value),)
            if candidate in table:
                prefix = candidate
                continue
            emit(table[prefix], code_size)
            if next_code < 4096:
                table[candidate] = next_code
                next_code += 1
                if next_code - 1 >= (1 << code_size) \
                        and code_size < 12:
                    code_size += 1
            else:
                emit(clear, code_size)
                table = {(i,): i for i in range(clear)}
                next_code = eoi + 1
                code_size = min_code_size + 1
            prefix = (int(value),)
        if prefix:
            emit(table[prefix], code_size)
        emit(eoi, code_size)
        if nbits:
            out.append(acc & 0xFF)
        return bytes(out)

    def lzw_decode(data, min_code_size, expected):
        clear = 1 << min_code_size
        eoi = clear + 1
        table = {i: (i,) for i in range(clear)}
        next_code = eoi + 1
        code_size = min_code_size + 1
        out = []
        acc, nbits, pos = 0, 0, 0
        prev = None

        def read_code(size):
            nonlocal acc, nbits, pos
            while nbits < size:
                if pos >= len(data):
                    return None
                acc |= data[pos] << nbits
                pos += 1
                nbits += 8
            code = acc & ((1 << size) - 1)
            acc >>= size
            nbits -= size
            return code

        while len(out) < expected:
            code = read_code(code_size)
            if code is None or code == eoi:
                break
            if code == clear:
                table = {i: (i,) for i in range(clear)}
                next_code = eoi + 1
                code_size = min_code_size + 1
                prev = None
                continue
            if code in table:
                entry = table[code]
            elif prev is not None:
                entry = prev + (prev[0],)
            else:
                raise EvalError(f"{FNAME}: کد LZW در GIF نامعتبر")
            out.extend(entry)
            if prev is not None and next_code < 4096:
                table[next_code] = prev + (entry[0],)
                next_code += 1
                # decoder table lags the encoder by one entry, so
                # the size grows one code earlier than encoding
                if next_code == (1 << code_size) \
                        and code_size < 12:
                    code_size += 1
            prev = entry
        return out[:expected]

    def gif_write(path, frames, fps, loop):
        height, width = frames[0].shape[:2]
        palette = median_cut_palette(frames)
        pal_size = 2
        while pal_size < len(palette):
            pal_size *= 2
        pal_bits = max(1, int(np.log2(pal_size)))
        padded_pal = np.zeros((pal_size, 3), dtype=np.uint8)
        padded_pal[:len(palette)] = palette
        delay = max(2, int(round(100 / fps)))
        blob = bytearray(b"GIF89a")
        blob += struct.pack("<HHBB", width, height,
                            0x80 | ((pal_bits - 1) << 4)
                            | (pal_bits - 1), 0)
        blob.append(0)
        blob += padded_pal.tobytes()
        if loop is not None:
            blob += b"\x21\xFF\x0BNETSCAPE2.0\x03\x01" + \
                struct.pack("<H", loop) + b"\x00"
        min_code = max(2, pal_bits)
        for frame in frames:
            indices = quantize(frame, palette)
            blob += b"\x21\xF9\x04\x00" + struct.pack(
                "<H", delay) + b"\x00\x00"
            blob += b"\x2C" + struct.pack(
                "<HHHHB", 0, 0, width, height, 0)
            blob.append(min_code)
            compressed = lzw_encode(indices.ravel(), min_code)
            for start in range(0, len(compressed), 255):
                part = compressed[start:start + 255]
                blob.append(len(part))
                blob += part
            blob.append(0)
        blob.append(0x3B)
        with open(path, "wb") as fh:
            fh.write(blob)
        return len(blob)

    def gif_read(blob, path):
        if blob[:6] not in (b"GIF87a", b"GIF89a"):
            raise EvalError(f"{FNAME}: {path} فایل GIF نیست")
        width, height, packed, _bg = struct.unpack_from(
            "<HHBB", blob, 6)
        pos = 13
        global_pal = None
        if packed & 0x80:
            size = 2 << (packed & 0x07)
            global_pal = np.frombuffer(
                blob[pos:pos + 3 * size], dtype=np.uint8) \
                .reshape(size, 3).astype(float)
            pos += 3 * size
        frames = []
        delays = []
        loop = None
        delay = 0
        disposal = 0
        transparent = None
        canvas = np.zeros((height, width, 3))
        previous = None
        while pos < len(blob):
            marker = blob[pos]
            pos += 1
            if marker == 0x3B:
                break
            if marker == 0x21:  # extension
                label = blob[pos]
                pos += 1
                if label == 0xF9:
                    block_size = blob[pos]
                    gce = blob[pos + 1:pos + 1 + block_size]
                    disposal = (gce[0] >> 2) & 0x07
                    delay = struct.unpack_from("<H", gce, 1)[0]
                    transparent = gce[3] if gce[0] & 1 else None
                    pos += 1 + block_size + 1
                elif label == 0xFF:
                    block_size = blob[pos]
                    app = blob[pos + 1:pos + 1 + block_size]
                    pos += 1 + block_size
                    while blob[pos]:
                        sub = blob[pos + 1:pos + 1 + blob[pos]]
                        if app.startswith(b"NETSCAPE") \
                                and len(sub) >= 3:
                            loop = struct.unpack_from(
                                "<H", sub, 1)[0]
                        pos += 1 + blob[pos]
                    pos += 1
                else:
                    while blob[pos]:
                        pos += 1 + blob[pos]
                    pos += 1
                continue
            if marker != 0x2C:
                raise EvalError(f"{FNAME}: نشانگر GIF "
                                f"{marker:#x} ناشناخته است")
            left, top, w, h, ipacked = struct.unpack_from(
                "<HHHHB", blob, pos)
            pos += 9
            palette = global_pal
            if ipacked & 0x80:
                size = 2 << (ipacked & 0x07)
                palette = np.frombuffer(
                    blob[pos:pos + 3 * size], dtype=np.uint8) \
                    .reshape(size, 3).astype(float)
                pos += 3 * size
            if palette is None:
                raise EvalError(f"{FNAME}: پالت GIF نیست")
            min_code = blob[pos]
            pos += 1
            data = bytearray()
            while blob[pos]:
                data += blob[pos + 1:pos + 1 + blob[pos]]
                pos += 1 + blob[pos]
            pos += 1
            indices = lzw_decode(bytes(data), min_code, w * h)
            if len(indices) < w * h:
                raise EvalError(f"{FNAME}: فریم GIF بریده است")
            idx = np.array(indices).reshape(h, w)
            if ipacked & 0x40:  # interlaced
                order = list(range(0, h, 8)) + \
                    list(range(4, h, 8)) + list(range(2, h, 4)) \
                    + list(range(1, h, 2))
                restored = np.zeros_like(idx)
                restored[order] = idx
                idx = restored
            if disposal == 3 and previous is not None:
                canvas = previous.copy()
            previous = canvas.copy()
            region = palette[np.clip(idx, 0,
                                     len(palette) - 1)]
            if transparent is not None:
                mask = idx != transparent
                sub = canvas[top:top + h, left:left + w]
                sub[mask] = region[mask]
                canvas[top:top + h, left:left + w] = sub
            else:
                canvas[top:top + h, left:left + w] = region
            frames.append(canvas.copy())
            delays.append(delay)
            if disposal == 2:
                canvas[top:top + h, left:left + w] = 0
            delay, transparent, disposal = 0, None, 0
        fps = 100 / delays[0] if delays and delays[0] else 0
        return frames, {"width": width, "height": height,
                        "fps": fps, "codec": "GIF",
                        "frames": len(frames), "loop": loop,
                        "delays": delays}

    # ---------------- dispatch ----------------
    def make_info(path, mode, fmt, info):
        fields = ["file", "mode", "format", "width", "height",
                  "frameRate", "frames", "duration", "codec",
                  "bytes"]
        fps = info.get("fps") or 0
        data = {"file": path, "mode": mode, "format": fmt,
                "width": num(info["width"]),
                "height": num(info["height"]),
                "frameRate": num(fps),
                "frames": num(info["frames"]),
                "duration": num(info["frames"] / fps if fps
                                else 0),
                "codec": info.get("codec", ""),
                "bytes": num(os.path.getsize(path))
                if os.path.exists(path) else num(0)}
        if info.get("loop") is not None:
            fields.append("loop")
            data["loop"] = num(info["loop"])
        return StructArray(fields, [[data]])

    def videoio(it, a):
        if len(a) < 2 or text_of(a[0]) is None or \
                text_of(a[0]).lower() not in (
                    "read", "write", "info", "frame"):
            raise EvalError(
                f"{FNAME} حالت می‌خواهد: videoio('read', path) یا "
                "videoio('write', path, frames) یا "
                "videoio('info', path) یا videoio('frame', path, k)")
        mode = text_of(a[0]).lower()
        path = text_of(a[1])
        if path is None:
            raise EvalError(f"{FNAME}: نام فایل رشته است")
        if mode == "write":
            if len(a) < 3:
                raise EvalError(f"{FNAME}: write فریم‌ها را "
                                "می‌خواهد")
            opts = H["name_value"](
                FNAME, a[3:], ["FrameRate", "Format", "Loop"])
            fps = 30.0
            if "FrameRate" in opts:
                try:
                    fps = float(H["scalar"](opts["FrameRate"]))
                except EvalError:
                    raise EvalError(f"{FNAME}: FrameRate عدد "
                                    "اسکالر است") from None
                if fps <= 0:
                    raise EvalError(f"{FNAME}: FrameRate مثبت است")
            fmt = (text_of(opts.get("Format", "")) or "").lower()
            if not fmt:
                ext = os.path.splitext(path)[1].lower()
                fmt = {".avi": "avi", ".gif": "gif"}.get(ext, "")
            if fmt not in ("avi", "gif"):
                raise EvalError(f"{FNAME}: Format 'avi' یا 'gif' "
                                "است")
            loop = 0
            if "Loop" in opts:
                try:
                    loop = int(H["scalar"](opts["Loop"]))
                except EvalError:
                    raise EvalError(f"{FNAME}: Loop عدد صحیح است") \
                        from None
            frames = frames_of(a[2])
            try:
                if fmt == "avi":
                    n = avi_write(path, frames, fps)
                else:
                    n = gif_write(path, frames, fps, loop)
            except OSError as e:
                raise EvalError(f"{FNAME}: فایل نوشته نشد: {path} "
                                f"({e.strerror or e})") from None
            info = make_info(path, mode, fmt, {
                "width": frames[0].shape[1],
                "height": frames[0].shape[0], "fps": fps,
                "frames": len(frames),
                "codec": "DIB" if fmt == "avi" else "GIF",
                "loop": loop if fmt == "gif" else None})
            return H["multi_out"](it, [num(n), info])

        try:
            with open(path, "rb") as fh:
                blob = fh.read()
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل خوانده نشد: {path} "
                            f"({e.strerror or e})") from None
        if blob[:4] == b"RIFF":
            frames, info_d = avi_read(blob, path)
            fmt = "avi"
        elif blob[:3] == b"GIF":
            frames, info_d = gif_read(blob, path)
            fmt = "gif"
        else:
            raise EvalError(f"{FNAME}: {path} نه AVI است نه GIF")
        info = make_info(path, mode, fmt, info_d)
        if mode == "info":
            return H["multi_out"](it, [info, info])
        if mode == "frame":
            if len(a) < 3:
                raise EvalError(f"{FNAME}: frame شمارهٔ فریم "
                                "می‌خواهد")
            try:
                k = int(H["scalar"](a[2]))
            except EvalError:
                raise EvalError(f"{FNAME}: شمارهٔ فریم عدد است") \
                    from None
            if not 1 <= k <= len(frames):
                raise EvalError(f"{FNAME}: فریم {k} نیست؛ "
                                f"{len(frames)} فریم هست")
            return H["multi_out"](it, [frames[k - 1], info])
        cell = CellArray([list(frames)])
        return H["multi_out"](it, [cell, info])

    help_text = (
        "[frames, info] = videoio('read', path) | [n, info] = "
        "videoio('write', path, frames, 'FrameRate', 30) | "
        "frame = videoio('frame', path, k)\n"
        "خواندن و نوشتن فریم ویدیو: AVI فشرده‌نشدهٔ واقعی "
        "(RIFF با avih و strh و strf و قطعه‌های movi و نمایهٔ "
        "idx1، فریم DIB بیست‌وچهار بیتی) که پخش‌کننده‌های "
        "استاندارد می‌خوانند، و GIF متحرک با فشرده‌سازی LZW، "
        "پالت median-cut، تأخیر هر فریم و شمار حلقه. فریم‌ها "
        "سلول تصویر HxWx3 در بازهٔ 0 تا 255 یا آرایهٔ HxWx3xN "
        "است و info ابعاد و نرخ فریم و شمار فریم و مدت را "
        "می‌دهد. کدک فشردهٔ AVI با خطای روشن رد می‌شود.\n"
        "مثال: frames = {200 * ones(16, 16, 3), "
        "100 * ones(16, 16, 3)}; videoio('write', "
        "fullfile(tempdir, 'taraz.avi'), frames, 'FrameRate', "
        "10); [F, info] = videoio('read', fullfile(tempdir, "
        "'taraz.avi'))")
    return {FNAME: (videoio, help_text, (-1, 2), "فایل و زمان")}
