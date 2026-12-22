"""Phase 204: WAV read/write/info (PCM 8/16/24/32 and IEEE float)."""
import os
import struct


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _path(v, fname):
        p = H["text_of"](v)
        if p is None or not p.strip():
            raise EvalError(f"{fname}: نام فایل رشتهٔ ناتهی است")
        return p

    def _parse_wav(path, fname):
        try:
            with open(path, "rb") as fh:
                blob = fh.read()
        except OSError as exc:
            raise EvalError(
                f"{fname}: فایل '{path}' خوانده نشد ({exc.strerror or exc})"
            ) from None
        if len(blob) < 44 or blob[0:4] != b"RIFF" or blob[8:12] != b"WAVE":
            raise EvalError(f"{fname}: '{path}' فایل WAV معتبر نیست")
        fmt = None
        data = None
        pos = 12
        while pos + 8 <= len(blob):
            tag = blob[pos:pos + 4]
            size = struct.unpack_from("<I", blob, pos + 4)[0]
            body = blob[pos + 8:pos + 8 + size]
            if len(body) < size:
                raise EvalError(f"{fname}: فایل WAV بریده است (chunk ناقص)")
            if tag == b"fmt ":
                if size < 16:
                    raise EvalError(f"{fname}: بخش fmt فایل WAV ناقص است")
                audio_format, channels, rate, _br, _ba, bits = \
                    struct.unpack_from("<HHIIHH", body, 0)
                if audio_format == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE
                    if size < 40:
                        raise EvalError(f"{fname}: fmt توسعه‌یافته ناقص است")
                    audio_format = struct.unpack_from("<H", body, 24)[0]
                fmt = (audio_format, channels, rate, bits)
            elif tag == b"data":
                data = body
            pos += 8 + size + (size % 2)
        if fmt is None or data is None:
            raise EvalError(f"{fname}: فایل WAV بخش fmt یا data ندارد")
        audio_format, channels, rate, bits = fmt
        if channels < 1 or rate < 1:
            raise EvalError(f"{fname}: کانال یا نرخ نمونهٔ WAV نامعتبر است")
        if audio_format == 1 and bits in (8, 16, 24, 32):
            kind = "PCM"
        elif audio_format == 3 and bits in (32, 64):
            kind = "Float"
        else:
            raise EvalError(
                f"{fname}: قالب WAV پشتیبانی نمی‌شود "
                f"(format={audio_format}, bits={bits})؛ PCM یا Float لازم است")
        bytes_per = bits // 8
        frame = bytes_per * channels
        total = len(data) // frame
        return kind, channels, rate, bits, total, data[:total * frame]

    def _decode(kind, bits, channels, raw):
        if kind == "Float":
            dtype = "<f4" if bits == 32 else "<f8"
            vals = np.frombuffer(raw, dtype=dtype).astype(float)
        elif bits == 8:
            vals = (np.frombuffer(raw, dtype=np.uint8).astype(float)
                    - 128.0) / 128.0
        elif bits == 16:
            vals = np.frombuffer(raw, dtype="<i2").astype(float) / 32768.0
        elif bits == 24:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            ints = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8)
                    | (b[:, 2].astype(np.int32) << 16))
            ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
            vals = ints.astype(float) / 8388608.0
        else:
            vals = np.frombuffer(raw, dtype="<i4").astype(float) \
                / 2147483648.0
        return vals.reshape(-1, channels)

    def audioread(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "audioread یک یا دو ورودی می‌خواهد: "
                "[y, fs] = audioread(filename, [start end])")
        path = _path(a[0], "audioread")
        kind, channels, rate, bits, total, raw = _parse_wav(path, "audioread")
        y = _decode(kind, bits, channels, raw)
        if len(a) == 2:
            rng = H["as_array"](a[1])
            if not isinstance(rng, np.ndarray) or rng.size != 2 \
                    or np.iscomplexobj(rng):
                raise EvalError(
                    "audioread: بازهٔ نمونه [start end] یک‌مبناست")
            start, end = float(rng.ravel()[0]), float(rng.ravel()[1])
            if start != int(start) or start < 1:
                raise EvalError("audioread: start عدد صحیح از 1 است")
            if end != float("inf") and (end != int(end) or end < start):
                raise EvalError(
                    "audioread: end عدد صحیح دست‌کم start یا Inf است")
            if start > total:
                raise EvalError(
                    f"audioread: start={int(start)} از شمار نمونه‌ها "
                    f"({total}) بیشتر است")
            end = total if end == float("inf") else min(int(end), total)
            y = y[int(start) - 1:end]
        return H["multi_out"](it, [y, np.array([[float(rate)]])])

    def audiowrite(it, a):
        if len(a) < 3:
            raise EvalError(
                "audiowrite سه ورودی می‌خواهد: "
                "audiowrite(filename, y, fs, 'BitsPerSample', 16)")
        path = _path(a[0], "audiowrite")
        y = H["as_array"](a[1])
        if not isinstance(y, np.ndarray) or np.iscomplexobj(y) \
                or y.ndim != 2 or y.size == 0:
            raise EvalError(
                "audiowrite: y ماتریس نمونه×کانال حقیقی و ناتهی است")
        y = np.asarray(y, dtype=float)
        if not np.all(np.isfinite(y)):
            raise EvalError("audiowrite: نمونه‌ها نباید NaN یا Inf باشند")
        fs_arr = H["as_array"](a[2])
        if not isinstance(fs_arr, np.ndarray) or fs_arr.size != 1:
            raise EvalError("audiowrite: fs نرخ نمونهٔ اسکالر است")
        fs = float(fs_arr.ravel()[0])
        if fs != int(fs) or fs < 1:
            raise EvalError("audiowrite: fs باید عدد صحیح مثبت باشد")
        opts = H["name_value"]("audiowrite", a[3:], ["BitsPerSample"])
        bits = 16
        if "BitsPerSample" in opts:
            bv = H["as_array"](opts["BitsPerSample"])
            if not isinstance(bv, np.ndarray) or bv.size != 1:
                raise EvalError("audiowrite: BitsPerSample اسکالر است")
            bits = int(bv.ravel()[0])
            if bits not in (8, 16, 24, 32):
                raise EvalError(
                    "audiowrite: BitsPerSample یکی از 8 و 16 و 24 و 32 است")
        channels = y.shape[1]
        clipped = np.clip(y, -1.0, 1.0)  # MATLAB clips out-of-range
        flat = clipped.ravel()
        if bits == 8:
            raw = np.clip(np.round(flat * 128.0) + 128, 0, 255) \
                .astype(np.uint8).tobytes()
        elif bits == 16:
            raw = np.clip(np.round(flat * 32768.0), -32768, 32767) \
                .astype("<i2").tobytes()
        elif bits == 24:
            ints = np.clip(np.round(flat * 8388608.0),
                           -8388608, 8388607).astype(np.int32)
            u = (ints & 0xFFFFFF).astype(np.uint32)
            raw = np.column_stack([u & 0xFF, (u >> 8) & 0xFF,
                                   (u >> 16) & 0xFF]) \
                .astype(np.uint8).tobytes()
        else:
            raw = np.clip(np.round(flat * 2147483648.0),
                          -2147483648, 2147483647).astype("<i4").tobytes()
        block_align = channels * bits // 8
        fmt = struct.pack("<HHIIHH", 1, channels, int(fs),
                          int(fs) * block_align, block_align, bits)
        pad = b"\x00" if len(raw) % 2 else b""
        riff_size = 4 + (8 + len(fmt)) + (8 + len(raw) + len(pad))
        blob = (b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
                + b"fmt " + struct.pack("<I", len(fmt)) + fmt
                + b"data" + struct.pack("<I", len(raw)) + raw + pad)
        try:
            with open(path, "wb") as fh:
                fh.write(blob)
        except OSError as exc:
            raise EvalError(
                f"audiowrite: فایل '{path}' نوشته نشد "
                f"({exc.strerror or exc})") from None
        return H["empty_array"]()

    def audioinfo(it, a):
        if len(a) != 1:
            raise EvalError("audioinfo یک ورودی می‌خواهد: info = audioinfo(filename)")
        path = _path(a[0], "audioinfo")
        kind, channels, rate, bits, total, _raw = _parse_wav(path, "audioinfo")
        fields = ["Filename", "SampleRate", "NumChannels", "BitsPerSample",
                  "TotalSamples", "Duration", "AudioFormat"]
        return H["StructArray"](fields, [[{
            "Filename": os.path.abspath(path),
            "SampleRate": np.array([[float(rate)]]),
            "NumChannels": np.array([[float(channels)]]),
            "BitsPerSample": np.array([[float(bits)]]),
            "TotalSamples": np.array([[float(total)]]),
            "Duration": np.array([[total / rate]]),
            "AudioFormat": kind}]])

    cat = "فایل و زمان"
    return {
        "audioread": (audioread,
                      "[y, fs] = audioread(filename, [start end])\n"
                      "خواندن فایل WAV (PCM هشت تا 32 بیت و Float)؛ y ماتریس "
                      "نمونه×کانال در بازهٔ ‎[-1, 1]‎ و fs نرخ نمونه است. بازهٔ "
                      "اختیاری [start end] یک‌مبناست و end می‌تواند Inf باشد.\n"
                      "مثال: audiowrite(fullfile(tempdir, 'taraz_demo.wav'), [0; 0.5], 8000); [y, fs] = audioread(fullfile(tempdir, 'taraz_demo.wav'));",
                      (-1, 2), cat),
        "audiowrite": (audiowrite,
                       "audiowrite(filename, y, fs, 'BitsPerSample', 16)\n"
                       "نوشتن ماتریس نمونه×کانال y در فایل WAV با نرخ fs؛ "
                       "BitsPerSample یکی از 8 و 16 و 24 و 32 است (پیش‌فرض 16) "
                       "و مقادیر بیرون از ‎[-1, 1]‎ بریده می‌شوند.\n"
                       "مثال: audiowrite(fullfile(tempdir, 'taraz_demo.wav'), [0; 0.5; -0.5], 8000);",
                       (-1, 0), cat),
        "audioinfo": (audioinfo,
                      "info = audioinfo(filename)\n"
                      "مشخصات فایل WAV در یک ساختار: نرخ نمونه، شمار کانال، بیت "
                      "هر نمونه، شمار نمونه، مدت به ثانیه و قالب.\n"
                      "مثال: audiowrite(fullfile(tempdir, 'taraz_demo.wav'), [0; 0.5], 8000); info = audioinfo(fullfile(tempdir, 'taraz_demo.wav'));",
                      (1, 1), cat),
    }
