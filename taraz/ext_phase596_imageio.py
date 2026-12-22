"""Phase 596: imageio -- PNG and JPEG read/write.

Stronger than the core grayscale imread/imwrite: colour and alpha
channels, PNG colour types 0/2/3/4/6 at bit depths 1-16 with
palette and tRNS transparency and Adam7 interlacing, PNG writing
with per-row filter choice, and a baseline JPEG codec (Huffman,
restart markers, 4:4:4/4:2:2/4:2:0/4:1:1 sampling on read;
quality-scaled quantisation and 4:2:0 or 4:4:4 on write).
Modes: imageio('read', path) -> [A, info] with A double in
0..255 (0..65535 for 16-bit PNG), imageio('write', path, A,
'Quality', q), imageio('info', path).  Progressive JPEG is
refused with a clear error.
"""
import math
import os
import struct
import zlib


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    FNAME = "imageio"

    def num(x):
        return np.array([[float(x)]])

    def make_info(path, mode, fmt, width, height, channels,
                  bit_depth, extra=None):
        fields = ["file", "mode", "format", "width", "height",
                  "channels", "bitDepth", "bytes"]
        data = {"file": path, "mode": mode, "format": fmt,
                "width": num(width), "height": num(height),
                "channels": num(channels),
                "bitDepth": num(bit_depth),
                "bytes": num(os.path.getsize(path))
                if os.path.exists(path) else num(0)}
        if extra:
            for k, v in extra.items():
                fields.append(k)
                data[k] = v
        return StructArray(fields, [[data]])

    # ---------------- PNG ----------------
    _PNG_SIG = b"\x89PNG\r\n\x1a\n"
    _ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8),
              (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2),
              (0, 1, 1, 2)]

    def png_unfilter(raw, width_px, height, bpp, row_bytes):
        out = bytearray()
        prev = bytearray(row_bytes)
        pos = 0
        for _y in range(height):
            if pos + 1 + row_bytes > len(raw):
                raise EvalError(f"{FNAME}: دادهٔ PNG بریده است")
            ftype = raw[pos]
            line = bytearray(raw[pos + 1:pos + 1 + row_bytes])
            pos += 1 + row_bytes
            if ftype == 0:
                pass
            elif ftype == 1:
                for i in range(bpp, row_bytes):
                    line[i] = (line[i] + line[i - bpp]) & 0xFF
            elif ftype == 2:
                for i in range(row_bytes):
                    line[i] = (line[i] + prev[i]) & 0xFF
            elif ftype == 3:
                for i in range(row_bytes):
                    left = line[i - bpp] if i >= bpp else 0
                    line[i] = (line[i] + (left + prev[i]) // 2) \
                        & 0xFF
            elif ftype == 4:
                for i in range(row_bytes):
                    a = line[i - bpp] if i >= bpp else 0
                    b = prev[i]
                    c = prev[i - bpp] if i >= bpp else 0
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    pred = a if pa <= pb and pa <= pc else \
                        b if pb <= pc else c
                    line[i] = (line[i] + pred) & 0xFF
            else:
                raise EvalError(f"{FNAME}: فیلتر PNG نوع {ftype} "
                                "ناشناخته است")
            out += line
            prev = line
        return bytes(out)

    def png_samples(data, width, height, channels, bit_depth):
        """Unfiltered bytes -> (height, width, channels) float."""
        if bit_depth == 16:
            arr = np.frombuffer(data, dtype=">u2").astype(float)
            return arr.reshape(height, width, channels)
        if bit_depth == 8:
            arr = np.frombuffer(data, dtype=np.uint8) \
                .astype(float)
            return arr.reshape(height, width, channels)
        # sub-byte: unpack MSB-first
        total = width * height * channels
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        # rows are byte-aligned; recompute per row
        row_bits = width * channels * bit_depth
        row_bytes = (row_bits + 7) // 8
        out = np.zeros(total)
        mask = (1 << bit_depth) - 1
        for y in range(height):
            row = data[y * row_bytes:(y + 1) * row_bytes]
            acc = int.from_bytes(row, "big")
            shift = row_bytes * 8 - bit_depth
            for x in range(width * channels):
                out[y * width * channels + x] = \
                    (acc >> shift) & mask
                shift -= bit_depth
        scale = 255.0 / mask
        return (out * scale).reshape(height, width, channels)

    def png_read(blob, path):
        if blob[:8] != _PNG_SIG:
            raise EvalError(f"{FNAME}: {path} فایل PNG نیست")
        pos = 8
        ihdr = palette = trns = None
        idat = bytearray()
        while pos + 8 <= len(blob):
            length = struct.unpack_from(">I", blob, pos)[0]
            ctype = blob[pos + 4:pos + 8]
            data = blob[pos + 8:pos + 8 + length]
            if len(data) < length:
                raise EvalError(f"{FNAME}: قطعهٔ PNG بریده است")
            if ctype == b"IHDR":
                ihdr = struct.unpack(">IIBBBBB", data)
            elif ctype == b"PLTE":
                palette = [tuple(data[i:i + 3])
                           for i in range(0, len(data), 3)]
            elif ctype == b"tRNS":
                trns = data
            elif ctype == b"IDAT":
                idat += data
            elif ctype == b"IEND":
                break
            pos += 12 + length
        if ihdr is None:
            raise EvalError(f"{FNAME}: سربرگ IHDR در PNG نیست")
        width, height, bit_depth, color_type, _comp, _filt, \
            interlace = ihdr
        channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
        if channels is None:
            raise EvalError(f"{FNAME}: نوع رنگ PNG {color_type} "
                            "ناشناخته است")
        try:
            raw = zlib.decompress(bytes(idat))
        except zlib.error as e:
            raise EvalError(f"{FNAME}: دادهٔ PNG باز نشد ({e})") \
                from None
        bits_per_pixel = channels * bit_depth
        bpp = max(1, bits_per_pixel // 8)

        def decode_pass(pw, ph, offset):
            row_bytes = (pw * bits_per_pixel + 7) // 8
            need = ph * (1 + row_bytes)
            data = png_unfilter(raw[offset:offset + need], pw, ph,
                                bpp, row_bytes)
            return png_samples(data, pw, ph, channels, bit_depth), \
                offset + need

        if interlace == 0:
            img, _ = decode_pass(width, height, 0)
        elif interlace == 1:
            img = np.zeros((height, width, channels))
            offset = 0
            for x0, y0, dx, dy in _ADAM7:
                pw = max(0, (width - x0 + dx - 1) // dx)
                ph = max(0, (height - y0 + dy - 1) // dy)
                if pw == 0 or ph == 0:
                    continue
                sub, offset = decode_pass(pw, ph, offset)
                img[y0::dy, x0::dx] = sub
        else:
            raise EvalError(f"{FNAME}: درهم‌تنیدگی PNG نوع "
                            f"{interlace} ناشناخته است")
        if color_type == 3:
            if palette is None:
                raise EvalError(f"{FNAME}: پالت PNG نیست")
            idx = np.clip(np.round(
                img[:, :, 0] * ((1 << bit_depth) - 1) / 255.0
                if bit_depth < 8 else img[:, :, 0]).astype(int),
                0, len(palette) - 1)
            pal = np.array(palette, dtype=float)
            rgb = pal[idx]
            if trns is not None:
                alpha = np.array(
                    [trns[i] if i < len(trns) else 255
                     for i in range(len(palette))], dtype=float)
                img = np.dstack([rgb, alpha[idx]])
                channels = 4
            else:
                img = rgb
                channels = 3
        elif color_type == 0 and trns is not None \
                and len(trns) >= 2:
            transparent = struct.unpack(">H", trns[:2])[0]
            if bit_depth < 16:
                transparent = transparent * 255.0 / \
                    ((1 << bit_depth) - 1)
            alpha = np.where(img[:, :, 0] == transparent,
                             0.0, 255.0)
            img = np.dstack([img, alpha])
            channels = 2
        if channels == 1:
            img = img[:, :, 0]
        return img, width, height, channels, bit_depth

    def png_write(path, img):
        """img: uint8 (h,w) or (h,w,3|4)."""
        if img.ndim == 2:
            height, width = img.shape
            channels, color_type = 1, 0
            rows = img.reshape(height, width, 1)
        else:
            height, width, channels = img.shape
            color_type = 2 if channels == 3 else 6
            rows = img
        raw = bytearray()
        prev = np.zeros(width * channels, dtype=np.int32)
        for y in range(height):
            line = rows[y].ravel().astype(np.int32)
            candidates = []
            for ftype in range(5):
                if ftype == 0:
                    filt = line
                elif ftype == 1:
                    left = np.zeros_like(line)
                    left[channels:] = line[:-channels]
                    filt = line - left
                elif ftype == 2:
                    filt = line - prev
                elif ftype == 3:
                    left = np.zeros_like(line)
                    left[channels:] = line[:-channels]
                    filt = line - (left + prev) // 2
                else:
                    left = np.zeros_like(line)
                    left[channels:] = line[:-channels]
                    up_left = np.zeros_like(line)
                    up_left[channels:] = prev[:-channels]
                    p = left + prev - up_left
                    pa = np.abs(p - left)
                    pb = np.abs(p - prev)
                    pc = np.abs(p - up_left)
                    pred = np.where((pa <= pb) & (pa <= pc), left,
                                    np.where(pb <= pc, prev,
                                             up_left))
                    filt = line - pred
                score = np.sum(np.abs(
                    filt.astype(np.int8).astype(np.int32)))
                candidates.append((score, ftype,
                                   (filt & 0xFF).astype(np.uint8)))
            _score, ftype, filt = min(candidates)
            raw.append(ftype)
            raw += filt.tobytes()
            prev = line

        def chunk(ctype, data):
            return struct.pack(">I", len(data)) + ctype + data + \
                struct.pack(">I", zlib.crc32(ctype + data)
                            & 0xFFFFFFFF)
        blob = _PNG_SIG
        blob += chunk(b"IHDR", struct.pack(
            ">IIBBBBB", width, height, 8, color_type, 0, 0, 0))
        blob += chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        blob += chunk(b"IEND", b"")
        with open(path, "wb") as fh:
            fh.write(blob)
        return len(blob)

    # ---------------- JPEG ----------------
    _ZIGZAG = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14,
        21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
        30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60,
        61, 54, 47, 55, 62, 63]
    _Q_LUM = [
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58,
        60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29,
        51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24,
        35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121,
        120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
    _Q_CHR = [
        17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99,
        99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99,
        99, 99, 99, 99] + [99] * 32
    # Annex K Huffman tables: (bits per length, symbols)
    _HUFF = {
        (0, 0): ([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
                 list(range(12))),
        (0, 1): ([0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
                 list(range(12))),
        (1, 0): ([0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1,
                  0x7D],
                 [0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05,
                  0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51,
                  0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81,
                  0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1,
                  0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62,
                  0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18,
                  0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29,
                  0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
                  0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
                  0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57,
                  0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66,
                  0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
                  0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84,
                  0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92,
                  0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
                  0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
                  0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5,
                  0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
                  0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA,
                  0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8,
                  0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5,
                  0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2,
                  0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9,
                  0xFA]),
        (1, 1): ([0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2,
                  0x77],
                 [0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05,
                  0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07,
                  0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08,
                  0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09,
                  0x23, 0x33, 0x52, 0xF0, 0x15, 0x62, 0x72,
                  0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25,
                  0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26, 0x27,
                  0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
                  0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47,
                  0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
                  0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65,
                  0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74,
                  0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82,
                  0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
                  0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
                  0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
                  0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3,
                  0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA,
                  0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8,
                  0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6,
                  0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4,
                  0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2,
                  0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9,
                  0xFA]),
    }
    _DCT = np.array([
        [(1 / math.sqrt(2) if u == 0 else 1.0)
         * math.sqrt(2 / 8)
         * math.cos((2 * x + 1) * u * math.pi / 16)
         for x in range(8)] for u in range(8)])

    def huff_codes(bits, symbols):
        codes, code, idx = {}, 0, 0
        for length in range(1, 17):
            for _ in range(bits[length - 1]):
                codes[symbols[idx]] = (code, length)
                idx += 1
                code += 1
            code <<= 1
        return codes

    def huff_decode_table(bits, symbols):
        table = {}
        for sym, (code, length) in huff_codes(bits,
                                              symbols).items():
            table[(length, code)] = sym
        return table

    class BitReader:
        def __init__(self, data):
            self.data, self.pos = data, 0
            self.acc, self.nbits = 0, 0
            self.marker = None

        def fill(self):
            while self.nbits <= 24 and self.pos < len(self.data):
                b = self.data[self.pos]
                if b == 0xFF:
                    nxt = self.data[self.pos + 1] \
                        if self.pos + 1 < len(self.data) else 0
                    if nxt == 0x00:
                        self.pos += 2
                    elif nxt == 0xFF:
                        self.pos += 1
                        continue
                    else:
                        self.marker = nxt
                        return
                else:
                    self.pos += 1
                self.acc = (self.acc << 8) | b
                self.nbits += 8

        def bits(self, n):
            if n == 0:
                return 0
            self.fill()
            if self.nbits < n:
                # pad with ones, as encoders pad the final byte
                self.acc = (self.acc << (n - self.nbits)) | \
                    ((1 << (n - self.nbits)) - 1)
                self.nbits = n
            shift = self.nbits - n
            value = (self.acc >> shift) & ((1 << n) - 1)
            self.acc &= (1 << shift) - 1 if shift else 0
            self.nbits = shift
            return value

        def decode(self, table):
            code = 0
            for length in range(1, 17):
                code = (code << 1) | self.bits(1)
                if (length, code) in table:
                    return table[(length, code)]
            raise EvalError(f"{FNAME}: کد هافمن JPEG نامعتبر")

        def align_restart(self):
            self.acc, self.nbits = 0, 0
            if self.marker is not None and \
                    0xD0 <= self.marker <= 0xD7:
                self.pos += 2
                self.marker = None

    def receive_extend(reader, size):
        if size == 0:
            return 0
        v = reader.bits(size)
        if v < (1 << (size - 1)):
            v -= (1 << size) - 1
        return v

    def jpeg_read(blob, path):
        if blob[:2] != b"\xff\xd8":
            raise EvalError(f"{FNAME}: {path} فایل JPEG نیست")
        pos = 2
        q_tables, h_tables = {}, {}
        frame = None
        restart_interval = 0
        scan_data = None
        scan_components = None
        while pos + 4 <= len(blob):
            if blob[pos] != 0xFF:
                raise EvalError(f"{FNAME}: نشانگر JPEG در آفست "
                                f"{pos} نیست")
            marker = blob[pos + 1]
            if marker == 0xD9:
                break
            if marker in (0xD8,) or 0xD0 <= marker <= 0xD7:
                pos += 2
                continue
            length = struct.unpack_from(">H", blob, pos + 2)[0]
            seg = blob[pos + 4:pos + 2 + length]
            if marker == 0xDB:  # DQT
                p = 0
                while p < len(seg):
                    pq, tq = seg[p] >> 4, seg[p] & 0x0F
                    p += 1
                    if pq == 0:
                        vals = list(seg[p:p + 64])
                        p += 64
                    else:
                        vals = [struct.unpack_from(
                            ">H", seg, p + 2 * i)[0]
                            for i in range(64)]
                        p += 128
                    table = np.zeros(64)
                    for i, v in enumerate(vals):
                        table[_ZIGZAG[i]] = v
                    q_tables[tq] = table.reshape(8, 8)
            elif marker == 0xC4:  # DHT
                p = 0
                while p < len(seg):
                    tc, th = seg[p] >> 4, seg[p] & 0x0F
                    bits = list(seg[p + 1:p + 17])
                    count = sum(bits)
                    symbols = list(seg[p + 17:p + 17 + count])
                    h_tables[(tc, th)] = huff_decode_table(
                        bits, symbols)
                    p += 17 + count
            elif marker in (0xC0, 0xC1):  # SOF0/SOF1
                precision = seg[0]
                height, width = struct.unpack_from(">HH", seg, 1)
                ncomp = seg[5]
                comps = []
                for i in range(ncomp):
                    cid, hv, tq = seg[6 + 3 * i:9 + 3 * i]
                    comps.append({"id": cid, "h": hv >> 4,
                                  "v": hv & 0x0F, "tq": tq})
                frame = (precision, width, height, comps)
            elif marker == 0xC2:
                raise EvalError(f"{FNAME}: JPEG پیش‌رونده "
                                "(progressive) پشتیبانی نمی‌شود")
            elif marker == 0xDD:  # DRI
                restart_interval = struct.unpack_from(
                    ">H", seg)[0]
            elif marker == 0xDA:  # SOS
                ncomp = seg[0]
                scan_components = []
                for i in range(ncomp):
                    cid, tt = seg[1 + 2 * i:3 + 2 * i]
                    scan_components.append(
                        (cid, tt >> 4, tt & 0x0F))
                scan_data = blob[pos + 2 + length:]
                break
            pos += 2 + length
        if frame is None or scan_data is None:
            raise EvalError(f"{FNAME}: قاب یا اسکن JPEG نیست")
        precision, width, height, comps = frame
        if precision != 8:
            raise EvalError(f"{FNAME}: دقت JPEG {precision} بیت "
                            "پشتیبانی نمی‌شود")
        if len(comps) not in (1, 3):
            raise EvalError(f"{FNAME}: JPEG با {len(comps)} مؤلفه "
                            "پشتیبانی نمی‌شود")
        for comp in comps:
            match = [s for s in scan_components
                     if s[0] == comp["id"]]
            if not match:
                raise EvalError(f"{FNAME}: مؤلفهٔ {comp['id']} در "
                                "اسکن نیست")
            comp["dc"] = h_tables[(0, match[0][1])]
            comp["ac"] = h_tables[(1, match[0][2])]
            comp["q"] = q_tables[comp["tq"]]
        hmax = max(c["h"] for c in comps)
        vmax = max(c["v"] for c in comps)
        mcu_w, mcu_h = hmax * 8, vmax * 8
        mcus_x = (width + mcu_w - 1) // mcu_w
        mcus_y = (height + mcu_h - 1) // mcu_h
        planes = []
        for comp in comps:
            pw = mcus_x * comp["h"] * 8
            ph = mcus_y * comp["v"] * 8
            planes.append(np.zeros((ph, pw)))
            comp["dc_pred"] = 0
        reader = BitReader(scan_data)
        mcu_count = 0
        for my in range(mcus_y):
            for mx in range(mcus_x):
                if restart_interval and mcu_count \
                        and mcu_count % restart_interval == 0:
                    reader.align_restart()
                    for comp in comps:
                        comp["dc_pred"] = 0
                for ci, comp in enumerate(comps):
                    for by in range(comp["v"]):
                        for bx in range(comp["h"]):
                            coeffs = np.zeros(64)
                            size = reader.decode(comp["dc"])
                            comp["dc_pred"] += receive_extend(
                                reader, size)
                            coeffs[0] = comp["dc_pred"]
                            k = 1
                            while k < 64:
                                rs = reader.decode(comp["ac"])
                                run, ssize = rs >> 4, rs & 0x0F
                                if ssize == 0:
                                    if run != 15:
                                        break
                                    k += 16
                                    continue
                                k += run
                                if k >= 64:
                                    break
                                coeffs[_ZIGZAG[k]] = \
                                    receive_extend(reader, ssize)
                                k += 1
                            block = coeffs.reshape(8, 8) * comp["q"]
                            pixels = _DCT.T @ block @ _DCT + 128
                            y0 = (my * comp["v"] + by) * 8
                            x0 = (mx * comp["h"] + bx) * 8
                            planes[ci][y0:y0 + 8, x0:x0 + 8] = \
                                pixels
                mcu_count += 1
        # upsample (nearest) and convert
        full = []
        for ci, comp in enumerate(comps):
            plane = planes[ci]
            fy, fx = vmax // comp["v"], hmax // comp["h"]
            if fy > 1 or fx > 1:
                plane = np.repeat(np.repeat(plane, fy, axis=0),
                                  fx, axis=1)
            full.append(plane[:height, :width])
        if len(comps) == 1:
            img = np.clip(np.round(full[0]), 0, 255)
            return img, width, height, 1, 8
        y, cb, cr = full
        r = y + 1.402 * (cr - 128)
        g = y - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)
        b = y + 1.772 * (cb - 128)
        img = np.clip(np.round(np.dstack([r, g, b])), 0, 255)
        return img, width, height, 3, 8

    def scaled_qtable(base, quality):
        quality = max(1, min(100, quality))
        scale = 5000 // quality if quality < 50 \
            else 200 - 2 * quality
        return np.array([max(1, (v * scale + 50) // 100)
                         for v in base]).reshape(8, 8)

    def jpeg_write(path, img, quality, subsampling):
        """img uint8 (h,w) or (h,w,3)."""
        if img.ndim == 2:
            height, width = img.shape
            planes = [img.astype(float)]
            sampling = [(1, 1)]
            qtables = [scaled_qtable(_Q_LUM, quality)]
            huff_ids = [(0, 0)]
        else:
            height, width = img.shape[:2]
            r = img[:, :, 0].astype(float)
            g = img[:, :, 1].astype(float)
            b = img[:, :, 2].astype(float)
            y = 0.299 * r + 0.587 * g + 0.114 * b
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
            if subsampling == "420":
                sampling = [(2, 2), (1, 1), (1, 1)]

                def down2(plane):
                    ph = (plane.shape[0] + 1) // 2 * 2
                    pw = (plane.shape[1] + 1) // 2 * 2
                    padded = np.pad(
                        plane, ((0, ph - plane.shape[0]),
                                (0, pw - plane.shape[1])),
                        mode="edge")
                    return padded.reshape(ph // 2, 2,
                                          pw // 2, 2).mean(
                                              axis=(1, 3))
                planes = [y, down2(cb), down2(cr)]
            else:
                sampling = [(1, 1), (1, 1), (1, 1)]
                planes = [y, cb, cr]
            qtables = [scaled_qtable(_Q_LUM, quality),
                       scaled_qtable(_Q_CHR, quality),
                       scaled_qtable(_Q_CHR, quality)]
            huff_ids = [(0, 0), (1, 1), (1, 1)]
        hmax = max(s[0] for s in sampling)
        vmax = max(s[1] for s in sampling)
        mcu_w, mcu_h = hmax * 8, vmax * 8
        mcus_x = (width + mcu_w - 1) // mcu_w
        mcus_y = (height + mcu_h - 1) // mcu_h
        padded = []
        for plane, (sh, sv) in zip(planes, sampling):
            pw, ph = mcus_x * sh * 8, mcus_y * sv * 8
            padded.append(np.pad(
                plane, ((0, ph - plane.shape[0]),
                        (0, pw - plane.shape[1])), mode="edge")
                if plane.shape != (ph, pw) else plane)
        enc_tables = {k: huff_codes(*v) for k, v in _HUFF.items()}

        class BitWriter:
            def __init__(self):
                self.out = bytearray()
                self.acc, self.nbits = 0, 0

            def put(self, code, length):
                self.acc = (self.acc << length) | code
                self.nbits += length
                while self.nbits >= 8:
                    byte = (self.acc >> (self.nbits - 8)) & 0xFF
                    self.out.append(byte)
                    if byte == 0xFF:
                        self.out.append(0)
                    self.nbits -= 8
                    self.acc &= (1 << self.nbits) - 1 \
                        if self.nbits else 0

            def finish(self):
                if self.nbits:
                    pad = 8 - self.nbits
                    self.put((1 << pad) - 1, pad)
                return bytes(self.out)

        writer = BitWriter()
        dc_pred = [0] * len(planes)

        def encode_value(value):
            if value == 0:
                return 0, 0
            size = abs(int(value)).bit_length()
            bits = value if value > 0 else value + (1 << size) - 1
            return size, bits

        for my in range(mcus_y):
            for mx in range(mcus_x):
                for ci, (sh, sv) in enumerate(sampling):
                    for by in range(sv):
                        for bx in range(sh):
                            y0 = (my * sv + by) * 8
                            x0 = (mx * sh + bx) * 8
                            block = padded[ci][y0:y0 + 8,
                                               x0:x0 + 8] - 128
                            coeffs = np.round(
                                (_DCT @ block @ _DCT.T)
                                / qtables[ci]).astype(int)
                            flat = [coeffs.ravel()[_ZIGZAG[k]]
                                    for k in range(64)]
                            dc_table = enc_tables[
                                (0, huff_ids[ci][0])]
                            ac_table = enc_tables[
                                (1, huff_ids[ci][1])]
                            diff = flat[0] - dc_pred[ci]
                            dc_pred[ci] = flat[0]
                            size, bits = encode_value(diff)
                            writer.put(dc_table[size][0],
                                       dc_table[size][1])
                            if size:
                                writer.put(bits, size)
                            run = 0
                            for k in range(1, 64):
                                if flat[k] == 0:
                                    run += 1
                                    continue
                                while run > 15:
                                    writer.put(ac_table[0xF0][0],
                                               ac_table[0xF0][1])
                                    run -= 16
                                size, bits = encode_value(flat[k])
                                sym = (run << 4) | size
                                writer.put(ac_table[sym][0],
                                           ac_table[sym][1])
                                writer.put(bits, size)
                                run = 0
                            if run:
                                writer.put(ac_table[0x00][0],
                                           ac_table[0x00][1])
        scan = writer.finish()

        def segment(marker, payload):
            return b"\xff" + bytes([marker]) + struct.pack(
                ">H", len(payload) + 2) + payload

        blob = bytearray(b"\xff\xd8")
        blob += segment(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01"
                              b"\x00\x01\x00\x00")
        for tq in sorted({0 if i == 0 else 1
                          for i in range(len(planes))}):
            table = qtables[0] if tq == 0 else qtables[1]
            vals = [int(table.ravel()[_ZIGZAG[k]])
                    for k in range(64)]
            blob += segment(0xDB, bytes([tq]) + bytes(vals))
        sof = bytes([8]) + struct.pack(">HH", height, width) + \
            bytes([len(planes)])
        for i, (sh, sv) in enumerate(sampling):
            sof += bytes([i + 1, (sh << 4) | sv,
                          0 if i == 0 else 1])
        blob += segment(0xC0, sof)
        used = set()
        for dc_id, ac_id in huff_ids:
            used.add((0, dc_id))
            used.add((1, ac_id))
        for tc, th in sorted(used):
            bits, symbols = _HUFF[(tc, th)]
            blob += segment(0xC4, bytes([(tc << 4) | th])
                            + bytes(bits) + bytes(symbols))
        sos = bytes([len(planes)])
        for i, (dc_id, ac_id) in enumerate(huff_ids):
            sos += bytes([i + 1, (dc_id << 4) | ac_id])
        sos += bytes([0, 63, 0])
        blob += segment(0xDA, sos)
        blob += scan
        blob += b"\xff\xd9"
        with open(path, "wb") as fh:
            fh.write(blob)
        return len(blob)

    # ---------------- dispatch ----------------
    def to_uint8(value):
        arr = H["as_array"](value)
        if type(arr) is not np.ndarray or arr.ndim not in (2, 3):
            raise EvalError(f"{FNAME}: تصویر ماتریس دوبعدی یا "
                            "HxWx3 یا HxWx4 است")
        if arr.ndim == 3 and arr.shape[2] not in (3, 4):
            raise EvalError(f"{FNAME}: شمار کانال تصویر 1 یا 3 "
                            "یا 4 است")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            raise EvalError(f"{FNAME}: پیکسل‌ها حقیقی متناهی‌اند")
        if arr.size and arr.min() >= 0 and arr.max() <= 1:
            arr = arr * 255
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)

    def imageio(it, a):
        if len(a) < 2 or text_of(a[0]) is None or \
                text_of(a[0]).lower() not in ("read", "write",
                                              "info"):
            raise EvalError(
                f"{FNAME} حالت می‌خواهد: imageio('read', path) یا "
                "imageio('write', path, A) یا imageio('info', path)")
        mode = text_of(a[0]).lower()
        path = text_of(a[1])
        if path is None:
            raise EvalError(f"{FNAME}: نام فایل رشته است")
        if mode == "write":
            if len(a) < 3:
                raise EvalError(f"{FNAME}: write تصویر می‌خواهد")
            opts = H["name_value"](
                FNAME, a[3:], ["Quality", "Format", "Subsampling"])
            fmt = (text_of(opts.get("Format", "")) or "").lower()
            if not fmt:
                ext = os.path.splitext(path)[1].lower()
                fmt = {".png": "png", ".jpg": "jpeg",
                       ".jpeg": "jpeg"}.get(ext, "")
            if fmt not in ("png", "jpeg", "jpg"):
                raise EvalError(f"{FNAME}: Format 'png' یا "
                                "'jpeg' است")
            quality = 90
            if "Quality" in opts:
                try:
                    quality = int(H["scalar"](opts["Quality"]))
                except EvalError:
                    raise EvalError(f"{FNAME}: Quality عدد "
                                    "اسکالر است") from None
                if not 1 <= quality <= 100:
                    raise EvalError(f"{FNAME}: Quality میان 1 و "
                                    "100 است")
            subsampling = (text_of(opts.get("Subsampling", "420"))
                           or "").lower()
            if subsampling not in ("420", "444"):
                raise EvalError(f"{FNAME}: Subsampling '420' یا "
                                "'444' است")
            img = to_uint8(a[2])
            try:
                if fmt == "png":
                    n = png_write(path, img)
                else:
                    if img.ndim == 3 and img.shape[2] == 4:
                        raise EvalError(
                            f"{FNAME}: JPEG کانال آلفا ندارد؛ "
                            "سه کانال بده یا PNG بنویس")
                    n = jpeg_write(path, img, quality, subsampling)
            except OSError as e:
                raise EvalError(f"{FNAME}: فایل نوشته نشد: {path} "
                                f"({e.strerror or e})") from None
            channels = 1 if img.ndim == 2 else img.shape[2]
            info = make_info(path, mode, fmt, img.shape[1],
                             img.shape[0], channels, 8)
            return H["multi_out"](it, [num(n), info])
        try:
            with open(path, "rb") as fh:
                blob = fh.read()
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل خوانده نشد: {path} "
                            f"({e.strerror or e})") from None
        if blob[:8] == _PNG_SIG:
            img, w, h, channels, bit_depth = png_read(blob, path)
            fmt = "png"
        elif blob[:2] == b"\xff\xd8":
            img, w, h, channels, bit_depth = jpeg_read(blob, path)
            fmt = "jpeg"
        else:
            raise EvalError(f"{FNAME}: {path} نه PNG است نه JPEG")
        info = make_info(path, mode, fmt, w, h, channels,
                         bit_depth)
        if mode == "info":
            return H["multi_out"](it, [info, info])
        return H["multi_out"](it, [img, info])

    help_text = (
        "[A, info] = imageio('read', path) | [n, info] = "
        "imageio('write', path, A, 'Quality', 90) | info = "
        "imageio('info', path)\n"
        "خواندن و نوشتن PNG و JPEG رنگی و آلفادار، قوی‌تر از "
        "imread و imwrite خاکستری هسته: PNG با نوع رنگ 0 و 2 و 3 "
        "و 4 و 6، عمق بیت 1 تا 16، پالت و شفافیت tRNS و "
        "درهم‌تنیدگی Adam7 در خواندن و انتخاب فیلتر هر سطر در "
        "نوشتن؛ JPEG پایه با هافمن و نشانگر restart و "
        "نمونه‌برداری 4:4:4 و 4:2:2 و 4:2:0 و 4:1:1 در خواندن "
        "و کیفیت و زیرنمونه‌برداری 420 یا 444 در نوشتن. A "
        "ماتریس double در بازهٔ 0 تا 255 است (16 بیت تا 65535) "
        "و در نوشتن بازهٔ 0 تا 1 مقیاس می‌شود. JPEG پیش‌رونده "
        "با خطای روشن رد می‌شود.\n"
        "مثال: A = zeros(16, 16, 3); A(:, :, 1) = 200; "
        "imageio('write', fullfile(tempdir, 'taraz.png'), A); "
        "[B, info] = imageio('read', fullfile(tempdir, "
        "'taraz.png'))")
    return {FNAME: (imageio, help_text, (-1, 2), "فایل و زمان")}
