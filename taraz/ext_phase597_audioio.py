"""Phase 597: audioio -- WAV and FLAC read/write.

Stronger than the core/ext WAV support: a complete FLAC codec --
verbatim, constant, fixed-predictor and LPC subframes with Rice
residuals and partition search, stereo decorrelation
(left/side, right/side, mid/side chosen by exact encoded size),
wasted-bits, CRC-8/CRC-16 verification, STREAMINFO MD5 and
Vorbis-comment metadata -- plus WAV PCM 8/16/24/32, IEEE float,
WAVE_FORMAT_EXTENSIBLE, RF64 and LIST INFO metadata.  Modes:
audioio('read', path [, [start end]]) -> [y, fs, info] with y
samples-by-channels in [-1, 1], audioio('write', path, y, fs),
audioio('info', path).
"""
import hashlib
import math
import os
import struct


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    FNAME = "audioio"

    def num(x):
        return np.array([[float(x)]])

    # ---------------- bit I/O (MSB first) ----------------
    class BitWriter:
        def __init__(self):
            self.out = bytearray()
            self.acc, self.nbits = 0, 0

        def put(self, value, nbits):
            if nbits == 0:
                return
            self.acc = (self.acc << nbits) | (value
                                               & ((1 << nbits) - 1))
            self.nbits += nbits
            while self.nbits >= 8:
                self.out.append(
                    (self.acc >> (self.nbits - 8)) & 0xFF)
                self.nbits -= 8
                self.acc &= (1 << self.nbits) - 1 \
                    if self.nbits else 0

        def put_signed(self, value, nbits):
            self.put(value & ((1 << nbits) - 1), nbits)

        def align(self):
            if self.nbits:
                self.put(0, 8 - self.nbits)

        def bytes(self):
            self.align()
            return bytes(self.out)

    class BitReader:
        def __init__(self, data, pos=0):
            self.data, self.pos = data, pos
            self.acc, self.nbits = 0, 0

        def get(self, nbits):
            while self.nbits < nbits:
                if self.pos >= len(self.data):
                    raise EvalError(f"{FNAME}: جریان FLAC بریده "
                                    "است")
                self.acc = (self.acc << 8) | self.data[self.pos]
                self.pos += 1
                self.nbits += 8
            shift = self.nbits - nbits
            value = (self.acc >> shift) & ((1 << nbits) - 1) \
                if nbits else 0
            self.acc &= (1 << shift) - 1 if shift else 0
            self.nbits = shift
            return value

        def get_signed(self, nbits):
            v = self.get(nbits)
            if v >= (1 << (nbits - 1)):
                v -= 1 << nbits
            return v

        def align(self):
            self.acc, self.nbits = 0, 0

    def crc8(data):
        crc = 0
        for b in data:
            crc ^= b
            for _ in range(8):
                crc = ((crc << 1) ^ 0x07) & 0xFF \
                    if crc & 0x80 else (crc << 1) & 0xFF
        return crc

    def crc16(data):
        crc = 0
        for b in data:
            crc ^= b << 8
            for _ in range(8):
                crc = ((crc << 1) ^ 0x8005) & 0xFFFF \
                    if crc & 0x8000 else (crc << 1) & 0xFFFF
        return crc

    # ---------------- FLAC residual coding ----------------
    def rice_plan(residuals, blocksize, order):
        """Best (bits, partition_order, params) for residuals."""
        unsigned = np.array(
            [2 * v if v >= 0 else -2 * v - 1 for v in residuals],
            dtype=np.int64)
        best = None
        max_po = 0
        while blocksize % (1 << (max_po + 1)) == 0 \
                and max_po < 8:
            max_po += 1
        for po in range(max_po + 1):
            parts = 1 << po
            per = blocksize // parts
            if per - order < 0:
                continue
            total = 2 + 4
            params = []
            offset = 0
            for p in range(parts):
                count = per - order if p == 0 else per
                chunk = unsigned[offset:offset + count]
                offset += count
                best_param, best_bits = None, None
                for param in range(15):
                    bits = int(np.sum((chunk >> param)
                                      + 1 + param))
                    if best_bits is None or bits < best_bits:
                        best_param, best_bits = param, bits
                # escape: raw bps per sample (5-bit field = 31
                # max; use 30 as a safe upper estimate here,
                # exact bps applied by caller via param None)
                params.append(best_param)
                total += 4 + best_bits
            if best is None or total < best[0]:
                best = (total, po, params)
        return best

    def rice_encode(writer, residuals, blocksize, order, plan):
        _bits, po, params = plan
        writer.put(0, 2)      # 4-bit Rice parameter method
        writer.put(po, 4)
        parts = 1 << po
        per = blocksize // parts
        offset = 0
        for p in range(parts):
            count = per - order if p == 0 else per
            param = params[p]
            writer.put(param, 4)
            for v in residuals[offset:offset + count]:
                u = 2 * v if v >= 0 else -2 * v - 1
                writer.put(0, u >> param)
                writer.put(1, 1)
                if param:
                    writer.put(u & ((1 << param) - 1), param)
            offset += count

    def rice_decode(reader, blocksize, order):
        method = reader.get(2)
        if method not in (0, 1):
            raise EvalError(f"{FNAME}: روش کدگذاری باقیماندهٔ "
                            f"FLAC {method} ناشناخته است")
        param_bits = 4 if method == 0 else 5
        escape = (1 << param_bits) - 1
        po = reader.get(4)
        parts = 1 << po
        if blocksize % parts:
            raise EvalError(f"{FNAME}: مرتبهٔ افراز FLAC با "
                            "اندازهٔ بلوک نمی‌خواند")
        per = blocksize // parts
        residuals = []
        for p in range(parts):
            count = per - order if p == 0 else per
            param = reader.get(param_bits)
            if param == escape:
                raw_bps = reader.get(5)
                for _ in range(count):
                    residuals.append(
                        reader.get_signed(raw_bps)
                        if raw_bps else 0)
            else:
                for _ in range(count):
                    q = 0
                    while reader.get(1) == 0:
                        q += 1
                        if q > 1000000:
                            raise EvalError(
                                f"{FNAME}: کد Rice FLAC خراب است")
                    u = (q << param) | reader.get(param)
                    residuals.append(u // 2 if u % 2 == 0
                                     else -(u // 2) - 1)
        return residuals

    _FIXED_COEF = {0: [], 1: [1], 2: [2, -1], 3: [3, -3, 1],
                   4: [4, -6, 4, -1]}

    def fixed_residuals(samples, order):
        coef = _FIXED_COEF[order]
        out = []
        for n in range(order, len(samples)):
            pred = sum(coef[i] * samples[n - 1 - i]
                       for i in range(order))
            out.append(samples[n] - pred)
        return out

    def lpc_coefficients(samples, order):
        """Autocorrelation LPC via Levinson-Durbin; returns
        (quantised coefficients, shift, precision) or None."""
        x = np.array(samples, dtype=float)
        if len(x) <= order or np.all(x == 0):
            return None
        x = x - np.mean(x)
        r = np.array([np.dot(x[:len(x) - k], x[k:])
                      for k in range(order + 1)])
        if r[0] == 0:
            return None
        a = np.zeros(order)
        e = r[0]
        for i in range(order):
            acc = r[i + 1] - np.dot(a[:i], r[i:0:-1]) if i else \
                r[1]
            k = acc / e
            if abs(k) >= 1:
                return None
            a_new = a.copy()
            a_new[i] = k
            for j in range(i):
                a_new[j] = a[j] - k * a[i - 1 - j]
            a = a_new
            e *= 1 - k * k
            if e <= 0:
                return None
        precision = 15
        max_coef = np.max(np.abs(a)) if order else 0
        if max_coef == 0:
            return None
        shift = int(math.floor(math.log2(
            (1 << (precision - 1)) - 1) - math.log2(max_coef)))
        shift = max(-16, min(15, shift))
        qcoef = [int(round(c * (1 << shift))) if shift >= 0
                 else int(round(c / (1 << -shift))) for c in a]
        limit = (1 << (precision - 1)) - 1
        qcoef = [max(-limit - 1, min(limit, q)) for q in qcoef]
        if all(q == 0 for q in qcoef):
            return None
        return qcoef, shift, precision

    def lpc_residuals(samples, qcoef, shift):
        order = len(qcoef)
        out = []
        for n in range(order, len(samples)):
            acc = sum(qcoef[i] * samples[n - 1 - i]
                      for i in range(order))
            pred = acc >> shift if shift >= 0 else acc << -shift
            out.append(samples[n] - pred)
        return out

    def subframe_plan(samples, bps):
        """Choose the smallest subframe encoding; returns
        (bits, kind, payload...) plan tuple."""
        n = len(samples)
        # wasted bits
        wasted = 0
        if any(samples):
            while wasted < bps - 1 and all(
                    s % (1 << (wasted + 1)) == 0 for s in samples):
                wasted += 1
        eff_bps = bps - wasted
        work = [s >> wasted for s in samples]
        header_bits = 8 + (wasted + 1 if wasted else 0)
        candidates = []
        if len(set(work)) == 1:
            candidates.append((header_bits + eff_bps, "constant",
                               work[0]))
        candidates.append((header_bits + n * eff_bps, "verbatim",
                           work))
        for order in range(5):
            if n <= order:
                continue
            residuals = fixed_residuals(work, order)
            plan = rice_plan(residuals, n, order)
            bits = header_bits + order * eff_bps + plan[0]
            candidates.append((bits, "fixed", order, work,
                               residuals, plan))
        for order in (4, 8, 12):
            if n <= order + 16:
                continue
            got = lpc_coefficients(work, order)
            if got is None:
                continue
            qcoef, shift, precision = got
            residuals = lpc_residuals(work, qcoef, shift)
            plan = rice_plan(residuals, n, order)
            bits = header_bits + order * eff_bps + 4 + 5 + \
                order * precision + plan[0]
            candidates.append((bits, "lpc", qcoef, shift,
                               precision, work, residuals, plan))
        best = min(candidates, key=lambda c: c[0])
        return best, wasted, eff_bps

    def subframe_encode(writer, samples, bps, planned=None):
        plan, wasted, eff_bps = planned or subframe_plan(samples, bps)
        kind = plan[1]
        writer.put(0, 1)
        if kind == "constant":
            writer.put(0, 6)
        elif kind == "verbatim":
            writer.put(1, 6)
        elif kind == "fixed":
            writer.put(0b001000 | plan[2], 6)
        else:
            writer.put(0b100000 | (len(plan[2]) - 1), 6)
        if wasted:
            writer.put(1, 1)
            writer.put(0, wasted - 1)
            writer.put(1, 1)
        else:
            writer.put(0, 1)
        if kind == "constant":
            writer.put_signed(plan[2], eff_bps)
        elif kind == "verbatim":
            for s in plan[2]:
                writer.put_signed(s, eff_bps)
        elif kind == "fixed":
            _bits, _k, order, work, residuals, rplan = plan
            for s in work[:order]:
                writer.put_signed(s, eff_bps)
            rice_encode(writer, residuals, len(work), order,
                        rplan)
        else:
            _bits, _k, qcoef, shift, precision, work, residuals, \
                rplan = plan
            order = len(qcoef)
            for s in work[:order]:
                writer.put_signed(s, eff_bps)
            writer.put(precision - 1, 4)
            writer.put_signed(shift, 5)
            for q in qcoef:
                writer.put_signed(q, precision)
            rice_encode(writer, residuals, len(work), order,
                        rplan)
        return plan[0]

    def subframe_decode(reader, blocksize, bps):
        if reader.get(1) != 0:
            raise EvalError(f"{FNAME}: بیت پد زیرقاب FLAC یک است")
        stype = reader.get(6)
        wasted = 0
        if reader.get(1):
            wasted = 1
            while reader.get(1) == 0:
                wasted += 1
        eff_bps = bps - wasted
        if stype == 0:
            samples = [reader.get_signed(eff_bps)] * blocksize
        elif stype == 1:
            samples = [reader.get_signed(eff_bps)
                       for _ in range(blocksize)]
        elif 0b001000 <= stype <= 0b001100:
            order = stype & 0b111
            samples = [reader.get_signed(eff_bps)
                       for _ in range(order)]
            residuals = rice_decode(reader, blocksize, order)
            coef = _FIXED_COEF[order]
            for r in residuals:
                pred = sum(coef[i] * samples[-1 - i]
                           for i in range(order))
                samples.append(r + pred)
        elif stype & 0b100000:
            order = (stype & 0b011111) + 1
            samples = [reader.get_signed(eff_bps)
                       for _ in range(order)]
            precision = reader.get(4) + 1
            if precision == 16:
                raise EvalError(f"{FNAME}: دقت LPC در FLAC "
                                "نامعتبر است")
            shift = reader.get_signed(5)
            qcoef = [reader.get_signed(precision)
                     for _ in range(order)]
            residuals = rice_decode(reader, blocksize, order)
            for r in residuals:
                acc = sum(qcoef[i] * samples[-1 - i]
                           for i in range(order))
                pred = acc >> shift if shift >= 0 \
                    else acc << -shift
                samples.append(r + pred)
        else:
            raise EvalError(f"{FNAME}: نوع زیرقاب FLAC "
                            f"{stype:06b} پشتیبانی نمی‌شود")
        if wasted:
            samples = [s << wasted for s in samples]
        return samples

    def utf8_number_encode(value):
        if value < 0x80:
            return bytes([value])
        for nbytes, limit in ((2, 0x800), (3, 0x10000),
                              (4, 0x200000), (5, 0x4000000),
                              (6, 0x80000000),
                              (7, 0x1000000000)):
            if value < limit:
                bits = 7 + 5 * (nbytes - 1) if nbytes < 7 else 36
                first_bits = bits - 6 * (nbytes - 1)
                out = bytearray()
                prefix = (0xFF << (8 - nbytes)) & 0xFF \
                    if nbytes < 7 else 0xFE
                out.append(prefix |
                           (value >> (6 * (nbytes - 1))))
                for i in range(nbytes - 2, -1, -1):
                    out.append(0x80 | ((value >> (6 * i)) & 0x3F))
                return bytes(out)
        raise EvalError(f"{FNAME}: شمارهٔ قاب FLAC بزرگ است")

    def utf8_number_decode(data, pos):
        first = data[pos]
        if first < 0x80:
            return first, pos + 1
        nbytes = 0
        mask = 0x80
        while first & mask:
            nbytes += 1
            mask >>= 1
        if nbytes < 2 or nbytes > 7:
            raise EvalError(f"{FNAME}: شمارهٔ قاب FLAC نامعتبر")
        value = first & (0xFF >> (nbytes + 1)) \
            if nbytes < 7 else 0
        for i in range(1, nbytes):
            b = data[pos + i]
            if b & 0xC0 != 0x80:
                raise EvalError(f"{FNAME}: شمارهٔ قاب FLAC "
                                "نامعتبر")
            value = (value << 6) | (b & 0x3F)
        return value, pos + nbytes

    _BLOCKSIZE_CODES = {192: 1, 576: 2, 1152: 3, 2304: 4,
                        4608: 5, 256: 8, 512: 9, 1024: 10,
                        2048: 11, 4096: 12, 8192: 13,
                        16384: 14, 32768: 15}
    _RATE_CODES = {88200: 1, 176400: 2, 192000: 3, 8000: 4,
                   16000: 5, 22050: 6, 24000: 7, 32000: 8,
                   44100: 9, 48000: 10, 96000: 11}
    _BPS_CODES = {8: 1, 12: 2, 16: 4, 20: 5, 24: 6}

    def flac_frame(samples_by_channel, fs, bps, frame_number):
        """samples_by_channel: list of int lists (equal length)."""
        channels = len(samples_by_channel)
        blocksize = len(samples_by_channel[0])
        # choose channel assignment by exact subframe size
        modes = []
        if channels == 2:
            left, right = samples_by_channel
            side = [l - r for l, r in zip(left, right)]
            mid = [(l + r) >> 1 for l, r in zip(left, right)]
            modes = [
                (1, [(left, bps), (right, bps)]),
                (8, [(left, bps), (side, bps + 1)]),
                (9, [(side, bps + 1), (right, bps)]),
                (10, [(mid, bps), (side, bps + 1)]),
            ]
        else:
            modes = [(channels - 1,
                      [(s, bps) for s in samples_by_channel])]
        best = None
        for assign, chans in modes:
            plans = [subframe_plan(s, b) for s, b in chans]
            total = sum(p[0][0] for p in plans)
            if best is None or total < best[0]:
                best = (total, assign, chans, plans)
        _total, assign, chans, plans = best

        header = bytearray()
        bs_code = _BLOCKSIZE_CODES.get(blocksize, 0)
        rate_code = _RATE_CODES.get(fs, 0)
        bps_code = _BPS_CODES.get(bps, 0)
        writer = BitWriter()
        writer.put(0b11111111111110, 14)
        writer.put(0, 1)       # reserved
        writer.put(0, 1)       # fixed blocksize strategy
        writer.put(bs_code, 4)
        writer.put(rate_code, 4)
        writer.put(assign, 4)
        writer.put(bps_code, 3)
        writer.put(0, 1)       # reserved
        header = bytearray(writer.bytes())
        header += utf8_number_encode(frame_number)
        if bs_code == 0:
            # 16-bit blocksize-1 follows the frame number; use
            # code 7 semantics by rewriting the code nibble
            header[2] = (7 << 4) | (header[2] & 0x0F)
            header += struct.pack(">H", blocksize - 1)
        if rate_code == 0:
            header[2] = (header[2] & 0xF0) | 13
            header += struct.pack(">H", fs)
        header.append(crc8(bytes(header)))

        body = BitWriter()
        for (samples, b), planned in zip(chans, plans):
            subframe_encode(body, samples, b, planned)
        frame = bytes(header) + body.bytes()
        frame += struct.pack(">H", crc16(frame))
        return frame

    def flac_write(path, y, fs, bps, metadata):
        channels = y.shape[1]
        total = y.shape[0]
        scale = (1 << (bps - 1))
        ints = np.clip(np.round(y * scale), -scale, scale - 1) \
            .astype(np.int64)
        # MD5 of interleaved little-endian PCM
        pcm = bytearray()
        bytes_per = (bps + 7) // 8
        for row in ints:
            for v in row:
                pcm += int(v).to_bytes(bytes_per, "little",
                                       signed=True)
        md5 = hashlib.md5(bytes(pcm)).digest()
        blocksize = 4096
        frames = []
        frame_number = 0
        for start in range(0, max(total, 1), blocksize):
            chunk = ints[start:start + blocksize]
            if len(chunk) == 0:
                chunk = np.zeros((1, channels), dtype=np.int64)
            by_channel = [[int(v) for v in chunk[:, c]]
                          for c in range(channels)]
            frames.append(flac_frame(by_channel, fs, bps,
                                     frame_number))
            frame_number += 1
        frame_sizes = [len(f) for f in frames]
        block_sizes = [min(blocksize, total - start)
                       for start in range(0, max(total, 1),
                                          blocksize)]
        streaminfo = struct.pack(
            ">HH", min(block_sizes), max(block_sizes))
        streaminfo += min(frame_sizes).to_bytes(3, "big")
        streaminfo += max(frame_sizes).to_bytes(3, "big")
        packed = (fs << (3 + 5 + 36)) | ((channels - 1)
                                         << (5 + 36)) | \
            ((bps - 1) << 36) | total
        streaminfo += packed.to_bytes(8, "big") + md5
        blocks = [(0, streaminfo)]
        if metadata:
            vendor = b"Taraz audioio (phase 597)"
            comment = struct.pack("<I", len(vendor)) + vendor
            items = [f"{k.upper()}={v}".encode("utf-8")
                     for k, v in metadata.items()]
            comment += struct.pack("<I", len(items))
            for item in items:
                comment += struct.pack("<I", len(item)) + item
            blocks.append((4, comment))
        blob = bytearray(b"fLaC")
        for i, (btype, data) in enumerate(blocks):
            last = 0x80 if i == len(blocks) - 1 else 0
            blob.append(last | btype)
            blob += len(data).to_bytes(3, "big")
            blob += data
        for frame in frames:
            blob += frame
        with open(path, "wb") as fh:
            fh.write(blob)
        return len(blob)

    def flac_read(blob, path):
        if blob[:4] != b"fLaC":
            raise EvalError(f"{FNAME}: {path} فایل FLAC نیست")
        pos = 4
        streaminfo = None
        metadata = {}
        while pos + 4 <= len(blob):
            last = blob[pos] & 0x80
            btype = blob[pos] & 0x7F
            length = int.from_bytes(blob[pos + 1:pos + 4], "big")
            data = blob[pos + 4:pos + 4 + length]
            if btype == 0:
                streaminfo = data
            elif btype == 4:
                p = 0
                vlen = struct.unpack_from("<I", data, p)[0]
                p += 4 + vlen
                count = struct.unpack_from("<I", data, p)[0]
                p += 4
                for _ in range(count):
                    ilen = struct.unpack_from("<I", data, p)[0]
                    p += 4
                    item = data[p:p + ilen].decode(
                        "utf-8", "replace")
                    p += ilen
                    if "=" in item:
                        k, v = item.split("=", 1)
                        metadata[k.lower()] = v
            pos += 4 + length
            if last:
                break
        if streaminfo is None or len(streaminfo) < 34:
            raise EvalError(f"{FNAME}: STREAMINFO در FLAC نیست")
        packed = int.from_bytes(streaminfo[10:18], "big")
        total = packed & ((1 << 36) - 1)
        bps = ((packed >> 36) & 0x1F) + 1
        channels = ((packed >> 41) & 0x07) + 1
        fs = packed >> 44
        md5_expected = streaminfo[18:34]

        channels_data = [[] for _ in range(channels)]
        frame_count = 0
        while pos + 6 <= len(blob):
            frame_start = pos
            if blob[pos] != 0xFF or blob[pos + 1] & 0xFC != 0xF8:
                raise EvalError(f"{FNAME}: همگام‌سازی قاب FLAC "
                                f"در آفست {pos} نیست")
            bs_code = blob[pos + 2] >> 4
            rate_code = blob[pos + 2] & 0x0F
            assign = blob[pos + 3] >> 4
            bps_code = (blob[pos + 3] >> 1) & 0x07
            frame_bps = {0: bps, 1: 8, 2: 12, 4: 16, 5: 20,
                         6: 24}.get(bps_code)
            if frame_bps is None:
                raise EvalError(f"{FNAME}: عمق بیت قاب FLAC "
                                "نامعتبر است")
            p = pos + 4
            _number, p = utf8_number_decode(blob, p)
            if bs_code == 0:
                blocksize = struct.unpack_from(
                    ">H", streaminfo, 0)[0]
            elif bs_code == 1:
                blocksize = 192
            elif 2 <= bs_code <= 5:
                blocksize = 576 * (1 << (bs_code - 2))
            elif bs_code == 6:
                blocksize = blob[p] + 1
                p += 1
            elif bs_code == 7:
                blocksize = struct.unpack_from(">H", blob, p)[0] \
                    + 1
                p += 2
            else:
                blocksize = 256 * (1 << (bs_code - 8))
            if rate_code == 12:
                p += 1
            elif rate_code in (13, 14):
                p += 2
            if crc8(blob[pos:p]) != blob[p]:
                raise EvalError(f"{FNAME}: CRC-8 سربرگ قاب FLAC "
                                "نمی‌خواند")
            p += 1
            reader = BitReader(blob, p)
            if assign < 8:
                chans = [(c, frame_bps)
                         for c in range(assign + 1)]
                decoded = [subframe_decode(reader, blocksize, b)
                           for _c, b in chans]
            elif assign == 8:
                left = subframe_decode(reader, blocksize,
                                       frame_bps)
                side = subframe_decode(reader, blocksize,
                                       frame_bps + 1)
                decoded = [left,
                           [l - s for l, s in zip(left, side)]]
            elif assign == 9:
                side = subframe_decode(reader, blocksize,
                                       frame_bps + 1)
                right = subframe_decode(reader, blocksize,
                                        frame_bps)
                decoded = [[s + r for s, r in zip(side, right)],
                           right]
            elif assign == 10:
                mid = subframe_decode(reader, blocksize,
                                      frame_bps)
                side = subframe_decode(reader, blocksize,
                                       frame_bps + 1)
                left = [m + (s >> 1) + (s & 1)
                        for m, s in zip(mid, side)]
                right = [l - s for l, s in zip(left, side)]
                decoded = [left, right]
            else:
                raise EvalError(f"{FNAME}: تخصیص کانال FLAC "
                                f"{assign} ناشناخته است")
            reader.align()
            frame_end = reader.pos
            expected_crc = struct.unpack_from(
                ">H", blob, frame_end)[0]
            if crc16(blob[frame_start:frame_end]) != expected_crc:
                raise EvalError(f"{FNAME}: CRC-16 قاب FLAC "
                                "نمی‌خواند")
            pos = frame_end + 2
            for c in range(channels):
                channels_data[c].extend(decoded[c])
            frame_count += 1
        if total:
            channels_data = [c[:total] for c in channels_data]
        ints = np.array(channels_data, dtype=np.int64).T \
            if channels_data and channels_data[0] else \
            np.zeros((0, channels), dtype=np.int64)
        # verify MD5 when present and non-zero
        if any(md5_expected) and len(ints):
            bytes_per = (bps + 7) // 8
            pcm = bytearray()
            for row in ints:
                for v in row:
                    pcm += int(v).to_bytes(bytes_per, "little",
                                           signed=True)
            if hashlib.md5(bytes(pcm)).digest() != md5_expected:
                raise EvalError(f"{FNAME}: MD5 دادهٔ FLAC "
                                "نمی‌خواند؛ فایل خراب است")
        y = ints.astype(float) / (1 << (bps - 1))
        return y, fs, bps, channels, metadata, frame_count

    # ---------------- WAV ----------------
    _INFO_CODES = {"title": "INAM", "artist": "IART",
                   "album": "IPRD", "comment": "ICMT",
                   "year": "ICRD", "genre": "IGNR",
                   "track": "ITRK"}
    _INFO_NAMES = {v: k for k, v in _INFO_CODES.items()}

    def wav_read(blob, path):
        if len(blob) < 44 or blob[:4] not in (b"RIFF", b"RF64") \
                or blob[8:12] != b"WAVE":
            raise EvalError(f"{FNAME}: {path} فایل WAV نیست")
        fmt = None
        data = None
        metadata = {}
        ds64_samples = None
        pos = 12
        while pos + 8 <= len(blob):
            tag = blob[pos:pos + 4]
            size = struct.unpack_from("<I", blob, pos + 4)[0]
            body = blob[pos + 8:pos + 8 + size]
            if tag == b"fmt ":
                fmt = body
            elif tag == b"data":
                data = body if size != 0xFFFFFFFF else \
                    blob[pos + 8:]
            elif tag == b"ds64" and len(body) >= 24:
                ds64_samples = struct.unpack_from("<Q", body,
                                                  16)[0]
            elif tag == b"LIST" and body[:4] == b"INFO":
                p = 4
                while p + 8 <= len(body):
                    code = body[p:p + 4].decode("ascii", "replace")
                    n = struct.unpack_from("<I", body, p + 4)[0]
                    text = body[p + 8:p + 8 + n] \
                        .rstrip(b"\x00").decode("utf-8", "replace")
                    metadata[_INFO_NAMES.get(
                        code, code.lower())] = text
                    p += 8 + n + (n & 1)
            pos += 8 + size + (size & 1)
            if tag == b"data" and size == 0xFFFFFFFF:
                break
        if fmt is None or data is None:
            raise EvalError(f"{FNAME}: بخش fmt یا data در WAV "
                            "نیست")
        audio_format, channels, fs = struct.unpack_from(
            "<HHI", fmt, 0)
        bits = struct.unpack_from("<H", fmt, 14)[0]
        if audio_format == 0xFFFE and len(fmt) >= 40:
            audio_format = struct.unpack_from("<H", fmt, 24)[0]
            valid_bits = struct.unpack_from("<H", fmt, 18)[0]
            if valid_bits:
                bits = valid_bits
        if channels < 1 or fs < 1:
            raise EvalError(f"{FNAME}: سربرگ WAV نامعتبر است")
        if audio_format == 3:  # IEEE float
            dtype = "<f4" if bits == 32 else "<f8"
            arr = np.frombuffer(data, dtype=dtype).astype(float)
            kind = "float"
        elif audio_format == 1:
            if bits == 8:
                arr = (np.frombuffer(data, dtype=np.uint8)
                       .astype(float) - 128) / 128
            elif bits == 16:
                arr = np.frombuffer(data, dtype="<i2") \
                    .astype(float) / 32768
            elif bits == 24:
                raw = np.frombuffer(
                    data[:len(data) // 3 * 3],
                    dtype=np.uint8).reshape(-1, 3)
                vals = raw[:, 0].astype(np.int32) | \
                    (raw[:, 1].astype(np.int32) << 8) | \
                    (raw[:, 2].astype(np.int32) << 16)
                vals = np.where(vals >= 1 << 23,
                                vals - (1 << 24), vals)
                arr = vals.astype(float) / (1 << 23)
            elif bits == 32:
                arr = np.frombuffer(data, dtype="<i4") \
                    .astype(float) / (1 << 31)
            else:
                raise EvalError(f"{FNAME}: عمق بیت WAV {bits} "
                                "پشتیبانی نمی‌شود")
            kind = "pcm"
        else:
            raise EvalError(f"{FNAME}: قالب WAV {audio_format} "
                            "پشتیبانی نمی‌شود")
        frames = len(arr) // channels
        if ds64_samples:
            frames = min(frames, ds64_samples)
        y = arr[:frames * channels].reshape(frames, channels)
        return y, fs, bits, channels, metadata, kind

    def wav_write(path, y, fs, bits, metadata, float_out):
        channels = y.shape[1]
        if float_out:
            audio_format = 3
            bits = 32
            data = y.astype("<f4").tobytes()
        else:
            audio_format = 1
            scale = 1 << (bits - 1)
            ints = np.clip(np.round(y * scale), -scale,
                           scale - 1).astype(np.int64)
            if bits == 8:
                data = (ints + 128).astype(np.uint8).tobytes()
            elif bits == 16:
                data = ints.astype("<i2").tobytes()
            elif bits == 24:
                flat = ints.ravel() & 0xFFFFFF
                data = np.stack([flat & 0xFF,
                                 (flat >> 8) & 0xFF,
                                 (flat >> 16) & 0xFF],
                                axis=1).astype(np.uint8).tobytes()
            elif bits == 32:
                data = ints.astype("<i4").tobytes()
            else:
                raise EvalError(f"{FNAME}: عمق بیت WAV {bits} "
                                "پشتیبانی نمی‌شود")
        block_align = channels * ((bits + 7) // 8)
        fmt = struct.pack("<HHIIHH", audio_format, channels, fs,
                          fs * block_align, block_align, bits)
        chunks = [b"fmt " + struct.pack("<I", len(fmt)) + fmt]
        if metadata:
            info = bytearray(b"INFO")
            for key, value in metadata.items():
                code = _INFO_CODES.get(
                    key.lower(),
                    (key.upper() + "    ")[:4])
                raw = value.encode("utf-8") + b"\x00"
                info += code.encode() + struct.pack(
                    "<I", len(raw)) + raw
                if len(raw) & 1:
                    info += b"\x00"
            chunks.append(b"LIST" + struct.pack("<I", len(info))
                          + bytes(info))
        chunks.append(b"data" + struct.pack("<I", len(data))
                      + data + (b"\x00" if len(data) & 1 else b""))
        body = b"WAVE" + b"".join(chunks)
        blob = b"RIFF" + struct.pack("<I", len(body)) + body
        with open(path, "wb") as fh:
            fh.write(blob)
        return len(blob)

    # ---------------- dispatch ----------------
    def metadata_struct(metadata):
        fields, data, taken = [], {}, set()
        for k, v in metadata.items():
            f = "".join(c if c.isalnum() or c == "_" else "_"
                        for c in k.lower())
            if not f or f[0].isdigit():
                f = "x" + f
            base, n = f, 1
            while f in taken:
                n += 1
                f = f"{base}_{n}"
            taken.add(f)
            fields.append(f)
            data[f] = v
        return StructArray(fields, [[data]])

    def make_info(path, mode, fmt, fs, channels, bits, samples,
                  metadata, extra=None):
        fields = ["file", "mode", "format", "sampleRate",
                  "channels", "bitsPerSample", "totalSamples",
                  "duration", "metadata", "bytes"]
        data = {"file": path, "mode": mode, "format": fmt,
                "sampleRate": num(fs), "channels": num(channels),
                "bitsPerSample": num(bits),
                "totalSamples": num(samples),
                "duration": num(samples / fs if fs else 0),
                "metadata": metadata_struct(metadata),
                "bytes": num(os.path.getsize(path))
                if os.path.exists(path) else num(0)}
        if extra:
            for k, v in extra.items():
                fields.append(k)
                data[k] = v
        return StructArray(fields, [[data]])

    def audioio(it, a):
        if len(a) < 2 or text_of(a[0]) is None or \
                text_of(a[0]).lower() not in ("read", "write",
                                              "info"):
            raise EvalError(
                f"{FNAME} حالت می‌خواهد: audioio('read', path) یا "
                "audioio('write', path, y, fs) یا "
                "audioio('info', path)")
        mode = text_of(a[0]).lower()
        path = text_of(a[1])
        if path is None:
            raise EvalError(f"{FNAME}: نام فایل رشته است")
        if mode == "write":
            if len(a) < 4:
                raise EvalError(f"{FNAME}: write نمونه‌ها و نرخ "
                                "نمونه می‌خواهد")
            y = H["as_array"](a[2])
            if type(y) is not np.ndarray or y.ndim != 2 \
                    or np.iscomplexobj(y):
                raise EvalError(f"{FNAME}: y ماتریس "
                                "نمونه×کانال حقیقی است")
            if y.shape[1] > 8:
                raise EvalError(f"{FNAME}: بیش از 8 کانال نوشته "
                                "نمی‌شود")
            if not np.all(np.isfinite(y)):
                raise EvalError(f"{FNAME}: نمونه‌ها متناهی‌اند")
            try:
                fs = int(H["scalar"](a[3]))
            except EvalError:
                raise EvalError(f"{FNAME}: fs عدد اسکالر است") \
                    from None
            if fs < 1 or fs > 1048575:
                raise EvalError(f"{FNAME}: fs میان 1 و 1048575 "
                                "است")
            opts = H["name_value"](
                FNAME, a[4:], ["Format", "BitsPerSample",
                               "Metadata"])
            fmt = (text_of(opts.get("Format", "")) or "").lower()
            if not fmt:
                ext = os.path.splitext(path)[1].lower()
                fmt = {".wav": "wav", ".flac": "flac"}.get(ext, "")
            if fmt not in ("wav", "flac"):
                raise EvalError(f"{FNAME}: Format 'wav' یا "
                                "'flac' است")
            bits = 16
            float_out = False
            if "BitsPerSample" in opts:
                bv = opts["BitsPerSample"]
                if text_of(bv) is not None and \
                        text_of(bv).lower() == "float":
                    float_out = True
                else:
                    try:
                        bits = int(H["scalar"](bv))
                    except EvalError:
                        raise EvalError(
                            f"{FNAME}: BitsPerSample عدد یا "
                            "'float' است") from None
            if fmt == "flac" and bits not in (8, 16, 24):
                raise EvalError(f"{FNAME}: عمق بیت FLAC یکی از "
                                "8 و 16 و 24 است")
            if fmt == "wav" and not float_out \
                    and bits not in (8, 16, 24, 32):
                raise EvalError(f"{FNAME}: عمق بیت WAV یکی از 8 "
                                "و 16 و 24 و 32 یا 'float' است")
            metadata = {}
            if "Metadata" in opts:
                m = opts["Metadata"]
                if not isinstance(m, StructArray) or m.size != 1:
                    raise EvalError(f"{FNAME}: Metadata ساختار "
                                    "اسکالر رشته‌ای است")
                for f in m.fields:
                    t = text_of(m.data[0][0][f])
                    if t is None:
                        raise EvalError(f"{FNAME}: مقدار Metadata "
                                        "رشته است")
                    metadata[f] = t
            y = np.clip(y, -1, 1)
            try:
                if fmt == "flac":
                    n = flac_write(path, y, fs, bits, metadata)
                else:
                    n = wav_write(path, y, fs, bits, metadata,
                                  float_out)
            except OSError as e:
                raise EvalError(f"{FNAME}: فایل نوشته نشد: {path} "
                                f"({e.strerror or e})") from None
            info = make_info(path, mode, fmt, fs, y.shape[1],
                             32 if float_out else bits,
                             y.shape[0], metadata)
            return H["multi_out"](it, [num(n), info])

        # read / info
        sample_range = None
        rest = a[2:]
        if rest and type(rest[0]) is np.ndarray:
            rv = rest[0]
            if rv.size != 2:
                raise EvalError(f"{FNAME}: بازه [start end] است")
            sample_range = (int(rv.ravel()[0]),
                            float(rv.ravel()[1]))
            rest = rest[1:]
        if rest:
            raise EvalError(f"{FNAME}: ورودی اضافه در خواندن")
        try:
            with open(path, "rb") as fh:
                blob = fh.read()
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل خوانده نشد: {path} "
                            f"({e.strerror or e})") from None
        extra = {}
        if blob[:4] == b"fLaC":
            y, fs, bits, channels, metadata, frames = \
                flac_read(blob, path)
            fmt = "flac"
            extra["frames"] = num(frames)
        elif blob[:4] in (b"RIFF", b"RF64"):
            y, fs, bits, channels, metadata, kind = \
                wav_read(blob, path)
            fmt = "wav"
            extra["encoding"] = kind
        else:
            raise EvalError(f"{FNAME}: {path} نه WAV است نه FLAC")
        info = make_info(path, mode, fmt, fs, channels, bits,
                         y.shape[0], metadata, extra)
        if mode == "info":
            return H["multi_out"](it, [info, info])
        if sample_range is not None:
            start, end = sample_range
            if start < 1 or start > max(1, y.shape[0]):
                raise EvalError(f"{FNAME}: آغاز بازه بیرون از "
                                "فایل است")
            end = y.shape[0] if end == float("inf") else int(end)
            if end < start or end > y.shape[0]:
                raise EvalError(f"{FNAME}: پایان بازه بیرون از "
                                "فایل است")
            y = y[start - 1:end]
        return H["multi_out"](it, [y, num(fs), info])

    help_text = (
        "[y, fs, info] = audioio('read', path) | [n, info] = "
        "audioio('write', path, y, fs) | info = "
        "audioio('info', path)\n"
        "خواندن و نوشتن WAV و FLAC، قوی‌تر از پشتیبانی WAV "
        "هسته: کدک کامل FLAC با زیرقاب verbatim و ثابت و پیش‌بین "
        "ثابت و LPC، باقیماندهٔ Rice با جست‌وجوی افراز، "
        "واهمبستگی استریو (left/side و right/side و mid/side با "
        "انتخاب بر پایهٔ اندازهٔ دقیق)، بیت‌های زائد، وارسی "
        "CRC-8 و CRC-16 و MD5 و فرادادهٔ Vorbis؛ و WAV با PCM "
        "هشت تا 32 بیت، float، قالب extensible و RF64 و فرادادهٔ "
        "LIST INFO. y ماتریس نمونه×کانال در بازهٔ ‎[-1, 1]‎ "
        "است و بازهٔ [start end] یک‌مبنا برش می‌دهد.\n"
        "مثال: t = (0:7999)' / 8000; y = 0.5 * sin(2 * pi * "
        "440 * t); audioio('write', fullfile(tempdir, "
        "'taraz.flac'), y, 8000); [z, fs] = audioio('read', "
        "fullfile(tempdir, 'taraz.flac'))")
    return {FNAME: (audioio, help_text, (-1, 3), "فایل و زمان")}
