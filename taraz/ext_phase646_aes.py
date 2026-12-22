"""Phase 646: AES block cipher (aes), pure Python, FIPS-197.

Full AES-128/192/256: the S-box is derived at load time from the
GF(2^8) multiplicative inverse plus the affine transform (no copied
table to mistype), key expansion, SubBytes/ShiftRows/MixColumns and
inverses.  Modes: CBC and ECB with PKCS#7 padding, CTR without
padding (IV is the initial counter block, incremented big-endian).
Ciphertext is returned as lowercase hex; keys and IVs are hex
(32/48/64 hex chars for 128/192/256-bit keys, 32 for the IV).
Raw single-block actions expose the FIPS-197 test vector directly.
Educational implementation: correct, not constant-time.
"""


def _gf_mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = ((a << 1) ^ 0x1B) & 0xFF if a & 0x80 else a << 1
        b >>= 1
    return r


def _gf_pow(a, e):
    r = 1
    while e:
        if e & 1:
            r = _gf_mul(r, a)
        a = _gf_mul(a, a)
        e >>= 1
    return r


def _build_sboxes():
    sbox, inv = [0] * 256, [0] * 256
    for i in range(256):
        x = 0 if i == 0 else _gf_pow(i, 254)
        s = x
        for k in (1, 2, 3, 4):
            s ^= ((x << k) | (x >> (8 - k))) & 0xFF
        s ^= 0x63
        sbox[i] = s & 0xFF
        inv[s & 0xFF] = i
    return sbox, inv


_SBOX, _INV_SBOX = _build_sboxes()
_RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36,
         0x6C, 0xD8, 0xAB, 0x4D]


def _expand_key(key):
    nk = len(key) // 4
    nr = nk + 6
    w = [list(key[4 * i:4 * i + 4]) for i in range(nk)]
    for i in range(nk, 4 * (nr + 1)):
        temp = list(w[i - 1])
        if i % nk == 0:
            temp = [_SBOX[temp[1]] ^ _RCON[i // nk - 1],
                    _SBOX[temp[2]], _SBOX[temp[3]], _SBOX[temp[0]]]
        elif nk > 6 and i % nk == 4:
            temp = [_SBOX[b] for b in temp]
        w.append([w[i - nk][j] ^ temp[j] for j in range(4)])
    return w, nr


def _add_round_key(state, w, rnd):
    for c in range(4):
        for r in range(4):
            state[4 * c + r] ^= w[4 * rnd + c][r]


def _sub_bytes(state, box):
    for i in range(16):
        state[i] = box[state[i]]


def _shift_rows(state):
    s = state[:]
    for r in range(4):
        for c in range(4):
            state[4 * c + r] = s[4 * ((c + r) % 4) + r]


def _inv_shift_rows(state):
    s = state[:]
    for r in range(4):
        for c in range(4):
            state[4 * c + r] = s[4 * ((c - r) % 4) + r]


def _mix_columns(state, coeffs):
    for c in range(4):
        col = state[4 * c:4 * c + 4]
        for r in range(4):
            state[4 * c + r] = (
                _gf_mul(col[0], coeffs[r][0])
                ^ _gf_mul(col[1], coeffs[r][1])
                ^ _gf_mul(col[2], coeffs[r][2])
                ^ _gf_mul(col[3], coeffs[r][3]))


_MIX = ((2, 3, 1, 1), (1, 2, 3, 1), (1, 1, 2, 3), (3, 1, 1, 2))
_INV_MIX = ((14, 11, 13, 9), (9, 14, 11, 13),
            (13, 9, 14, 11), (11, 13, 9, 14))


def _encrypt_block(block, w, nr):
    state = list(block)
    _add_round_key(state, w, 0)
    for rnd in range(1, nr):
        _sub_bytes(state, _SBOX)
        _shift_rows(state)
        _mix_columns(state, _MIX)
        _add_round_key(state, w, rnd)
    _sub_bytes(state, _SBOX)
    _shift_rows(state)
    _add_round_key(state, w, nr)
    return bytes(state)


def _decrypt_block(block, w, nr):
    state = list(block)
    _add_round_key(state, w, nr)
    for rnd in range(nr - 1, 0, -1):
        _inv_shift_rows(state)
        _sub_bytes(state, _INV_SBOX)
        _add_round_key(state, w, rnd)
        _mix_columns(state, _INV_MIX)
    _inv_shift_rows(state)
    _sub_bytes(state, _INV_SBOX)
    _add_round_key(state, w, 0)
    return bytes(state)


def register(H):
    EvalError = H["EvalError"]

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"aes: {what} باید رشته باشد")
        return t

    def hexbytes(v, what, lengths=None):
        t = text(v, what).strip().lower()
        if t.startswith("0x"):
            t = t[2:]
        if len(t) % 2 or not t or any(c not in "0123456789abcdef"
                                       for c in t):
            raise EvalError(f"aes: {what} باید رشتهٔ هگزادسیمال با طول "
                            "زوج باشد")
        raw = bytes.fromhex(t)
        if lengths is not None and len(raw) not in lengths:
            raise EvalError(
                f"aes: {what} باید "
                + " یا ".join(str(8 * n) for n in lengths)
                + " بیتی باشد ("
                + " یا ".join(str(2 * n) for n in lengths)
                + " نویسهٔ هگزادسیمال)")
        return raw

    def aes(it, a):
        if not 3 <= len(a) <= 5:
            raise EvalError(
                "aes سه تا پنج ورودی می‌خواهد: c = aes('encrypt', "
                "text, keyHex, 'cbc', ivHex)")
        action = text(a[0], "عمل").strip().lower()
        if action not in ("encrypt", "decrypt", "encryptblock",
                          "decryptblock"):
            raise EvalError("aes: عمل یکی از 'encrypt' و 'decrypt' و "
                            "'encryptblock' و 'decryptblock' است")
        key = hexbytes(a[2], "کلید", (16, 24, 32))
        w, nr = _expand_key(key)
        if action in ("encryptblock", "decryptblock"):
            if len(a) != 3:
                raise EvalError("aes: عمل بلاک خام سه ورودی می‌خواهد: "
                                "aes('encryptblock', blockHex, keyHex)")
            block = hexbytes(a[1], "بلاک", (16,))
            fn = (_encrypt_block if action == "encryptblock"
                  else _decrypt_block)
            return fn(block, w, nr).hex()
        mode = "cbc"
        if len(a) >= 4:
            mode = text(a[3], "حالت").strip().lower()
            if mode not in ("cbc", "ecb", "ctr"):
                raise EvalError("aes: حالت یکی از 'cbc' و 'ecb' و "
                                "'ctr' است")
        iv = bytes(16)
        if len(a) == 5:
            iv = hexbytes(a[4], "بردار آغازین (IV)", (16,))
        elif mode != "ecb":
            iv = bytes(16)  # documented default; pass a random IV
        if action == "encrypt":
            data = text(a[1], "متن آشکار").encode("utf-8")
            if mode == "ctr":
                out = bytearray()
                counter = int.from_bytes(iv, "big")
                for off in range(0, len(data), 16):
                    stream = _encrypt_block(
                        counter.to_bytes(16, "big"), w, nr)
                    chunk = data[off:off + 16]
                    out += bytes(x ^ y for x, y in zip(chunk, stream))
                    counter = (counter + 1) % (1 << 128)
                return bytes(out).hex()
            pad = 16 - len(data) % 16
            data = data + bytes([pad]) * pad
            out, prev = bytearray(), iv
            for off in range(0, len(data), 16):
                block = data[off:off + 16]
                if mode == "cbc":
                    block = bytes(x ^ y for x, y in zip(block, prev))
                enc = _encrypt_block(block, w, nr)
                out += enc
                prev = enc
            return bytes(out).hex()
        # decrypt
        data = hexbytes(a[1], "متن رمزشده")
        if mode == "ctr":
            out = bytearray()
            counter = int.from_bytes(iv, "big")
            for off in range(0, len(data), 16):
                stream = _encrypt_block(
                    counter.to_bytes(16, "big"), w, nr)
                chunk = data[off:off + 16]
                out += bytes(x ^ y for x, y in zip(chunk, stream))
                counter = (counter + 1) % (1 << 128)
            raw = bytes(out)
        else:
            if len(data) % 16:
                raise EvalError("aes: متن رمزشده در حالت cbc/ecb باید "
                                "مضرب 16 بایت باشد")
            out, prev = bytearray(), iv
            for off in range(0, len(data), 16):
                block = data[off:off + 16]
                dec = _decrypt_block(block, w, nr)
                if mode == "cbc":
                    dec = bytes(x ^ y for x, y in zip(dec, prev))
                out += dec
                prev = block
            if not out:
                raise EvalError("aes: متن رمزشده تهی است")
            pad = out[-1]
            if pad < 1 or pad > 16 or out[-pad:] != bytes([pad]) * pad:
                raise EvalError("aes: لایه‌بندی PKCS#7 نادرست است؛ "
                                "کلید یا IV یا متن رمزشده خطاست")
            raw = bytes(out[:-pad])
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise EvalError("aes: متن رمزگشایی‌شده UTF-8 معتبر نیست؛ "
                            "کلید یا IV خطاست") from None

    return {"aes": (
        aes,
        "c = aes('encrypt', text, keyHex, mode, ivHex) / "
        "p = aes('decrypt', cipherHex, keyHex, mode, ivHex)\n"
        "رمز قالبی AES با کلید 128 یا 192 یا 256 بیتی (هگزادسیمال) در "
        "حالت‌های cbc (پیش‌فرض) و ecb با لایه‌بندی PKCS#7 و ctr بدون "
        "لایه‌بندی؛ خروجی رمزنگاری هگزادسیمال است. IV پیش‌فرض صفر است و "
        "برای کار واقعی باید تصادفی و یکتا داده شود. عمل‌های "
        "'encryptblock' و 'decryptblock' یک بلاک خام 16 بایتی را "
        "می‌گیرند. پیاده‌سازی آموزشی است و زمان‌ثابت نیست.\n"
        "مثال: k = '000102030405060708090a0b0c0d0e0f'; "
        "c = aes('encrypt', 'salam taraz', k, 'cbc', "
        "'101112131415161718191a1b1c1d1e1f'); "
        "p = aes('decrypt', c, k, 'cbc', "
        "'101112131415161718191a1b1c1d1e1f');",
        (-1, 1), "رمزنگاری و امنیت داده")}
