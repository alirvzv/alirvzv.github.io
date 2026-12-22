"""Phase 659: TLS 1.3 handshake model (tls_handshake).

A working model of the TLS 1.3 (RFC 8446) handshake key schedule:
X25519 ephemeral key exchange (RFC 7748 Montgomery ladder), HKDF
(RFC 5869), and the early -> handshake -> master secret derivation
with Derive-Secret labels ("c hs traffic", "s hs traffic",
"finished") over the ClientHello..ServerHello transcript hash,
ending in both Finished verify_data values.  Messages enter as text
whose UTF-8 bytes form the transcript -- a model of the wire format,
with the real cryptography underneath.  No PSK (early secret from
zero IKM, as in a plain 1-RTT handshake).
"""
import hashlib
import hmac as _hmac
import secrets

_P25519 = 2 ** 255 - 19
_A24 = 121665  # (486662 - 2) / 4


def _x25519(scalar_bytes, u_bytes):
    k = bytearray(scalar_bytes)
    k[0] &= 248
    k[31] &= 127
    k[31] |= 64
    n = int.from_bytes(k, "little")
    x1 = int.from_bytes(u_bytes, "little") & ((1 << 255) - 1)
    x2, z2, x3, z3, swap = 1, 0, x1, 1, 0
    p = _P25519
    for t in range(254, -1, -1):
        bit = (n >> t) & 1
        swap ^= bit
        if swap:
            x2, x3 = x3, x2
            z2, z3 = z3, z2
        swap = bit
        A = (x2 + z2) % p
        AA = A * A % p
        B = (x2 - z2) % p
        BB = B * B % p
        E = (AA - BB) % p
        C = (x3 + z3) % p
        D = (x3 - z3) % p
        DA = D * A % p
        CB = C * B % p
        x3 = (DA + CB) ** 2 % p
        z3 = x1 * (DA - CB) ** 2 % p
        x2 = AA * BB % p
        z2 = E * (AA + _A24 * E) % p
    if swap:
        x2, x3 = x3, x2
        z2, z3 = z3, z2
    result = x2 * pow(z2, p - 2, p) % p
    return result.to_bytes(32, "little")


def _hkdf_extract(salt, ikm):
    if not salt:
        salt = bytes(32)
    return _hmac.new(salt, ikm, hashlib.sha256).digest()


def _hkdf_expand(prk, info, length):
    out, t, counter = b"", b"", 1
    while len(out) < length:
        t = _hmac.new(prk, t + info + bytes([counter]),
                      hashlib.sha256).digest()
        out += t
        counter += 1
    return out[:length]


def _expand_label(secret, label, context, length):
    full_label = b"tls13 " + label.encode("ascii")
    hkdf_label = (length.to_bytes(2, "big")
                  + bytes([len(full_label)]) + full_label
                  + bytes([len(context)]) + context)
    return _hkdf_expand(secret, hkdf_label, length)


def _derive_secret(secret, label, transcript_hash):
    return _expand_label(secret, label, transcript_hash, 32)


_EMPTY_HASH = hashlib.sha256(b"").digest()


def register(H):
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"tls_handshake: {what} باید رشته باشد")
        return t

    def hexbytes(v, what, length=None):
        t = text(v, what).strip().lower()
        if t.startswith("0x"):
            t = t[2:]
        if len(t) % 2 or not t or any(c not in "0123456789abcdef"
                                       for c in t):
            raise EvalError(f"tls_handshake: {what} باید رشتهٔ "
                            "هگزادسیمال باشد")
        raw = bytes.fromhex(t)
        if length is not None and len(raw) != length:
            raise EvalError(f"tls_handshake: {what} باید {length} "
                            "بایت باشد")
        return raw

    def tls_handshake(it, a):
        if not a:
            raise EvalError("tls_handshake عمل می‌خواهد: info = "
                            "tls_handshake('simulate', clientPrivHex, "
                            "serverPrivHex, 'ClientHello', "
                            "'ServerHello')")
        action = text(a[0], "عمل").strip().lower()
        if action == "keygen":
            if len(a) not in (1, 2):
                raise EvalError("tls_handshake: keygen بذر 32 بایتی "
                                "اختیاری آزمونی می‌خواهد")
            priv = hexbytes(a[1], "بذر", 32) if len(a) == 2 \
                else secrets.token_bytes(32)
            pub = _x25519(priv, (9).to_bytes(32, "little"))
            fields = ["priv", "pub"]
            row = {"priv": priv.hex(), "pub": pub.hex()}
            return StructArray(fields, [[row]])
        if action == "x25519":
            if len(a) != 3:
                raise EvalError("tls_handshake: x25519 کلید خصوصی و "
                                "عمومی طرف مقابل می‌خواهد: s = "
                                "tls_handshake('x25519', privHex, "
                                "peerPubHex)")
            priv = hexbytes(a[1], "کلید خصوصی", 32)
            peer = hexbytes(a[2], "کلید عمومی طرف مقابل", 32)
            shared = _x25519(priv, peer)
            if shared == bytes(32):
                raise EvalError("tls_handshake: راز مشترک صفر شد؛ "
                                "کلید عمومی طرف مقابل مرتبهٔ کوچک "
                                "دارد")
            return shared.hex()
        if action == "hkdf":
            if len(a) != 5:
                raise EvalError("tls_handshake: hkdf مادهٔ کلید، نمک، "
                                "اطلاعات زمینه و طول می‌خواهد: okm = "
                                "tls_handshake('hkdf', ikmHex, "
                                "saltHex, infoText, length)")
            ikm = hexbytes(a[1], "مادهٔ کلید ورودی")
            salt = hexbytes(a[2], "نمک") if text(
                a[2], "نمک").strip() else b""
            info = text(a[3], "اطلاعات زمینه").encode("utf-8")
            try:
                length = float(H["scalar"](a[4]))
            except EvalError:
                raise EvalError("tls_handshake: طول خروجی عدد صحیح "
                                "است") from None
            if length != int(length) or not 1 <= length <= 255 * 32:
                raise EvalError("tls_handshake: طول خروجی میان 1 و "
                                "8160 بایت است")
            return _hkdf_expand(_hkdf_extract(salt, ikm), info,
                                int(length)).hex()
        if action == "simulate":
            if len(a) != 5:
                raise EvalError("tls_handshake: simulate کلیدهای "
                                "خصوصی مشتری و سرور و متن دو پیام "
                                "آغازین می‌خواهد: info = "
                                "tls_handshake('simulate', "
                                "clientPrivHex, serverPrivHex, "
                                "clientHello, serverHello)")
            client_priv = hexbytes(a[1], "کلید خصوصی مشتری", 32)
            server_priv = hexbytes(a[2], "کلید خصوصی سرور", 32)
            client_hello = text(a[3], "ClientHello").encode("utf-8")
            server_hello = text(a[4], "ServerHello").encode("utf-8")
            base = (9).to_bytes(32, "little")
            client_pub = _x25519(client_priv, base)
            server_pub = _x25519(server_priv, base)
            shared = _x25519(client_priv, server_pub)
            if shared == bytes(32) or \
                    shared != _x25519(server_priv, client_pub):
                raise EvalError("tls_handshake: تبادل X25519 ناکام "
                                "ماند")
            transcript = hashlib.sha256(
                client_hello + server_hello).digest()
            early = _hkdf_extract(b"", bytes(32))
            derived = _derive_secret(early, "derived", _EMPTY_HASH)
            handshake = _hkdf_extract(derived, shared)
            c_hs = _derive_secret(handshake, "c hs traffic",
                                  transcript)
            s_hs = _derive_secret(handshake, "s hs traffic",
                                  transcript)
            derived2 = _derive_secret(handshake, "derived",
                                      _EMPTY_HASH)
            master = _hkdf_extract(derived2, bytes(32))
            c_fin_key = _expand_label(c_hs, "finished", b"", 32)
            s_fin_key = _expand_label(s_hs, "finished", b"", 32)
            c_verify = _hmac.new(c_fin_key, transcript,
                                 hashlib.sha256).digest()
            s_verify = _hmac.new(s_fin_key, transcript,
                                 hashlib.sha256).digest()
            steps = [
                "1. ClientHello: client sends X25519 public key",
                "2. ServerHello: server sends X25519 public key",
                "3. Both derive ECDHE shared secret",
                "4. HKDF key schedule: early -> handshake -> master",
                "5. Finished: HMAC over transcript hash both ways",
            ]
            fields = ["clientPub", "serverPub", "sharedSecret",
                      "transcriptHash", "earlySecret",
                      "handshakeSecret",
                      "clientHandshakeTrafficSecret",
                      "serverHandshakeTrafficSecret", "masterSecret",
                      "clientFinishedKey", "serverFinishedKey",
                      "clientVerifyData", "serverVerifyData",
                      "steps"]
            row = {
                "clientPub": client_pub.hex(),
                "serverPub": server_pub.hex(),
                "sharedSecret": shared.hex(),
                "transcriptHash": transcript.hex(),
                "earlySecret": early.hex(),
                "handshakeSecret": handshake.hex(),
                "clientHandshakeTrafficSecret": c_hs.hex(),
                "serverHandshakeTrafficSecret": s_hs.hex(),
                "masterSecret": master.hex(),
                "clientFinishedKey": c_fin_key.hex(),
                "serverFinishedKey": s_fin_key.hex(),
                "clientVerifyData": c_verify.hex(),
                "serverVerifyData": s_verify.hex(),
                "steps": CellArray([steps]),
            }
            return StructArray(fields, [[row]])
        raise EvalError("tls_handshake: عمل یکی از 'keygen' و "
                        "'x25519' و 'hkdf' و 'simulate' است")

    return {"tls_handshake": (
        tls_handshake,
        "info = tls_handshake('simulate', clientPrivHex, "
        "serverPrivHex, clientHello, serverHello)\n"
        "مدل دست‌دادن TLS 1.3 با رمزنگاری واقعی زیرین: تبادل X25519، "
        "برنامهٔ کلید HKDF از راز آغازین تا دست‌دادن و اصلی، رازهای "
        "ترافیک دست‌دادن مشتری و سرور و دادهٔ وارسی Finished دو طرف "
        "روی هش رونوشت ClientHello تا ServerHello؛ متن پیام‌ها بایت "
        "UTF-8 رونوشت مدل است. عمل‌های 'keygen' و 'x25519' و 'hkdf' "
        "اجزا را جدا می‌دهند.\n"
        "مثال: c = tls_handshake('keygen'); "
        "s = tls_handshake('keygen'); info = tls_handshake("
        "'simulate', c.priv, s.priv, 'ClientHello', 'ServerHello');",
        (-1, 1), "رمزنگاری و امنیت داده")}
