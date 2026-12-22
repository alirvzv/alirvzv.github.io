"""Phase 660: blockchain with proof of work (blockchain).

Blocks hash index, timestamp, data, previous hash and nonce with
SHA-256 over a canonical length-prefixed encoding; mining searches
a nonce whose hash starts with `difficulty` zero hex digits.
'build' mines a whole chain from a cell array of data texts (first
block is genesis with zero previous hash), 'mine' mines one block
onto a given previous hash, 'verify' re-checks a chain struct end
to end (linkage, recomputed hashes, proof of work, index order)
and reports the first invalid block, and 'verifyblock' checks one
block.  Timestamps are explicit inputs so chains are reproducible.
"""
import hashlib


def _block_hash(index, timestamp, data, prev_hash, nonce):
    h = hashlib.sha256()
    h.update(b"taraz-block-v1")
    for part in (str(index).encode(), repr(float(timestamp)).encode(),
                 data.encode("utf-8"), prev_hash.encode(),
                 str(nonce).encode()):
        h.update(len(part).to_bytes(4, "big"))
        h.update(part)
    return h.hexdigest()


def _mine(index, timestamp, data, prev_hash, difficulty):
    target = "0" * difficulty
    nonce = 0
    while True:
        digest = _block_hash(index, timestamp, data, prev_hash, nonce)
        if digest.startswith(target):
            return nonce, digest
        nonce += 1


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"blockchain: {what} باید رشته باشد")
        return t

    def count(v, what, lo, hi):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"blockchain: {what} باید عدد صحیح "
                            "باشد") from None
        if x != int(x) or not lo <= x <= hi:
            raise EvalError(f"blockchain: {what} عدد صحیح میان "
                            f"{lo} و {hi} است")
        return int(x)

    def timestamp(v):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError("blockchain: برچسب زمان عدد یونیکس "
                            "است") from None
        if x < 0 or x != x or x in (float("inf"), float("-inf")):
            raise EvalError("blockchain: برچسب زمان متناهی و نامنفی "
                            "است")
        return x

    def block_struct(index, ts, data, prev_hash, nonce, digest,
                     difficulty):
        fields = ["index", "timestamp", "data", "prevHash", "nonce",
                  "hash", "difficulty"]
        row = {"index": num(index), "timestamp": num(ts),
               "data": data, "prevHash": prev_hash,
               "nonce": num(nonce), "hash": digest,
               "difficulty": num(difficulty)}
        return StructArray(fields, [[row]])

    def read_block(v):
        if not isinstance(v, StructArray) or v.shape != (1, 1):
            raise EvalError("blockchain: بلوک ساختار تک‌عنصری خروجی "
                            "mine یا build است")
        row = v.data[0][0]
        try:
            return {
                "index": int(float(H["scalar"](row["index"]))),
                "timestamp": float(H["scalar"](row["timestamp"])),
                "data": text(row["data"], "دادهٔ بلوک"),
                "prevHash": text(row["prevHash"], "هش پیشین"),
                "nonce": int(float(H["scalar"](row["nonce"]))),
                "hash": text(row["hash"], "هش بلوک"),
                "difficulty": int(float(
                    H["scalar"](row["difficulty"]))),
            }
        except KeyError:
            raise EvalError("blockchain: بلوک فیلدهای index و "
                            "timestamp و data و prevHash و nonce و "
                            "hash و difficulty را می‌خواهد") \
                from None

    def block_valid(block):
        if block["index"] < 1 or block["nonce"] < 0 or \
                not 0 <= block["difficulty"] <= 8:
            return False
        digest = _block_hash(block["index"], block["timestamp"],
                             block["data"], block["prevHash"],
                             block["nonce"])
        return digest == block["hash"] and digest.startswith(
            "0" * block["difficulty"])

    def blockchain(it, a):
        if not a:
            raise EvalError("blockchain عمل می‌خواهد: chain = "
                            "blockchain('build', {'genesis', 'tx1'}, "
                            "3, 1700000000)")
        action = text(a[0], "عمل").strip().lower()
        if action == "build":
            # build(dataCell, difficulty, startTimestamp)
            if len(a) != 4:
                raise EvalError("blockchain: build داده‌ها، سختی و "
                                "زمان آغاز می‌خواهد: chain = "
                                "blockchain('build', {'a', 'b'}, 3, "
                                "1700000000)")
            v = a[1]
            if not isinstance(v, CellArray) or not v.data:
                raise EvalError("blockchain: داده‌ها آرایهٔ سلولی "
                                "رشته‌ها هستند")
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))]
            if not items or len(items) > 1000:
                raise EvalError("blockchain: شمار بلوک‌ها میان 1 و "
                                "1000 است")
            data_list = [text(item, "دادهٔ بلوک") for item in items]
            difficulty = count(a[2], "سختی", 0, 8)
            start = timestamp(a[3])
            blocks, prev = [], "0" * 64
            for i, data in enumerate(data_list, start=1):
                ts = start + (i - 1) * 600
                nonce, digest = _mine(i, ts, data, prev, difficulty)
                blocks.append(block_struct(i, ts, data, prev, nonce,
                                           digest, difficulty))
                prev = digest
            fields = ["blocks", "length", "difficulty", "tipHash"]
            row = {"blocks": CellArray([blocks]),
                   "length": num(len(blocks)),
                   "difficulty": num(difficulty),
                   "tipHash": prev}
            return StructArray(fields, [[row]])
        if action == "mine":
            # mine(index, timestamp, data, prevHash, difficulty)
            if len(a) != 6:
                raise EvalError("blockchain: mine نمایه، زمان، داده، "
                                "هش پیشین و سختی می‌خواهد: block = "
                                "blockchain('mine', 2, 1700000600, "
                                "'tx', prevHash, 3)")
            index = count(a[1], "نمایهٔ بلوک", 1, 10 ** 9)
            ts = timestamp(a[2])
            data = text(a[3], "دادهٔ بلوک")
            prev = text(a[4], "هش پیشین").strip().lower()
            if len(prev) != 64 or any(
                    c not in "0123456789abcdef" for c in prev):
                raise EvalError("blockchain: هش پیشین چکیدهٔ "
                                "هگزادسیمال 64 نویسه‌ای است")
            difficulty = count(a[5], "سختی", 0, 8)
            nonce, digest = _mine(index, ts, data, prev, difficulty)
            return block_struct(index, ts, data, prev, nonce, digest,
                                difficulty)
        if action == "verifyblock":
            if len(a) != 2:
                raise EvalError("blockchain: verifyblock یک بلوک "
                                "می‌خواهد")
            return H["logical_scalar"](block_valid(read_block(a[1])))
        if action == "verify":
            if len(a) != 2:
                raise EvalError("blockchain: verify ساختار زنجیره "
                                "می‌خواهد: info = blockchain("
                                "'verify', chain)")
            v = a[1]
            if not isinstance(v, StructArray) or v.shape != (1, 1):
                raise EvalError("blockchain: زنجیره ساختار خروجی "
                                "build است")
            row = v.data[0][0]
            if "blocks" not in row or \
                    not isinstance(row["blocks"], CellArray):
                raise EvalError("blockchain: زنجیره فیلد blocks "
                                "سلولی می‌خواهد")
            cells = row["blocks"]
            items = [cells.data[i][j]
                     for i in range(len(cells.data))
                     for j in range(len(cells.data[0]))] \
                if cells.data else []
            blocks = [read_block(item) for item in items]
            first_invalid = 0
            prev = "0" * 64
            for i, block in enumerate(blocks, start=1):
                if block["index"] != i or \
                        block["prevHash"] != prev or \
                        not block_valid(block):
                    first_invalid = i
                    break
                prev = block["hash"]
            if not blocks:
                first_invalid = 1
            fields = ["valid", "length", "firstInvalid", "tipHash"]
            out = {"valid": H["logical_scalar"](first_invalid == 0),
                   "length": num(len(blocks)),
                   "firstInvalid": num(first_invalid),
                   "tipHash": blocks[-1]["hash"] if blocks else ""}
            return StructArray(fields, [[out]])
        raise EvalError("blockchain: عمل یکی از 'build' و 'mine' و "
                        "'verify' و 'verifyblock' است")

    return {"blockchain": (
        blockchain,
        "chain = blockchain('build', dataCell, difficulty, "
        "startTimestamp) / info = blockchain('verify', chain)\n"
        "زنجیرهٔ بلوکی با اثبات کار: هش هر بلوک روی نمایه و زمان و "
        "داده و هش پیشین و نونس با SHA-256 ساخته می‌شود و استخراج "
        "نونسی می‌جوید که هش با difficulty صفر هگزادسیمال آغاز شود؛ "
        "بلوک نخست پیدایش با هش پیشین صفر است و فاصلهٔ زمانی بلوک‌ها "
        "600 ثانیه. وارسی پیوند و هش و اثبات کار همهٔ بلوک‌ها را "
        "می‌سنجد و نخستین بلوک نامعتبر را گزارش می‌کند؛ دست‌کاری "
        "دادهٔ هر بلوک زنجیره را می‌شکند.\n"
        "مثال: chain = blockchain('build', {'genesis', 'tx1', "
        "'tx2'}, 3, 1700000000); info = blockchain('verify', chain);",
        (-1, 1), "رمزنگاری و امنیت داده")}
