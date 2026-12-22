"""Phase 883: memory pool allocator simulation (mempool).

mempool(ops, capacity) replays allocation operations against a
fixed pool: each row of ops is [1, size] to allocate (ids count
up from 1) or [-1, id] to free.  Sizes round up to 8-byte
alignment, allocation is first-fit over the free list, freed
blocks coalesce with neighbours, and a failed allocation
returns -1 instead of raising.  info reports peak/final use,
fragmentation (1 - largestFree/freeBytes) and internal waste
from alignment -- the numbers that decide whether a pool beats
malloc in a hot loop.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mem_pool(it, a):
        if len(a) != 2:
            raise EvalError(
                "mempool عمل‌ها و گنجایش می‌خواهد: "
                "[addrs, info] = mempool([1 64; -1 1], 1024)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("mempool: عمل‌ها ماتریس عددی‌اند")
        ops = H["as_array"](a[0])
        if not isinstance(ops, np.ndarray) or ops.ndim != 2 \
                or ops.shape[1] != 2 or ops.shape[0] == 0:
            raise EvalError(
                "mempool: عمل‌ها ماتریس n×2 است: [1 اندازه] یا "
                "[-1 شناسه]")
        if ops.shape[0] > 100000:
            raise EvalError("mempool: عمل‌ها بیش از اندازه‌اند")
        if np.iscomplexobj(ops) and np.any(ops.imag != 0):
            raise EvalError("mempool: عمل‌ها حقیقی‌اند")
        ops = np.asarray(ops, dtype=float)
        raw_cap = H["scalar"](a[1])
        if raw_cap != int(raw_cap) or not 8 <= raw_cap <= 10 ** 9:
            raise EvalError(
                "mempool: گنجایش عدد صحیح دست‌کم 8 بایت است")
        capacity = int(raw_cap)
        free_blocks = [[0, capacity]]  # [address, size], sorted
        live = {}  # id -> (address, rounded, requested)
        next_id = 0
        addrs = []
        used = 0
        peak = 0
        allocs = frees = failures = 0
        internal_waste = 0

        def coalesce():
            free_blocks.sort()
            merged = []
            for addr, size in free_blocks:
                if merged and merged[-1][0] + merged[-1][1] == addr:
                    merged[-1][1] += size
                else:
                    merged.append([addr, size])
            free_blocks[:] = merged

        for op, value in ops:
            if op == 1:
                if value != int(value) or value < 1:
                    raise EvalError(
                        "mempool: اندازهٔ تخصیص عدد صحیح مثبت است")
                next_id += 1
                allocs += 1
                rounded = int(math.ceil(value / 8.0)) * 8
                placed = -1
                for block in free_blocks:
                    if block[1] >= rounded:
                        placed = block[0]
                        block[0] += rounded
                        block[1] -= rounded
                        if block[1] == 0:
                            free_blocks.remove(block)
                        break
                if placed < 0:
                    failures += 1
                    live[next_id] = None
                else:
                    live[next_id] = (placed, rounded, int(value))
                    used += rounded
                    peak = max(peak, used)
                    internal_waste += rounded - int(value)
                addrs.append(float(placed))
            elif op == -1:
                if value != int(value) or int(value) not in live \
                        or live[int(value)] is None:
                    raise EvalError(
                        "mempool: آزادسازی شناسهٔ زنده می‌خواهد")
                addr, rounded, requested = live.pop(int(value))
                frees += 1
                used -= rounded
                internal_waste -= rounded - requested
                free_blocks.append([addr, rounded])
                coalesce()
                addrs.append(float(addr))
            else:
                raise EvalError(
                    "mempool: عمل یا 1 (تخصیص) یا -1 (آزادسازی) است")
        free_bytes = capacity - used
        largest_free = max((size for _, size in free_blocks),
                           default=0)
        fields = ["capacity", "peakUsed", "finalUsed", "freeBytes",
                  "largestFree", "fragmentation", "allocs",
                  "frees", "failures", "internalWaste",
                  "freeBlocks"]
        row = {
            "capacity": num(capacity),
            "peakUsed": num(peak),
            "finalUsed": num(used),
            "freeBytes": num(free_bytes),
            "largestFree": num(largest_free),
            "fragmentation": num(
                1.0 - largest_free / free_bytes
                if free_bytes > 0 else 0.0),
            "allocs": num(allocs),
            "frees": num(frees),
            "failures": num(failures),
            "internalWaste": num(internal_waste),
            "freeBlocks": num(len(free_blocks)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([[v] for v in addrs], dtype=float), info])

    return {
        "mempool": (
            mem_pool,
            "[addrs, info] = mempool(ops, capacity)\n"
            "شبیه‌سازی استخر حافظه: هر سطر ops یا [1 اندازه] برای "
            "تخصیص (شناسه‌ها از ۱ شمرده می‌شوند) یا [-1 شناسه] "
            "برای آزادسازی است. اندازه به مضرب ۸ گرد می‌شود، "
            "تخصیص نخست‌جا (first-fit) روی فهرست آزاد است، "
            "بلوک‌های آزاد همسایه یکی می‌شوند و تخصیص ناموفق "
            "به‌جای خطا ۱- برمی‌گرداند. info اوج و پایان مصرف، "
            "تکه‌تکه‌شدن و اتلاف درونی هم‌ترازی را دارد.\n"
            "مثال: [addrs, info] = mempool([1 30; 1 30; -1 1; "
            "1 20], 100)",
            (2, 2), "سرعت و پروفایل"),
    }
