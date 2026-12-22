"""Phase 258: first-fit decreasing bin packing (binpack)."""

import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def binpack(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "binpack یک یا دو ورودی می‌خواهد: "
                "[bins, nbins, loads, assign, info] = binpack(sizes, capacity)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("binpack: sizes باید بردار عددی باشد، نه رشته")
        S = H["as_array"](a[0])
        if np.iscomplexobj(S):
            if np.any(S.imag != 0):
                raise EvalError("binpack: sizes نباید مختلط باشد")
            S = S.real
        S = np.asarray(S, dtype=float)
        if S.ndim != 2 or min(S.shape) > 1 or S.size == 0:
            raise EvalError("binpack: sizes باید بردار ناتهی باشد")
        sizes = S.reshape(-1)
        capacity = 1.0
        if len(a) == 2:
            if H["text_of"](a[1]) is not None:
                raise EvalError("binpack: capacity باید عدد باشد، نه رشته")
            cap_a = np.asarray(H["as_array"](a[1]), dtype=float)
            if cap_a.size != 1:
                raise EvalError("binpack: capacity باید یک عدد اسکالر باشد")
            capacity = float(cap_a.reshape(-1)[0])
        if not np.all(np.isfinite(sizes)) or not math.isfinite(capacity):
            raise EvalError("binpack: اندازه‌ها و ظرفیت باید متناهی باشند")
        if capacity <= 0:
            raise EvalError("binpack: ظرفیت سطل باید مثبت باشد")
        if np.any(sizes <= 0):
            raise EvalError("binpack: اندازهٔ هر قلم باید مثبت باشد")
        too_big = np.nonzero(sizes > capacity + 1e-12)[0]
        if too_big.size:
            raise EvalError(
                "binpack: قلم "
                + "، ".join(str(int(i) + 1) for i in too_big)
                + " از ظرفیت سطل بزرگ‌تر است و در هیچ سطلی نمی‌نشیند")
        # First-fit decreasing: largest first (index order on ties), each
        # item into the first bin with room, else a fresh bin.
        order = sorted(range(sizes.size),
                       key=lambda i: (-sizes[i], i))
        bins = []
        loads = []
        assign = np.zeros(sizes.size, dtype=int)
        for i in order:
            placed = False
            for b in range(len(bins)):
                if loads[b] + sizes[i] <= capacity + 1e-12:
                    bins[b].append(i)
                    loads[b] += float(sizes[i])
                    assign[i] = b + 1
                    placed = True
                    break
            if not placed:
                bins.append([i])
                loads.append(float(sizes[i]))
                assign[i] = len(bins)
        nbins = len(bins)
        lower = max(
            math.ceil(float(sizes.sum()) / capacity - 1e-12),
            int(np.count_nonzero(sizes > capacity / 2)))
        info = H["StructArray"](
            ["lowerBound", "waste", "utilization", "capacity"],
            [[{"lowerBound": np.array([[float(lower)]]),
               "waste": np.array(
                   [[nbins * capacity - float(sizes.sum())]]),
               "utilization": np.array(
                   [[float(sizes.sum()) / (nbins * capacity)]]),
               "capacity": np.array([[capacity]])}]])
        bins_cell = H["CellArray"](
            [[np.array([[i + 1 for i in b]], dtype=float)] for b in bins])
        return H["multi_out"](it, [
            bins_cell, np.array([[float(nbins)]]),
            np.array([loads], dtype=float),
            assign.reshape(1, -1).astype(float), info])

    help_text = (
        "[bins, nbins, loads, assign, info] = binpack(sizes, capacity)\n"
        "بسته‌بندی سطل با روش first-fit decreasing: قلم‌ها از بزرگ به کوچک "
        "مرتب می‌شوند و هر قلم در نخستین سطلی می‌نشیند که جا دارد، وگرنه "
        "سطل تازه باز می‌شود؛ capacity ظرفیت هر سطل است (پیش‌فرض 1) و قلم "
        "بزرگ‌تر از ظرفیت خطاست. bins سلول‌آرایهٔ شمارهٔ قلم‌های هر سطل به "
        "ترتیب نشاندن، nbins شمار سطل‌ها، loads بار هر سطل و assign(i) سطل "
        "قلم i است. info ساختار lowerBound/waste/utilization/capacity است: "
        "lowerBound کران پایین بیشینهٔ سقف مجموع اندازه‌ها بر ظرفیت و شمار "
        "قلم‌های بزرگ‌تر از نصف ظرفیت، waste فضای خالی کل و utilization "
        "نسبت پرشدگی است. روش ابتکاری است و کمینهٔ سطل را تضمین نمی‌کند. "
        "خروجی تکی همان bins است.\n"
        "مثال: [bins, nbins, loads] = binpack([0.6 0.6 0.5 0.5 0.4 0.4], 1)")
    return {"binpack": (binpack, help_text, (-1, 5),
                        "جعبه‌ابزار مهندسی صنایع")}
