"""Phase 544: auction mechanisms (auction).

Single item: first-price, second-price (Vickrey), English (second
price plus increment, capped at the winning bid) and Dutch (winner
stops at own threshold), each with an optional reserve price.
Multi-item 'vcg': bids matrix (bidders x items), welfare-maximizing
assignment with Vickrey-Clarke-Groves payments.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def auction(it, a):
        if len(a) < 1:
            raise EvalError(
                "auction دست‌کم یک ورودی می‌خواهد: [price, info] = "
                "auction(bids, 'second', 'Reserve', r)")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError("auction: bids باید عددی حقیقی باشد")
        bids = np.asarray(arr, dtype=float)
        if bids.ndim != 2 or bids.size == 0:
            raise EvalError("auction: bids بردار پیشنهادها یا در شیوهٔ "
                            "'vcg' ماتریس پیشنهاددهنده در کالا است")
        if not np.all(np.isfinite(bids)) or np.any(bids < 0):
            raise EvalError("auction: پیشنهادها نامنفی و متناهی‌اند")
        rest = list(a[1:])
        kind = "second"
        if rest and H["text_of"](rest[0]) is not None \
                and (len(rest) == 1 or H["text_of"](rest[0]).strip()
                     .lower() in ("first", "second", "vickrey",
                                   "english", "dutch", "vcg")):
            kind = H["text_of"](rest[0]).strip().lower()
            rest = rest[1:]
        if len(rest) % 2:
            raise EvalError("auction: گزینه‌ها جفت نام-مقدارند: "
                            "'Reserve', 100")
        opts = name_value("auction", rest,
                          ["Reserve", "Increment", "Values"])

        def opt_scalar(name, default):
            if name not in opts:
                return default
            oarr = as_array(opts[name])
            if not isinstance(oarr, np.ndarray) or oarr.size != 1:
                raise EvalError(f"auction: {name} اسکالر است")
            x = float(np.asarray(oarr, dtype=float).ravel()[0])
            if not np.isfinite(x) or x < 0:
                raise EvalError(f"auction: {name} نامنفی و متناهی است")
            return x

        reserve = opt_scalar("Reserve", 0.0)
        increment = opt_scalar("Increment", 1.0)
        if kind == "vickrey":
            kind = "second"

        if kind == "vcg":
            from scipy.optimize import linear_sum_assignment
            B = bids
            m, n = B.shape

            def welfare(mat):
                if mat.size == 0 or min(mat.shape) == 0:
                    return 0.0, None
                r, c = linear_sum_assignment(-mat)
                return float(np.sum(mat[r, c])), (r, c)

            total, assign = welfare(B)
            assignment = np.zeros(m)
            payments = np.zeros(m)
            if assign is not None:
                r, c = assign
                for i, j in zip(r, c):
                    if B[i, j] > 0:
                        assignment[i] = j + 1
            for i in range(m):
                if assignment[i] == 0:
                    continue
                others_without, _ = welfare(np.delete(B, i, axis=0))
                others_with = total - B[i, int(assignment[i]) - 1]
                payments[i] = max(0.0, others_without - others_with)
            fields = ["assignment", "payments", "totalWelfare",
                      "totalPayments", "kind"]
            row = {
                "assignment": assignment.reshape(1, -1),
                "payments": payments.reshape(1, -1),
                "totalWelfare": np.array([[total]]),
                "totalPayments": np.array([[float(np.sum(payments))]]),
                "kind": kind,
            }
            return multi_out(it, [np.array([[float(np.sum(payments))]]),
                                  StructArray(fields, [[row]])])

        if min(bids.shape) != 1:
            raise EvalError("auction: در حراج تک‌کالا bids بردار "
                            "پیشنهادهاست؛ ماتریس فقط با 'vcg'")
        b = bids.ravel()
        order = np.argsort(-b, kind="stable")
        winner = int(order[0]) + 1
        top = float(b[order[0]])
        second = float(b[order[1]]) if len(b) > 1 else 0.0
        tied = np.where(b == top)[0] + 1
        sold = top >= reserve and top > 0
        if not sold:
            winner = 0
            price = 0.0
        elif kind == "first" or kind == "dutch":
            price = top
        elif kind == "second":
            price = max(second, reserve)
        else:  # english: stops one increment past the runner-up,
            # or at the reserve when nobody else reaches it
            price = min(top, second + increment) \
                if second >= reserve else reserve
        surplus = float("nan")
        if "Values" in opts:
            varr = as_array(opts["Values"])
            if not isinstance(varr, np.ndarray) or np.iscomplexobj(varr):
                raise EvalError("auction: Values بردار ارزش‌های واقعی "
                                "پیشنهاددهندگان است")
            vals = np.asarray(varr, dtype=float)
            if min(vals.shape) != 1 or vals.size != len(b):
                raise EvalError("auction: Values برای هر پیشنهاددهنده "
                                "یک ارزش دارد")
            if sold:
                surplus = float(vals.ravel()[winner - 1] - price)
        fields = ["winner", "sold", "winningBid", "secondBid",
                  "reserve", "tiedBidders", "winnerSurplus", "kind"]
        row = {
            "winner": np.array([[float(winner)]]),
            "sold": H["logical_scalar"](sold),
            "winningBid": np.array([[top]]),
            "secondBid": np.array([[second]]),
            "reserve": np.array([[reserve]]),
            "tiedBidders": tied.astype(float).reshape(1, -1),
            "winnerSurplus": np.array([[surplus]]),
            "kind": kind,
        }
        return multi_out(it, [np.array([[price]]),
                              StructArray(fields, [[row]])])

    return {"auction": (
        auction,
        "[price, info] = auction(bids [, kind, 'Reserve', r, "
        "'Increment', d, 'Values', v])\n"
        "حراج تک‌کالا با بردار پیشنهادها: 'first' قیمت اول (برنده "
        "پیشنهاد خودش را می‌پردازد)، 'second' یا 'vickrey' قیمت دوم "
        "(بیشینهٔ پیشنهاد دوم و قیمت ذخیره r)، 'english' صعودی (قیمت "
        "دوم به‌علاوهٔ گام d، سقف پیشنهاد برنده) و 'dutch' نزولی "
        "(برنده در آستانهٔ خودش متوقف می‌شود). تساوی با کمترین اندیس "
        "شکسته و در info گزارش می‌شود؛ زیر قیمت ذخیره فروش نیست و "
        "winner صفر است. با 'Values' مازاد برنده هم می‌آید. با ماتریس "
        "پیشنهاددهنده در کالا و kind برابر 'vcg'، تخصیص بیشینه‌ساز "
        "رفاه و پرداخت‌های VCG هر پیشنهاددهنده برمی‌گردد و price مجموع "
        "پرداخت‌هاست.\n"
        "مثال: [price, info] = auction([80 100 90], 'second', "
        "'Reserve', 50)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
