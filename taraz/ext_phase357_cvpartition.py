"""Phase 357: cvpartition - cross-validation partitions.

Stratified K-fold (default when labels are given), stratified
holdout and leave-one-out, all reproducible from Seed.  The
partition struct carries TrainIndices/TestIndices cells;
cvTraining/cvTest return the logical masks for one fold.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def labels_or_n(v):
        """Returns (n, codes or None)."""
        if isinstance(v, (CellArray, StringArray)):
            flat = [x for row in v.data for x in row]
            if not flat or not all(isinstance(x, str) for x in flat):
                err("cvpartition: برچسب‌ها بردار عددی یا سلول "
                    "رشته‌ها هستند")
            classes = sorted(set(flat))
            return len(flat), np.array(
                [classes.index(x) for x in flat])
        if text_of(v) is not None:
            err("cvpartition: ورودی نخست یا شمار مشاهده‌هاست یا "
                "بردار برچسب")
        try:
            a = as_array(v)
        except EvalError:
            err("cvpartition: ورودی نخست یا شمار مشاهده‌هاست یا "
                "بردار برچسب")
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0:
            err("cvpartition: ورودی نخست یا شمار مشاهده‌هاست یا "
                "بردار برچسب")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err("cvpartition: برچسب‌ها حقیقی‌اند")
            a = a.real
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            err("cvpartition: برچسب‌ها متناهی باشند")
        if a.size == 1:
            nv = float(a.ravel()[0])
            if nv != int(nv) or nv < 2:
                err("cvpartition: شمار مشاهده‌ها عدد صحیح دست‌کم "
                    "2 است")
            return int(nv), None
        flat = a.ravel(order="F") if a.shape[1] == 1 else a.ravel()
        classes = sorted(set(float(x) for x in flat))
        return len(flat), np.array(
            [classes.index(float(x)) for x in flat])

    def cvpartition(it, a):
        if len(a) < 1:
            err("cvpartition یک ورودی می‌خواهد: "
                "c = cvpartition(y, 'KFold', 5)")
        n, codes = labels_or_n(a[0])
        rest = list(a[1:])
        # Positional type form: 'KFold', k / 'HoldOut', p /
        # 'Leaveout' -- then name-value options may follow.
        part_type, part_value = None, None
        if rest and text_of(rest[0]) is not None:
            t = text_of(rest[0]).strip().lower()
            if t in ("kfold", "holdout", "leaveout"):
                part_type = t
                rest.pop(0)
                if t in ("kfold", "holdout"):
                    if not rest:
                        err(f"cvpartition: پس از '{t}' مقدارش "
                            "می‌آید")
                    part_value = rest.pop(0)
        opts = name_value("cvpartition", rest,
                          ["KFold", "HoldOut", "Leaveout", "Seed",
                           "Stratify"])
        if "KFold" in opts:
            if part_type is not None:
                err("cvpartition: نوع تقسیم یک بار داده می‌شود")
            part_type, part_value = "kfold", opts["KFold"]
        if "HoldOut" in opts:
            if part_type is not None:
                err("cvpartition: نوع تقسیم یک بار داده می‌شود")
            part_type, part_value = "holdout", opts["HoldOut"]
        if "Leaveout" in opts:
            if part_type is not None:
                err("cvpartition: نوع تقسیم یک بار داده می‌شود")
            part_type = "leaveout"
        if part_type is None:
            part_type, part_value = "kfold", 10
        seed = 0
        if "Seed" in opts:
            try:
                v = float(scalar(opts["Seed"]))
            except EvalError:
                err("cvpartition: Seed عدد صحیح نامنفی است")
            if v != int(v) or v < 0:
                err("cvpartition: Seed عدد صحیح نامنفی است")
            seed = int(v)
        stratify = codes is not None
        if "Stratify" in opts:
            v = opts["Stratify"]
            t = text_of(v)
            if t is not None:
                if t.strip().lower() in ("true", "on", "yes"):
                    stratify = True
                elif t.strip().lower() in ("false", "off", "no"):
                    stratify = False
                else:
                    err("cvpartition: Stratify یا true است یا false")
            else:
                try:
                    stratify = bool(scalar(v))
                except EvalError:
                    err("cvpartition: Stratify یا true است یا false")
            if stratify and codes is None:
                err("cvpartition: طبقه‌بندی به برچسب نیاز دارد، "
                    "نه فقط شمار مشاهده‌ها")
        rng = np.random.default_rng(seed)
        test_sets = []
        if part_type == "leaveout":
            test_sets = [[i] for i in range(n)]
            type_name = "leaveout"
        elif part_type == "kfold":
            try:
                kv = float(scalar(part_value)) \
                    if not isinstance(part_value, (int, float)) \
                    else float(part_value)
            except EvalError:
                err("cvpartition: KFold عدد صحیح دست‌کم 2 است")
            if kv != int(kv) or kv < 2:
                err("cvpartition: KFold عدد صحیح دست‌کم 2 است")
            k = int(kv)
            if k > n:
                err("cvpartition: KFold از شمار مشاهده‌ها بیشتر "
                    "نیست")
            folds = [[] for _ in range(k)]
            if stratify:
                for c in sorted(set(codes.tolist())):
                    idx = np.where(codes == c)[0]
                    idx = idx[rng.permutation(len(idx))]
                    for pos, i in enumerate(idx):
                        folds[pos % k].append(int(i))
            else:
                idx = rng.permutation(n)
                base, extra = divmod(n, k)
                start = 0
                for f in range(k):
                    size = base + (1 if f < extra else 0)
                    folds[f] = [int(i)
                                for i in idx[start:start + size]]
                    start += size
            if any(len(f) == 0 for f in folds):
                err("cvpartition: چین خالی پدید آمد؛ KFold را "
                    "کمتر کن")
            test_sets = [sorted(f) for f in folds]
            type_name = "kfold"
        else:  # holdout
            try:
                pv = float(scalar(part_value)) \
                    if not isinstance(part_value, (int, float)) \
                    else float(part_value)
            except EvalError:
                err("cvpartition: HoldOut کسری میان 0 و 1 است")
            if not 0.0 < pv < 1.0:
                err("cvpartition: HoldOut کسری میان 0 و 1 است")
            test_idx = []
            if stratify:
                for c in sorted(set(codes.tolist())):
                    idx = np.where(codes == c)[0]
                    idx = idx[rng.permutation(len(idx))]
                    take = int(round(pv * len(idx)))
                    take = min(max(take, 1), len(idx) - 1) \
                        if len(idx) > 1 else 0
                    test_idx.extend(int(i) for i in idx[:take])
            else:
                idx = rng.permutation(n)
                take = min(max(int(round(pv * n)), 1), n - 1)
                test_idx = [int(i) for i in idx[:take]]
            if not test_idx or len(test_idx) >= n:
                err("cvpartition: HoldOut مجموعهٔ آزمون یا آموزش "
                    "را خالی می‌کند")
            test_sets = [sorted(test_idx)]
            type_name = "holdout"
        all_idx = set(range(n))
        train_sets = [sorted(all_idx - set(t)) for t in test_sets]
        fields = {
            "ModelType": "cvpartition",
            "Type": type_name,
            "NumObservations": num(n),
            "NumTestSets": num(len(test_sets)),
            "TrainIndices": CellArray(
                [[np.array(t, dtype=float).reshape(-1, 1) + 1]
                 for t in train_sets]),
            "TestIndices": CellArray(
                [[np.array(t, dtype=float).reshape(-1, 1) + 1]
                 for t in test_sets]),
            "TrainSize": np.array(
                [len(t) for t in train_sets],
                dtype=float).reshape(-1, 1),
            "TestSize": np.array(
                [len(t) for t in test_sets],
                dtype=float).reshape(-1, 1),
            "Stratify": H["logical_scalar"](stratify),
            "Seed": num(seed),
        }
        return StructArray(list(fields), [[fields]])

    def mask(it, a, which):
        name = "cvTraining" if which == "TrainIndices" else "cvTest"
        if len(a) not in (1, 2):
            err(f"{name} یک یا دو ورودی می‌خواهد: "
                f"mask = {name}(c, i)")
        c = a[0]
        if not isinstance(c, StructArray) or c.size != 1 \
                or c.data[0][0].get("ModelType") != "cvpartition":
            err(f"{name}: ورودی نخست ساختار cvpartition است")
        d = c.data[0][0]
        num_sets = int(float(np.asarray(
            d["NumTestSets"]).ravel()[0]))
        fold = 1
        if len(a) == 2:
            try:
                v = float(scalar(a[1]))
            except EvalError:
                err(f"{name}: شمارهٔ چین عدد صحیح است")
            if v != int(v) or not 1 <= v <= num_sets:
                err(f"{name}: شمارهٔ چین میان 1 و {num_sets} است")
            fold = int(v)
        elif num_sets != 1:
            err(f"{name}: برای {num_sets} چین شمارهٔ چین لازم است")
        n = int(float(np.asarray(d["NumObservations"]).ravel()[0]))
        idx = np.asarray(d[which].data[fold - 1][0],
                         dtype=float).ravel().astype(int) - 1
        out = np.zeros(n, dtype=bool)
        out[idx] = True
        return out.reshape(-1, 1)

    cat = "یادگیری ماشین"
    return {
        "cvpartition": (cvpartition,
                        "c = cvpartition(y, 'KFold', 5, 'Seed', 0)\n"
                        "تقسیم اعتبارسنجی متقابل: 'KFold' با k چین "
                        "(پیش‌فرض 10)، 'HoldOut' با کسر آزمون، یا "
                        "'Leaveout'. اگر برچسب y داده شود تقسیم "
                        "پیش‌فرض طبقه‌بندی‌شده است (Stratify) تا "
                        "نسبت کلاس‌ها در هر چین بماند؛ Seed "
                        "تکرارپذیری را تضمین می‌کند. ساختار "
                        "TrainIndices و TestIndices (سلول، "
                        "اندیس از 1) و NumTestSets و TestSize "
                        "دارد؛ ماسک هر چین با cvTraining و cvTest "
                        "است.\n"
                        "مثال: c = cvpartition([1;1;1;1;2;2;2;2], "
                        "'KFold', 2); mask = cvTest(c, 1)",
                        (-1, 1), cat),
        "cvTraining": (lambda it, a: mask(it, a, "TrainIndices"),
                       "mask = cvTraining(c, i)\n"
                       "ماسک منطقی آموزش چین i از تقسیم cvpartition "
                       "(برای HoldOut شماره لازم نیست).\n"
                       "مثال: c = cvpartition(10, 'HoldOut', 0.3); "
                       "mask = cvTraining(c)",
                       (-1, 1), cat),
        "cvTest": (lambda it, a: mask(it, a, "TestIndices"),
                   "mask = cvTest(c, i)\n"
                   "ماسک منطقی آزمون چین i از تقسیم cvpartition "
                   "(برای HoldOut شماره لازم نیست).\n"
                   "مثال: c = cvpartition(10, 'HoldOut', 0.3); "
                   "mask = cvTest(c)",
                   (-1, 1), cat),
    }
