"""Phase 702: multi-object tracking (objecttrack).

Constant-velocity Kalman filters, one per track, with greedy
nearest-neighbour data association inside a distance gate.  Detections
arrive as rows [frame, x, y]; a detection that matches no live track
starts a new one, and a track that goes unmatched for more than
MaxAge frames is retired.  The output is the smoothed state of every
track at every frame it was alive, so identities survive crossings
that a per-frame nearest-neighbour labeller would swap.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def objecttrack(it, a):
        if len(a) < 1 or len(a) % 2 == 0:
            raise EvalError("objecttrack یک ورودی و گزینه‌های جفت "
                            "نام-مقدار می‌خواهد: [tracks, info] = "
                            "objecttrack(det, 'Gate', 5)")
        try:
            det = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("objecttrack: det باید ماتریس عددی باشد") \
                from None
        if det.ndim != 2 or det.shape[1] != 3 or det.shape[0] == 0 \
                or not np.all(np.isfinite(det)):
            raise EvalError("objecttrack: det ماتریس N×3 با ستون‌های "
                            "[frame, x, y] و مقادیر متناهی است")
        if det.shape[0] > 200000:
            raise EvalError("objecttrack: شمار تشخیص‌ها از سقف 200000 "
                            "بیشتر است")
        opts = H["name_value"]("objecttrack", list(a[1:]),
                               ["Gate", "ProcessNoise", "MeasNoise",
                                "MaxAge"])

        def opt(name, default, lo):
            v = float(H["scalar"](opts[name])) if name in opts \
                else default
            if not np.isfinite(v) or v < lo:
                raise EvalError(f"objecttrack: {name} باید عددی "
                                f"دست‌کم {lo} باشد")
            return v

        gate = opt("Gate", 10.0, 1e-9)
        q = opt("ProcessNoise", 0.01, 0.0)
        r = opt("MeasNoise", 0.1, 1e-12)
        max_age = int(opt("MaxAge", 3, 0))

        frames = det[:, 0]
        if np.any(frames < 1) or np.any(frames != np.round(frames)):
            raise EvalError("objecttrack: شمارهٔ قاب‌ها عدد صحیح "
                            "مثبت (از 1) است")
        order = np.argsort(frames, kind="stable")
        det = det[order]
        f_min, f_max = int(det[0, 0]), int(det[-1, 0])
        if f_max - f_min > 100000:
            raise EvalError("objecttrack: بازهٔ قاب‌ها از سقف 100000 "
                            "بیشتر است")
        by_frame = {}
        for row in det:
            by_frame.setdefault(int(row[0]), []).append(row[1:3])

        # State [x, y, vx, vy]; F and Q for unit frame step.
        F = np.eye(4)
        F[0, 2] = F[1, 3] = 1.0
        Q = q * np.array([[0.25, 0, 0.5, 0], [0, 0.25, 0, 0.5],
                          [0.5, 0, 1.0, 0], [0, 0.5, 0, 1.0]])
        Hm = np.zeros((2, 4))
        Hm[0, 0] = Hm[1, 1] = 1.0
        R = r * np.eye(2)

        tracks = []          # dicts: id, x, P, age, hits
        next_id = 1
        out_rows = []
        retired = 0
        for f in range(f_min, f_max + 1):
            for tr in tracks:                     # predict
                tr["x"] = F @ tr["x"]
                tr["P"] = F @ tr["P"] @ F.T + Q
                tr["age"] += 1
            dets = by_frame.get(f, [])
            # Greedy association on predicted positions, cheapest first.
            pairs = []
            for ti, tr in enumerate(tracks):
                for di, z in enumerate(dets):
                    d = float(np.hypot(*(tr["x"][:2] - z)))
                    if d <= gate:
                        pairs.append((d, ti, di))
            pairs.sort()
            used_t, used_d = set(), set()
            for d, ti, di in pairs:
                if ti in used_t or di in used_d:
                    continue
                used_t.add(ti)
                used_d.add(di)
                tr = tracks[ti]
                z = dets[di]
                S = Hm @ tr["P"] @ Hm.T + R
                K = tr["P"] @ Hm.T @ np.linalg.inv(S)
                tr["x"] = tr["x"] + K @ (z - Hm @ tr["x"])
                tr["P"] = (np.eye(4) - K @ Hm) @ tr["P"]
                tr["age"] = 0
                tr["hits"] += 1
            for di, z in enumerate(dets):         # births
                if di not in used_d:
                    tracks.append({
                        "id": next_id,
                        "x": np.array([z[0], z[1], 0.0, 0.0]),
                        "P": np.diag([r, r, 10.0, 10.0]),
                        "age": 0, "hits": 1})
                    next_id += 1
            alive = []
            for tr in tracks:
                if tr["age"] > max_age:
                    retired += 1
                    continue
                alive.append(tr)
                out_rows.append([f, tr["id"], tr["x"][0], tr["x"][1],
                                 tr["x"][2], tr["x"][3]])
            tracks = alive

        out = np.array(out_rows, dtype=float) if out_rows \
            else np.zeros((0, 6))
        fields = ["trackCount", "retiredCount", "frameRange",
                  "detectionCount"]
        row = {
            "trackCount": num(next_id - 1),
            "retiredCount": num(retired),
            "frameRange": np.array([[f_min, f_max]], dtype=float),
            "detectionCount": num(det.shape[0]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [out, info])

    return {"objecttrack": (
        objecttrack,
        "[tracks, info] = objecttrack(det, 'Gate', g, 'ProcessNoise', "
        "q, 'MeasNoise', r, 'MaxAge', m)\n"
        "ردیابی چندشیئی با فیلتر کالمن سرعت‌ثابت و پیوند نزدیک‌ترین "
        "همسایه در دروازهٔ g: det ردیف‌های [frame, x, y] است و خروجی "
        "tracks ردیف‌های [frame, id, x, y, vx, vy] از حالت هموارشدهٔ "
        "هر رد در هر قاب. تشخیص بی‌همتا رد تازه می‌سازد و ردی که بیش "
        "از MaxAge قاب بی‌تشخیص بماند بازنشسته می‌شود.\n"
        "مثال: det = [(1:5)', (1:5)', 2*(1:5)']; "
        "[tracks, info] = objecttrack(det)",
        (-1, 2), "بینایی و صوت")}
