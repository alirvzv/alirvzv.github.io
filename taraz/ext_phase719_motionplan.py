"""Phase 719: motionplan -- rest-to-rest trajectory generation.

[t, q, qd, qdd, info] = motionplan(waypoints, dt) moves every
joint (columns) through the waypoint rows, stopping at each one.
Method 'quintic' (default) and 'cubic' are polynomial blends with
zero end velocity (quintic also zero end acceleration); their
segment Duration is stretched automatically until MaxVelocity and
MaxAcceleration hold for every joint, using the exact peak factors
(quintic 15/8 and 10/sqrt(3); cubic 3/2 and 6).  Method
'trapezoidal' builds the time-optimal trapezoidal (or triangular)
profile per joint under the limits and synchronises joints to the
slowest one.  info: durations per segment, total time, peak
velocity/acceleration actually reached.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, name, what):
        arr = H["as_array"](v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"{name}: {what} ماتریس حقیقی است")
        arr = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: {what} متناهی است")
        return arr

    def opts_of(a, idx, name, allowed):
        rest = a[idx:]
        if not rest:
            return {}
        if len(rest) == 1 and isinstance(rest[0], StructArray):
            if rest[0].size != 1:
                raise EvalError(f"{name}: opts ساختار اسکالر است")
            out = {}
            for k, v in rest[0].data[0][0].items():
                canon = next((c for c in allowed
                              if c.lower() == k.lower()), None)
                if canon is None:
                    raise EvalError(f"{name}: گزینهٔ ناشناخته: {k}")
                out[canon] = v
            return out
        return H["name_value"](name, rest, allowed)

    def motionplan(it, a):
        name = "motionplan"
        if len(a) < 2:
            raise EvalError(
                "motionplan دو ورودی می‌خواهد: "
                "[t, q, qd, qdd] = motionplan(waypoints, dt)")
        wp = mat(a[0], name, "waypoints")
        if wp.ndim == 1:
            wp = wp.reshape(-1, 1)
        if wp.shape[0] < 2 or wp.shape[0] > 1000 or wp.shape[1] > 64:
            raise EvalError(
                "motionplan: waypoints دست‌کم دو سطر نقطهٔ مسیر است")
        dt = float(H["scalar"](a[1]))
        if not math.isfinite(dt) or dt <= 0:
            raise EvalError("motionplan: dt گام زمانی مثبت است")
        opts = opts_of(a, 2, name,
                       ["Method", "Duration", "MaxVelocity",
                        "MaxAcceleration"])
        method = "quintic"
        if "Method" in opts:
            t = H["text_of"](opts["Method"])
            if t is None or t.strip().lower() not in (
                    "quintic", "cubic", "trapezoidal"):
                raise EvalError(
                    "motionplan: Method یکی از 'quintic' و 'cubic' و "
                    "'trapezoidal' است")
            method = t.strip().lower()
        duration = None
        if "Duration" in opts:
            duration = mat(opts["Duration"], name, "Duration").ravel()
            if len(duration) == 1:
                duration = np.full(wp.shape[0] - 1, duration[0])
            if len(duration) != wp.shape[0] - 1 \
                    or np.any(duration <= 0):
                raise EvalError(
                    "motionplan: Duration اسکالر یا به شمار قطعه‌ها و "
                    "مثبت است")
        vmax = amax = None
        for key in ("MaxVelocity", "MaxAcceleration"):
            if key in opts:
                v = mat(opts[key], name, key).ravel()
                if len(v) == 1:
                    v = np.full(wp.shape[1], v[0])
                if len(v) != wp.shape[1] or np.any(v <= 0):
                    raise EvalError(
                        f"motionplan: {key} مثبت و اسکالر یا به شمار "
                        "مفصل‌هاست")
                if key == "MaxVelocity":
                    vmax = v
                else:
                    amax = v
        if method == "trapezoidal" and (vmax is None or amax is None):
            raise EvalError(
                "motionplan: trapezoidal هر دو کران MaxVelocity و "
                "MaxAcceleration را می‌خواهد")

        segments = []  # (duration, callable tau->(s, sd, sdd) per joint)
        durations = []
        for seg in range(wp.shape[0] - 1):
            delta = wp[seg + 1] - wp[seg]
            if method in ("quintic", "cubic"):
                dur = 1.0 if duration is None else duration[seg]
                kv, ka = (15 / 8, 10 / math.sqrt(3)) \
                    if method == "quintic" else (1.5, 6.0)
                if vmax is not None:
                    dur = max(dur, float(np.max(
                        kv * np.abs(delta) / vmax)))
                if amax is not None:
                    dur = max(dur, float(np.max(np.sqrt(
                        ka * np.abs(delta) / amax))))
                durations.append(dur)

                def blend(tau, method=method):
                    if method == "quintic":
                        return (10 * tau ** 3 - 15 * tau ** 4
                                + 6 * tau ** 5,
                                30 * tau ** 2 - 60 * tau ** 3
                                + 30 * tau ** 4,
                                60 * tau - 180 * tau ** 2
                                + 120 * tau ** 3)
                    return (3 * tau ** 2 - 2 * tau ** 3,
                            6 * tau - 6 * tau ** 2,
                            6 - 12 * tau)

                segments.append((dur, blend))
            else:
                # Per-joint trapezoidal timing, synchronised to the
                # slowest joint by stretching its profile in time
                # (peak velocity and acceleration only fall).
                profiles = []
                dur = 0.0
                for j in range(wp.shape[1]):
                    dist = abs(delta[j])
                    if dist == 0:
                        profiles.append((0.0, 0.0, 0.0))
                        continue
                    t_acc = vmax[j] / amax[j]
                    d_acc = amax[j] * t_acc ** 2  # both ramps together
                    if d_acc >= dist:
                        t_acc = math.sqrt(dist / amax[j])
                        t_cruise = 0.0
                        v_peak = amax[j] * t_acc
                    else:
                        t_cruise = (dist - d_acc) / vmax[j]
                        v_peak = vmax[j]
                    profiles.append((t_acc, t_cruise, v_peak))
                    dur = max(dur, 2 * t_acc + t_cruise)
                if duration is not None:
                    dur = max(dur, duration[seg])
                if dur == 0:
                    dur = dt
                durations.append(dur)
                segments.append((dur, profiles))

        total = float(sum(durations))
        steps = int(round(total / dt))
        if steps < 1 or steps > 2_000_000:
            raise EvalError(
                "motionplan: شمار نمونه‌ها با این dt بیرون بازه است")
        times = np.linspace(0.0, total, steps + 1)
        # Exact segment boundaries on the sample grid where possible:
        # use the true times, samples are uniform in total time.
        q = np.zeros((steps + 1, wp.shape[1]))
        qd = np.zeros_like(q)
        qdd = np.zeros_like(q)
        bounds = np.concatenate([[0.0], np.cumsum(durations)])
        for k, tk in enumerate(times):
            seg = min(int(np.searchsorted(bounds, tk, side="right")) - 1,
                      len(durations) - 1)
            dur = durations[seg]
            local = min(max(tk - bounds[seg], 0.0), dur)
            delta = wp[seg + 1] - wp[seg]
            if method in ("quintic", "cubic"):
                s, sd, sdd = segments[seg][1](local / dur)
                q[k] = wp[seg] + delta * s
                qd[k] = delta * sd / dur
                qdd[k] = delta * sdd / dur ** 2
            else:
                profiles = segments[seg][1]
                for j in range(wp.shape[1]):
                    t_acc, t_cruise, v_peak = profiles[j]
                    own = 2 * t_acc + t_cruise
                    if own == 0 or delta[j] == 0:
                        q[k, j] = wp[seg, j]
                        continue
                    stretch = dur / own
                    tt = local / stretch
                    acc = amax[j] / stretch ** 2
                    vp = v_peak / stretch
                    sign = math.copysign(1.0, delta[j])
                    if tt < t_acc * stretch:
                        pos = 0.5 * acc * local ** 2
                        vel = acc * local
                        a_j = acc
                    elif tt < (t_acc + t_cruise) * stretch:
                        pos = (0.5 * acc * (t_acc * stretch) ** 2
                               + vp * (local - t_acc * stretch))
                        vel, a_j = vp, 0.0
                    else:
                        remain = dur - local
                        pos = abs(delta[j]) - 0.5 * acc * remain ** 2
                        vel = acc * remain
                        a_j = -acc
                    q[k, j] = wp[seg, j] + sign * pos
                    qd[k, j] = sign * vel
                    qdd[k, j] = sign * a_j
        q[-1] = wp[-1]
        qd[-1] = 0.0
        fields = ["durations", "totalTime", "peakVelocity",
                  "peakAcceleration", "method"]
        row = {"durations": np.array(durations).reshape(1, -1),
               "totalTime": num(total),
               "peakVelocity": np.max(np.abs(qd), axis=0).reshape(1, -1),
               "peakAcceleration":
                   np.max(np.abs(qdd), axis=0).reshape(1, -1),
               "method": method}
        return multi_out(it, [times.reshape(-1, 1), q, qd, qdd,
                              StructArray(fields, [[row]])])

    return {"motionplan": (
        motionplan,
        "[t, q, qd, qdd, info] = motionplan(waypoints, dt)\n"
        "تولید مسیر حرکت مفصل‌ها از میان سطرهای waypoints با توقف در "
        "هر نقطه: روش quintic سرعت و شتاب دو سر را صفر و cubic سرعت "
        "دو سر را صفر می‌کند و Duration قطعه‌ها خودکار آن‌قدر کشیده "
        "می‌شود که کران‌های MaxVelocity و MaxAcceleration برآورده "
        "شوند؛ روش trapezoidal پروفایل ذوزنقه‌ای بهینهٔ زمانی زیر "
        "همان کران‌ها می‌سازد و مفصل‌ها را هم‌زمان می‌کند. info "
        "زمان قطعه‌ها و قلهٔ سرعت و شتاب رسیده را دارد.\n"
        "مثال: [t, q] = motionplan([0; 1], 0.01, 'Duration', 2)",
        (-1, 5), "رباتیک")}
