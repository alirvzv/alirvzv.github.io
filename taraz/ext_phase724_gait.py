"""Phase 724: gait -- legged gait generation and static stability.

[t, footX, footZ, info] = gait(name) generates foot trajectories
relative to each hip for quadruped gaits walk/trot/pace/bound/
gallop and biped walk/run, with their standard phase offsets and
duty factors.  During stance the foot moves linearly backward;
during swing it follows a cycloid-like arc reaching StepHeight.
Body speed is StrideLength*Frequency/DutyFactor.  Options:
StrideLength, StepHeight, Frequency, DutyFactor, Duration, Dt,
BodyLength, BodyWidth.  info: phase offsets, contact matrix
(samples x legs, logical), speed, and the static stability margin
-- distance from the centre-of-mass projection to the support
polygon, negative or NaN when fewer than three feet are down
(dynamic gaits), so a trot honestly reports no static margin.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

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

    # Leg order quadruped: LF RF LH RH.  Phase = touchdown phase.
    GAITS = {
        "walk": ([0.0, 0.5, 0.25, 0.75], 0.75),
        "trot": ([0.0, 0.5, 0.5, 0.0], 0.5),
        "pace": ([0.0, 0.5, 0.0, 0.5], 0.5),
        "bound": ([0.0, 0.0, 0.5, 0.5], 0.5),
        "gallop": ([0.0, 0.1, 0.5, 0.6], 0.4),
        "bipedwalk": ([0.0, 0.5], 0.6),
        "bipedrun": ([0.0, 0.5], 0.35),
    }

    def gait(it, a):
        name = "gait"
        if len(a) < 1:
            raise EvalError(
                "gait نام می‌خواهد: [t, footX, footZ] = gait('trot')")
        t_name = H["text_of"](a[0])
        if t_name is None or t_name.strip().lower() not in GAITS:
            raise EvalError(
                "gait: نام یکی از walk و trot و pace و bound و "
                "gallop و bipedwalk و bipedrun است")
        key = t_name.strip().lower()
        phases, duty = GAITS[key]
        opts = opts_of(a, 1, name,
                       ["StrideLength", "StepHeight", "Frequency",
                        "DutyFactor", "Duration", "Dt", "BodyLength",
                        "BodyWidth"])
        par = {"StrideLength": 0.4, "StepHeight": 0.1,
               "Frequency": 1.0, "Duration": 2.0, "Dt": 0.001,
               "BodyLength": 0.6, "BodyWidth": 0.4}
        for k in par:
            if k in opts:
                par[k] = float(H["scalar"](opts[k]))
        if "DutyFactor" in opts:
            duty = float(H["scalar"](opts["DutyFactor"]))
        if par["StrideLength"] <= 0 or par["StepHeight"] < 0 \
                or par["Frequency"] <= 0 or par["Duration"] <= 0 \
                or par["Dt"] <= 0 or par["BodyLength"] <= 0 \
                or par["BodyWidth"] <= 0 or not 0 < duty < 1 \
                or not all(math.isfinite(v) for v in par.values()):
            raise EvalError("gait: پارامترها بیرون بازهٔ مجازند")
        steps = int(round(par["Duration"] / par["Dt"]))
        if steps < 1 or steps > 2_000_000:
            raise EvalError("gait: شمار نمونه‌ها بیرون بازه است")
        times = np.linspace(0.0, steps * par["Dt"], steps + 1)
        legs = len(phases)
        foot_x = np.zeros((steps + 1, legs))
        foot_z = np.zeros_like(foot_x)
        contact = np.zeros((steps + 1, legs), dtype=bool)
        stride = par["StrideLength"]
        for leg in range(legs):
            phase = (times * par["Frequency"] + phases[leg]) % 1.0
            stance = phase < duty
            contact[:, leg] = stance
            # Stance: linear sweep +L/2 -> -L/2 on the ground.
            foot_x[stance, leg] = stride * (
                0.5 - phase[stance] / duty)
            # Swing: cycloid arc -L/2 -> +L/2 peaking at StepHeight.
            s = (phase[~stance] - duty) / (1 - duty)
            foot_x[~stance, leg] = stride * (
                -0.5 + s - np.sin(2 * math.pi * s) / (2 * math.pi))
            foot_z[~stance, leg] = par["StepHeight"] * (
                1 - np.cos(2 * math.pi * s)) / 2

        if legs == 4:
            hips = np.array([
                [par["BodyLength"] / 2, par["BodyWidth"] / 2],
                [par["BodyLength"] / 2, -par["BodyWidth"] / 2],
                [-par["BodyLength"] / 2, par["BodyWidth"] / 2],
                [-par["BodyLength"] / 2, -par["BodyWidth"] / 2]])
        else:
            hips = np.array([[0.0, par["BodyWidth"] / 2],
                             [0.0, -par["BodyWidth"] / 2]])
        # Static margin: signed distance from origin to the support
        # polygon (convex hull of planted feet); NaN under 3 feet.
        margins = np.full(steps + 1, np.nan)
        for k in range(steps + 1):
            planted = np.flatnonzero(contact[k])
            if len(planted) < 3:
                continue
            pts = hips[planted].copy()
            pts[:, 0] += foot_x[k, planted]
            # Convex hull (Andrew monotone chain).
            pts = np.array(sorted(map(tuple, pts)))
            if len(pts) < 3:
                continue

            def cross(o, p, q):
                return (p[0] - o[0]) * (q[1] - o[1]) \
                    - (p[1] - o[1]) * (q[0] - o[0])

            lower, upper = [], []
            for p in pts:
                while len(lower) >= 2 and cross(
                        lower[-2], lower[-1], p) <= 0:
                    lower.pop()
                lower.append(tuple(p))
            for p in pts[::-1]:
                while len(upper) >= 2 and cross(
                        upper[-2], upper[-1], p) <= 0:
                    upper.pop()
                upper.append(tuple(p))
            hull = lower[:-1] + upper[:-1]
            if len(hull) < 3:
                continue
            dists = []
            signs = []
            for i in range(len(hull)):
                p = np.array(hull[i])
                q = np.array(hull[(i + 1) % len(hull)])
                edge = q - p
                length = np.linalg.norm(edge)
                if length == 0:
                    continue
                dists.append(abs(edge[0] * (-p[1])
                                 - edge[1] * (-p[0])) / length)
                signs.append(edge[0] * (-p[1]) - edge[1] * (-p[0]))
            inside = all(s >= 0 for s in signs) \
                or all(s <= 0 for s in signs)
            margins[k] = min(dists) if inside else -min(dists)
        finite = margins[np.isfinite(margins)]
        fields = ["phaseOffsets", "dutyFactor", "speed", "contact",
                  "stabilityMargin", "minStabilityMargin",
                  "meanStabilityMargin", "legs"]
        row = {"phaseOffsets": np.array(phases).reshape(1, -1),
               "dutyFactor": num(duty),
               "speed": num(stride * par["Frequency"] / duty),
               "contact": contact,
               "stabilityMargin": margins.reshape(-1, 1),
               "minStabilityMargin":
                   num(np.min(finite)) if len(finite) else num(np.nan),
               "meanStabilityMargin":
                   num(np.mean(finite)) if len(finite) else num(np.nan),
               "legs": num(legs)}
        return multi_out(it, [times.reshape(-1, 1), foot_x, foot_z,
                              StructArray(fields, [[row]])])

    return {"gait": (
        gait,
        "[t, footX, footZ, info] = gait(name)\n"
        "تولید راه‌رفتن ربات پادار: نام‌های walk و trot و pace و "
        "bound و gallop چهارپا و bipedwalk و bipedrun دوپا با فاز و "
        "ضریب وظیفهٔ استانداردشان اند؛ پا در ایستادن خطی عقب می‌رود "
        "و در تاب با کمان سیکلوئیدی تا StepHeight بالا می‌آید. "
        "گزینه‌های StrideLength و Frequency و DutyFactor و "
        "BodyLength و BodyWidth اند و info سرعت بدن، ماتریس تماس و "
        "حاشیهٔ پایداری ایستا را می‌دهد که در گیت‌های پویا مانند "
        "trot صادقانه NaN است.\n"
        "مثال: [t, footX, footZ, info] = gait('walk')",
        (-1, 4), "رباتیک")}
