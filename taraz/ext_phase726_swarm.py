"""Phase 726: swarm -- boids flocking with goal and obstacles.

[pos, vel, info] = swarm(initialPos, initialVel) runs Reynolds
boids in the plane: separation, alignment and cohesion inside a
perception radius, optional attraction to a Goal and repulsion
from circular Obstacles [x y r], with speed clamped to
[MinSpeed, MaxSpeed].  Options: Weights [sep ali coh], 
PerceptionRadius, SeparationRadius, Goal, GoalWeight, Obstacles,
Duration, Dt, MaxSpeed, MinSpeed.  info: polarisation (order
parameter |mean unit velocity|, 1 = perfectly aligned), centroid,
spread (RMS distance to centroid), mean nearest-neighbour
distance and their histories.  With no neighbours in range and no
goal each boid moves in an exact straight line.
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

    def swarm(it, a):
        name = "swarm"
        if len(a) < 2:
            raise EvalError(
                "swarm دو ورودی می‌خواهد: "
                "[pos, vel, info] = swarm(initialPos, initialVel)")
        pos = mat(a[0], name, "initialPos")
        vel = mat(a[1], name, "initialVel")
        if pos.ndim != 2 or pos.shape[1] != 2 or pos.shape[0] == 0 \
                or pos.shape[0] > 5000 or vel.shape != pos.shape:
            raise EvalError(
                "swarm: initialPos و initialVel ماتریس n×2 هم‌اندازه "
                "اند")
        opts = opts_of(a, 2, name,
                       ["Weights", "PerceptionRadius",
                        "SeparationRadius", "Goal", "GoalWeight",
                        "Obstacles", "Duration", "Dt", "MaxSpeed",
                        "MinSpeed"])
        weights = np.array([1.5, 1.0, 0.8])
        if "Weights" in opts:
            weights = mat(opts["Weights"], name, "Weights").ravel()
            if len(weights) != 3 or np.any(weights < 0):
                raise EvalError(
                    "swarm: Weights وزن‌های [جدایی هم‌راستایی چسبندگی] "
                    "نامنفی اند")
        par = {"PerceptionRadius": 2.0, "SeparationRadius": 0.5,
               "GoalWeight": 0.5, "Duration": 5.0, "Dt": 0.01,
               "MaxSpeed": 3.0, "MinSpeed": 0.0}
        for key in par:
            if key in opts:
                par[key] = float(H["scalar"](opts[key]))
        if par["PerceptionRadius"] <= 0 \
                or par["SeparationRadius"] <= 0 \
                or par["Duration"] <= 0 or par["Dt"] <= 0 \
                or par["MaxSpeed"] <= 0 or par["MinSpeed"] < 0 \
                or par["MinSpeed"] > par["MaxSpeed"] \
                or par["GoalWeight"] < 0:
            raise EvalError("swarm: پارامترها بیرون بازهٔ مجازند")
        goal = None
        if "Goal" in opts:
            goal = mat(opts["Goal"], name, "Goal").ravel()
            if len(goal) != 2:
                raise EvalError("swarm: Goal نقطهٔ [x y] است")
        obstacles = np.zeros((0, 3))
        if "Obstacles" in opts:
            obstacles = mat(opts["Obstacles"], name, "Obstacles")
            if obstacles.ndim != 2 or obstacles.shape[1] != 3 \
                    or np.any(obstacles[:, 2] <= 0):
                raise EvalError(
                    "swarm: Obstacles سطرهای [x y r] با شعاع مثبت است")
        steps = int(round(par["Duration"] / par["Dt"]))
        if steps < 1 or steps > 200000:
            raise EvalError("swarm: شمار گام‌ها بیرون بازه است")
        n = len(pos)
        polarisation = []
        spreads = []

        def metrics(p, v):
            speeds = np.linalg.norm(v, axis=1)
            moving = speeds > 1e-12
            if np.any(moving):
                unit = v[moving] / speeds[moving].reshape(-1, 1)
                pol = float(np.linalg.norm(np.mean(unit, axis=0)))
            else:
                pol = 0.0
            centroid = np.mean(p, axis=0)
            spread = float(np.sqrt(np.mean(
                np.sum((p - centroid) ** 2, axis=1))))
            return pol, centroid, spread

        for _ in range(steps):
            diff = pos[:, None, :] - pos[None, :, :]  # i - j
            dist = np.linalg.norm(diff, axis=2)
            np.fill_diagonal(dist, np.inf)
            near = dist < par["PerceptionRadius"]
            counts = np.sum(near, axis=1)
            accel = np.zeros_like(pos)
            # Alignment: steer toward mean neighbour velocity.
            if weights[1] > 0:
                mean_vel = (near @ vel) / np.maximum(counts, 1) \
                    .reshape(-1, 1)
                accel += weights[1] * np.where(
                    counts.reshape(-1, 1) > 0, mean_vel - vel, 0.0)
            # Cohesion: steer toward mean neighbour position.
            if weights[2] > 0:
                mean_pos = (near @ pos) / np.maximum(counts, 1) \
                    .reshape(-1, 1)
                accel += weights[2] * np.where(
                    counts.reshape(-1, 1) > 0, mean_pos - pos, 0.0)
            # Separation: inverse-square repulsion inside its radius.
            if weights[0] > 0:
                close = dist < par["SeparationRadius"]
                w = np.where(close, 1.0 / np.maximum(dist, 1e-9) ** 2,
                             0.0)
                accel += weights[0] * np.einsum("ij,ijk->ik", w, diff)
            if goal is not None and par["GoalWeight"] > 0:
                to_goal = goal - pos
                d = np.linalg.norm(to_goal, axis=1, keepdims=True)
                accel += par["GoalWeight"] * to_goal \
                    / np.maximum(d, 1e-9)
            for ox, oy, radius in obstacles:
                away = pos - np.array([ox, oy])
                d = np.linalg.norm(away, axis=1)
                influence = radius + par["SeparationRadius"]
                hit = d < influence
                if np.any(hit):
                    strength = (1.0 / np.maximum(d[hit] - radius, 0.05)
                                - 1.0 / par["SeparationRadius"])
                    accel[hit] += (away[hit]
                                   / np.maximum(d[hit], 1e-9)
                                   .reshape(-1, 1)
                                   * np.maximum(strength, 0)
                                   .reshape(-1, 1) * 2.0)
            vel = vel + accel * par["Dt"]
            speeds = np.linalg.norm(vel, axis=1)
            too_fast = speeds > par["MaxSpeed"]
            vel[too_fast] *= (par["MaxSpeed"]
                              / speeds[too_fast]).reshape(-1, 1)
            if par["MinSpeed"] > 0:
                too_slow = (speeds < par["MinSpeed"]) & (speeds > 1e-12)
                vel[too_slow] *= (par["MinSpeed"]
                                  / speeds[too_slow]).reshape(-1, 1)
            pos = pos + vel * par["Dt"]
            pol, _, spread = metrics(pos, vel)
            polarisation.append(pol)
            spreads.append(spread)

        pol, centroid, spread = metrics(pos, vel)
        if n > 1:
            diff = pos[:, None, :] - pos[None, :, :]
            dist = np.linalg.norm(diff, axis=2)
            np.fill_diagonal(dist, np.inf)
            mean_nn = float(np.mean(np.min(dist, axis=1)))
        else:
            mean_nn = math.inf
        fields = ["polarisation", "centroid", "spread",
                  "meanNearestNeighbour", "polarisationHistory",
                  "spreadHistory"]
        row = {"polarisation": num(pol),
               "centroid": centroid.reshape(1, 2),
               "spread": num(spread),
               "meanNearestNeighbour": num(mean_nn),
               "polarisationHistory":
                   np.array(polarisation).reshape(-1, 1),
               "spreadHistory": np.array(spreads).reshape(-1, 1)}
        return multi_out(it, [pos, vel, StructArray(fields, [[row]])])

    return {"swarm": (
        swarm,
        "[pos, vel, info] = swarm(initialPos, initialVel)\n"
        "ازدحام بویدز رینولدز در صفحه: جدایی و هم‌راستایی و چسبندگی "
        "در شعاع ادراک، کشش اختیاری به Goal و دافعه از Obstacles "
        "دایره‌ای [x y r]، با کران سرعت. گزینه‌های Weights و "
        "PerceptionRadius و SeparationRadius و Duration و MaxSpeed "
        "اند و info قطبش (پارامتر نظم، ۱ یعنی هم‌راستایی کامل) و "
        "مرکز جرم و پراکندگی و نزدیک‌ترین همسایه را می‌دهد.\n"
        "مثال: [pos, vel, info] = swarm([0 0; 1 0], [1 0; 1 0])",
        (-1, 3), "رباتیک")}
