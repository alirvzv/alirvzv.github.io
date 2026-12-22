"""Phase 727: formation -- distributed formation control.

[pos, info] = formation(offsets, initialPos) drives double-
integrator agents to hold the desired offsets around a leader
moving at LeaderVelocity, using only neighbour information:
u_i = -k * sum_j a_ij [(p_i-p_j) - (d_i-d_j)] - kd (v_i - vL),
plus a pinning term for agents that know the leader position
(Pinned, default the first agent).  Options: Adjacency (default
complete graph), Gain, Damping, PinGain, LeaderPosition,
LeaderVelocity, InitialVelocity, Duration, Dt.  info: final and
peak formation error, error history, algebraic connectivity of
the communication graph (second Laplacian eigenvalue; zero exactly
when disconnected, in which case an unpinned component provably
never converges -- and the simulation shows it).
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

    def formation(it, a):
        name = "formation"
        if len(a) < 2:
            raise EvalError(
                "formation دو ورودی می‌خواهد: "
                "[pos, info] = formation(offsets, initialPos)")
        offsets = mat(a[0], name, "offsets")
        pos = mat(a[1], name, "initialPos")
        if offsets.ndim != 2 or offsets.shape[1] != 2 \
                or offsets.shape[0] == 0 or offsets.shape[0] > 1000 \
                or pos.shape != offsets.shape:
            raise EvalError(
                "formation: offsets و initialPos ماتریس n×2 "
                "هم‌اندازه اند")
        n = len(offsets)
        opts = opts_of(a, 2, name,
                       ["Adjacency", "Gain", "Damping", "PinGain",
                        "LeaderPosition", "LeaderVelocity",
                        "InitialVelocity", "Pinned", "Duration",
                        "Dt"])
        adjacency = np.ones((n, n)) - np.eye(n)
        if "Adjacency" in opts:
            adjacency = mat(opts["Adjacency"], name, "Adjacency")
            if adjacency.shape != (n, n) \
                    or np.any(adjacency < 0):
                raise EvalError(
                    "formation: Adjacency ماتریس n×n نامنفی است")
            adjacency = np.maximum(adjacency, adjacency.T)
            np.fill_diagonal(adjacency, 0.0)
        par = {"Gain": 3.0, "Damping": 2.2, "PinGain": 8.0,
               "Duration": 10.0, "Dt": 0.002}
        for key in par:
            if key in opts:
                par[key] = float(H["scalar"](opts[key]))
        if par["Gain"] <= 0 or par["Damping"] < 0 \
                or par["PinGain"] < 0 or par["Duration"] <= 0 \
                or par["Dt"] <= 0:
            raise EvalError("formation: پارامترها بیرون بازهٔ مجازند")
        leader_pos = np.zeros(2)
        leader_vel = np.zeros(2)
        for key in ("LeaderPosition", "LeaderVelocity"):
            if key in opts:
                v = mat(opts[key], name, key).ravel()
                if len(v) != 2:
                    raise EvalError(f"formation: {key} بردار [x y] است")
                if key == "LeaderPosition":
                    leader_pos = v
                else:
                    leader_vel = v
        vel = np.tile(leader_vel, (n, 1))
        if "InitialVelocity" in opts:
            vel = mat(opts["InitialVelocity"], name,
                      "InitialVelocity")
            if vel.shape != (n, 2):
                raise EvalError(
                    "formation: InitialVelocity ماتریس n×2 است")
        pinned = np.zeros(n, dtype=bool)
        pinned[0] = True
        if "Pinned" in opts:
            raw = H["as_array"](opts["Pinned"])
            if not isinstance(raw, np.ndarray):
                raise EvalError("formation: Pinned بردار منطقی است")
            pinned = np.asarray(raw).ravel().astype(bool)
            if len(pinned) != n:
                raise EvalError(
                    "formation: Pinned به شمار عامل‌ها درایه دارد")
        steps = int(round(par["Duration"] / par["Dt"]))
        if steps < 1 or steps > 2_000_000:
            raise EvalError("formation: شمار گام‌ها بیرون بازه است")
        laplacian = np.diag(np.sum(adjacency, axis=1)) - adjacency
        eigenvalues = np.sort(np.linalg.eigvalsh(laplacian))
        connectivity = float(eigenvalues[1]) if n > 1 else 0.0
        dt = par["Dt"]
        error_history = []

        def accel(pos, vel, leader):
            rel = (pos[:, None, :] - pos[None, :, :]) \
                - (offsets[:, None, :] - offsets[None, :, :])
            consensus = np.einsum("ij,ijk->ik", adjacency, rel)
            acc = -par["Gain"] * consensus \
                - par["Damping"] * (vel - leader_vel)
            if np.any(pinned):
                acc[pinned] += -par["PinGain"] * (
                    pos[pinned] - (leader + offsets[pinned]))
            return acc

        for k in range(steps):
            leader = leader_pos + leader_vel * (k * dt)
            # RK4 on (pos, vel) with the leader advancing in time.
            def rhs(p, v, t_off):
                return v, accel(p, v, leader_pos
                                + leader_vel * (k * dt + t_off))
            k1p, k1v = rhs(pos, vel, 0.0)
            k2p, k2v = rhs(pos + 0.5 * dt * k1p,
                           vel + 0.5 * dt * k1v, 0.5 * dt)
            k3p, k3v = rhs(pos + 0.5 * dt * k2p,
                           vel + 0.5 * dt * k2v, 0.5 * dt)
            k4p, k4v = rhs(pos + dt * k3p, vel + dt * k3v, dt)
            pos = pos + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
            vel = vel + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            desired = leader_pos + leader_vel * ((k + 1) * dt) \
                + offsets
            error_history.append(float(np.sqrt(np.mean(
                np.sum((pos - desired) ** 2, axis=1)))))
        leader_final = leader_pos + leader_vel * (steps * dt)
        desired = leader_final + offsets
        per_agent = np.linalg.norm(pos - desired, axis=1)
        fields = ["finalError", "maxError", "errorHistory",
                  "algebraicConnectivity", "centroid", "leaderFinal"]
        row = {"finalError": num(error_history[-1]),
               "maxError": num(np.max(per_agent)),
               "errorHistory": np.array(error_history).reshape(-1, 1),
               "algebraicConnectivity": num(connectivity),
               "centroid": np.mean(pos, axis=0).reshape(1, 2),
               "leaderFinal": leader_final.reshape(1, 2)}
        return multi_out(it, [pos, StructArray(fields, [[row]])])

    return {"formation": (
        formation,
        "[pos, info] = formation(offsets, initialPos)\n"
        "کنترل توزیعی آرایش: عامل‌های انتگرال‌گیر دوگانه فقط با "
        "اطلاع همسایه‌ها و قانون توافقی روی خطای نسبی، offsetهای "
        "خواسته را گرد رهبری با سرعت LeaderVelocity نگه می‌دارند و "
        "عامل‌های Pinned مکان رهبر را می‌دانند. گزینه‌های Adjacency "
        "گراف ارتباط و Gain و Damping اند و info خطای آرایش و "
        "اتصال جبری گراف را می‌دهد که در گراف ناهمبند دقیقاً صفر "
        "است.\n"
        "مثال: [pos, info] = formation([0 0; 1 0; 0 1], "
        "[0.5 0.5; 2 0; 0 2])",
        (-1, 2), "رباتیک")}
