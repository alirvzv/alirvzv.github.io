"""Phase 602: histogram2 -- histogram bins plus kernel density.

One vector: 1-D histogram with Freedman-Diaconis / Scott / Sturges /
sqrt bin rules (or explicit Bins / BinWidth / Range), counts, density
and cumulative probability, and a Gaussian KDE on a grid (Silverman
bandwidth unless overridden).  Two vectors: 2-D histogram counts and
density with both edge sets.  Non-finite samples are dropped and
counted; samples outside an explicit Range are reported, not binned.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Bins", "BinWidth", "Method", "Range", "Bandwidth",
            "GridPoints"]

    def vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"histogram2: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"histogram2: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"histogram2: {what} بردار ناتهی است")
        return a.ravel()

    def bin_count(x, opts):
        n = x.size
        if "Bins" in opts:
            k = int(H["scalar"](opts["Bins"]))
            if k < 1 or k > 10000:
                raise EvalError("histogram2: Bins میان 1 و 10000 است")
            return k
        if "BinWidth" in opts:
            w = float(H["scalar"](opts["BinWidth"]))
            if w <= 0:
                raise EvalError("histogram2: BinWidth مثبت است")
            return max(1, int(np.ceil((x.max() - x.min()) / w)))
        method = H["text_of"](opts["Method"]).strip().lower() \
            if "Method" in opts and H["text_of"](opts["Method"]) else "fd"
        if method not in ("fd", "scott", "sturges", "sqrt"):
            raise EvalError("histogram2: Method یکی از 'fd' و 'scott' و "
                            "'sturges' و 'sqrt' است")
        span = float(x.max() - x.min())
        if span == 0:
            return 1
        if method == "sturges":
            return int(np.ceil(np.log2(n)) + 1)
        if method == "sqrt":
            return int(np.ceil(np.sqrt(n)))
        if method == "scott":
            h = 3.5 * x.std(ddof=1) * n ** (-1 / 3) if n > 1 else span
        else:  # Freedman-Diaconis
            iqr = np.percentile(x, 75) - np.percentile(x, 25)
            h = 2 * iqr * n ** (-1 / 3) if iqr > 0 else 0.0
            if h <= 0:
                h = 3.5 * x.std(ddof=1) * n ** (-1 / 3) if n > 1 else span
        if h <= 0 or not np.isfinite(h):
            return int(np.ceil(np.sqrt(n)))
        return int(min(10000, max(1, np.ceil(span / h))))

    def edges_for(x, opts):
        k = bin_count(x, opts)
        if "Range" in opts:
            r = vec(opts["Range"], "Range")
            if r.size != 2 or r[1] <= r[0]:
                raise EvalError("histogram2: Range برابر [lo hi] با hi>lo است")
            lo, hi = float(r[0]), float(r[1])
        else:
            lo, hi = float(x.min()), float(x.max())
            if lo == hi:
                lo, hi = lo - 0.5, hi + 0.5
        return np.linspace(lo, hi, k + 1)

    def histogram2(it, a):
        if len(a) < 1:
            raise EvalError("histogram2: [counts, info] = histogram2(x)")
        # Split positionals from name-value pairs: a second vector is
        # positional only when the next argument is not an option name
        # followed by a value at an even position.  Simpler contract:
        # options start at the first text argument.
        pos = []
        i = 0
        while i < len(a) and H["text_of"](a[i]) is None:
            pos.append(a[i])
            i += 1
        if len(pos) not in (1, 2):
            raise EvalError("histogram2: یک بردار (یک‌بعدی) یا دو بردار "
                            "(دوبعدی) می‌خواهد")
        opts = H["name_value"]("histogram2", list(a[i:]), OPTS)
        num = lambda v: np.array([[float(v)]])

        if len(pos) == 2:
            x, y = vec(pos[0], "x"), vec(pos[1], "y")
            if x.size != y.size:
                raise EvalError("histogram2: x و y هم‌طول‌اند")
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 2:
                raise EvalError("histogram2: دست‌کم دو نمونهٔ متناهی لازم است")
            x, y = x[ok], y[ok]
            ex = edges_for(x, opts)
            ey = edges_for(y, opts)
            counts, _, _ = np.histogram2d(x, y, bins=[ex, ey])
            area = np.diff(ex)[:, None] * np.diff(ey)[None, :]
            dens = counts / (counts.sum() * area) if counts.sum() else counts
            fields = ["mode", "n", "nDropped", "xEdges", "yEdges",
                      "xCenters", "yCenters", "density", "binWidthX",
                      "binWidthY"]
            info = H["StructArray"](fields, [[{
                "mode": "2d", "n": num(x.size),
                "nDropped": num((~ok).sum()),
                "xEdges": ex.reshape(1, -1), "yEdges": ey.reshape(1, -1),
                "xCenters": (0.5 * (ex[:-1] + ex[1:])).reshape(1, -1),
                "yCenters": (0.5 * (ey[:-1] + ey[1:])).reshape(1, -1),
                "density": dens,
                "binWidthX": num(np.diff(ex)[0]),
                "binWidthY": num(np.diff(ey)[0]),
            }]])
            return H["multi_out"](it, [counts, info])

        x_all = vec(pos[0], "x")
        ok = np.isfinite(x_all)
        if ok.sum() < 2:
            raise EvalError("histogram2: دست‌کم دو نمونهٔ متناهی لازم است")
        x = x_all[ok]
        edges = edges_for(x, opts)
        counts, _ = np.histogram(x, bins=edges)
        width = float(np.diff(edges)[0])
        n_in = int(counts.sum())
        density = counts / (n_in * width) if n_in else counts.astype(float)
        cum = np.cumsum(counts) / n_in if n_in else np.zeros_like(density)
        centers = 0.5 * (edges[:-1] + edges[1:])

        if "Bandwidth" in opts:
            bw = float(H["scalar"](opts["Bandwidth"]))
            if bw <= 0:
                raise EvalError("histogram2: Bandwidth مثبت است")
        else:
            sd = x.std(ddof=1)
            iqr = np.percentile(x, 75) - np.percentile(x, 25)
            scale = min(sd, iqr / 1.349) if iqr > 0 else sd
            bw = 0.9 * scale * x.size ** (-0.2) if scale > 0 else width
            if bw <= 0:
                bw = width
        grid_n = int(H["scalar"](opts["GridPoints"])) \
            if "GridPoints" in opts else 200
        if grid_n < 10 or grid_n > 5000:
            raise EvalError("histogram2: GridPoints میان 10 و 5000 است")
        grid = np.linspace(edges[0] - 3 * bw, edges[-1] + 3 * bw, grid_n)
        # Gaussian KDE in chunks to bound memory.
        kde = np.zeros(grid_n)
        for s in range(0, x.size, 2000):
            chunk = x[s:s + 2000]
            z = (grid[:, None] - chunk[None, :]) / bw
            kde += np.exp(-0.5 * z ** 2).sum(axis=1)
        kde /= x.size * bw * np.sqrt(2 * np.pi)

        fields = ["mode", "n", "nDropped", "nBelow", "nAbove", "edges",
                  "centers", "density", "cumProb", "binWidth", "bandwidth",
                  "kdeGrid", "kdeDensity", "mean", "std", "median"]
        info = H["StructArray"](fields, [[{
            "mode": "1d", "n": num(x.size), "nDropped": num((~ok).sum()),
            "nBelow": num(np.sum(x < edges[0])),
            "nAbove": num(np.sum(x > edges[-1])),
            "edges": edges.reshape(1, -1),
            "centers": centers.reshape(1, -1),
            "density": density.reshape(1, -1),
            "cumProb": cum.reshape(1, -1),
            "binWidth": num(width), "bandwidth": num(bw),
            "kdeGrid": grid.reshape(1, -1),
            "kdeDensity": kde.reshape(1, -1),
            "mean": num(x.mean()), "std": num(x.std(ddof=1)),
            "median": num(np.median(x)),
        }]])
        return H["multi_out"](it, [counts.reshape(1, -1).astype(float), info])

    return {"histogram2": (
        histogram2,
        "[counts, info] = histogram2(x, 'Method', 'fd')\n"
        "هیستوگرام و چگالی: با یک بردار، شمارش بازه‌ها با قاعدهٔ "
        "Freedman-Diaconis یا Scott یا Sturges یا sqrt (یا Bins و "
        "BinWidth و Range صریح)، چگالی و احتمال تجمعی هر بازه و منحنی "
        "چگالی کرنل گاوسی (پهنای باند Silverman) در info؛ با دو بردار "
        "x و y هیستوگرام دوبعدی و چگالی آن برمی‌گردد.\n"
        "مثال: [counts, info] = histogram2([1 2 2 3 3 3 4 5], 'Bins', 4)",
        (-1, 2), CAT)}
