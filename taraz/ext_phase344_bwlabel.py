"""Phase 344: binary-image connected components and region props.

bwlabel labels the connected foreground components of a binary
image (4- or 8-connectivity, two-pass union-find), bwconncomp
returns the same as pixel index lists, and regionprops measures
each labelled region: area, centroid, bounding box, perimeter,
extent, equivalent diameter, major/minor axis lengths and
orientation from second central moments, eccentricity and solidity
(area over convex-hull area of the pixel centres' hull expanded by
the pixel square -- computed on pixel corners).

[L, num] = bwlabel(BW, conn)
CC = bwconncomp(BW, conn)
stats = regionprops(L)   |   regionprops(BW)
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def binary(name, v):
        if H["text_of"](v) is not None:
            raise EvalError(f"{name}: تصویر باید ماتریس عددی باشد، نه رشته")
        try:
            arr = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: تصویر باید ماتریس عددی باشد") from None
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0:
            raise EvalError(f"{name}: تصویر دوبعدی ناتهی می‌خواهد")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"{name}: تصویر باید حقیقی باشد")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: تصویر باید متناهی باشد")
        return arr != 0

    def conn_of(name, a, idx):
        if len(a) <= idx:
            return 8
        x = float(H["scalar"](a[idx]))
        if x not in (4, 8):
            raise EvalError(f"{name}: اتصال یکی از 4 و 8 است")
        return int(x)

    def label_image(BW, conn):
        h, w = BW.shape
        L = np.zeros((h, w), dtype=int)
        parent = [0]

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[max(rx, ry)] = min(rx, ry)

        # First pass: provisional labels from already-scanned
        # neighbours (left, up, and diagonals for 8-connectivity).
        for r in range(h):
            for c in range(w):
                if not BW[r, c]:
                    continue
                neigh = []
                if c > 0 and L[r, c - 1]:
                    neigh.append(L[r, c - 1])
                if r > 0 and L[r - 1, c]:
                    neigh.append(L[r - 1, c])
                if conn == 8 and r > 0:
                    if c > 0 and L[r - 1, c - 1]:
                        neigh.append(L[r - 1, c - 1])
                    if c + 1 < w and L[r - 1, c + 1]:
                        neigh.append(L[r - 1, c + 1])
                if not neigh:
                    parent.append(len(parent))
                    L[r, c] = len(parent) - 1
                else:
                    L[r, c] = min(neigh)
                    for x in neigh:
                        union(x, neigh[0])
        # Second pass: resolve roots, renumber in scan order.
        remap = {}
        num = 0
        for r in range(h):
            for c in range(w):
                if L[r, c]:
                    root = find(L[r, c])
                    if root not in remap:
                        num += 1
                        remap[root] = num
                    L[r, c] = remap[root]
        return L, num

    def bwlabel(it, a):
        if len(a) not in (1, 2):
            raise EvalError("bwlabel یک یا دو ورودی می‌خواهد: "
                            "[L, num] = bwlabel(BW, 8)")
        BW = binary("bwlabel", a[0])
        conn = conn_of("bwlabel", a, 1)
        L, num = label_image(BW, conn)
        return multi_out(it, [L.astype(float),
                              np.array([[float(num)]])])

    def bwconncomp(it, a):
        if len(a) not in (1, 2):
            raise EvalError("bwconncomp یک یا دو ورودی می‌خواهد: "
                            "CC = bwconncomp(BW, 8)")
        BW = binary("bwconncomp", a[0])
        conn = conn_of("bwconncomp", a, 1)
        L, num = label_image(BW, conn)
        h, w = BW.shape
        cells = []
        for lab in range(1, num + 1):
            rows, cols = np.where(L == lab)
            # MATLAB linear indices, column-major, 1-based.
            idx = (cols * h + rows + 1).astype(float)
            cells.append([idx.reshape(-1, 1)])
        numf = lambda x: np.array([[float(x)]])
        return multi_out(it, [StructArray(
            ["Connectivity", "ImageSize", "NumObjects", "PixelIdxList"],
            [[{"Connectivity": numf(conn),
               "ImageSize": np.array([[h, w]], dtype=float),
               "NumObjects": numf(num),
               "PixelIdxList": CellArray(cells)}]])])

    def regionprops(it, a):
        if len(a) not in (1, 2):
            raise EvalError("regionprops یک یا دو ورودی می‌خواهد: "
                            "stats = regionprops(L)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("regionprops: ورودی باید ماتریس برچسب باشد")
        arr = np.asarray(H["as_array"](a[0]), dtype=float)
        if arr.ndim != 2 or arr.size == 0 or not np.all(np.isfinite(arr)):
            raise EvalError("regionprops: ماتریس برچسب دوبعدی متناهی "
                            "می‌خواهد")
        if np.any(arr < 0) or np.any(arr != np.round(arr)):
            raise EvalError("regionprops: برچسب‌ها صحیح نامنفی‌اند "
                            "(0 یعنی پس‌زمینه)")
        L = arr.astype(int)
        labels = sorted(set(L.ravel().tolist()) - {0})
        fields = ["Area", "Centroid", "BoundingBox", "Perimeter",
                  "Extent", "EquivDiameter", "MajorAxisLength",
                  "MinorAxisLength", "Orientation", "Eccentricity",
                  "Solidity", "PixelIdxList"]
        rows = []
        h_img, w_img = L.shape
        for lab in labels:
            rows_idx, cols_idx = np.where(L == lab)
            area = len(rows_idx)
            # Pixel-centre coordinates, MATLAB style: x = column,
            # y = row (1-based centres).
            x = cols_idx.astype(float) + 1
            y = rows_idx.astype(float) + 1
            cx, cy = x.mean(), y.mean()
            r0, r1 = rows_idx.min(), rows_idx.max()
            c0, c1 = cols_idx.min(), cols_idx.max()
            # BoundingBox MATLAB: [x y width height] of the corner
            # half a pixel before the first centre.
            bbox = np.array([[c0 + 0.5, r0 + 0.5,
                              c1 - c0 + 1, r1 - r0 + 1]], dtype=float)
            # Perimeter: count exposed 4-neighbour sides.
            mask = (L == lab)
            padded = np.pad(mask, 1)
            per = int(np.sum(padded[1:-1, 1:-1] & ~padded[:-2, 1:-1])
                      + np.sum(padded[1:-1, 1:-1] & ~padded[2:, 1:-1])
                      + np.sum(padded[1:-1, 1:-1] & ~padded[1:-1, :-2])
                      + np.sum(padded[1:-1, 1:-1] & ~padded[1:-1, 2:]))
            extent = area / ((r1 - r0 + 1) * (c1 - c0 + 1))
            equiv_d = math.sqrt(4 * area / math.pi)
            # Second central moments -> equivalent ellipse.
            dx, dy = x - cx, y - cy
            mu20 = float(np.mean(dx ** 2)) + 1 / 12
            mu02 = float(np.mean(dy ** 2)) + 1 / 12
            mu11 = float(np.mean(dx * dy))
            common = math.sqrt(max(0.0, (mu20 - mu02) ** 2
                                   + 4 * mu11 ** 2))
            lam1 = (mu20 + mu02 + common) / 2
            lam2 = max(0.0, (mu20 + mu02 - common) / 2)
            major = 4 * math.sqrt(lam1)
            minor = 4 * math.sqrt(lam2)
            # Orientation: angle of major axis from +x axis, degrees,
            # in image coordinates (y down), MATLAB range (-90, 90].
            if common == 0:
                orient = 0.0
            else:
                orient = -0.5 * math.degrees(
                    math.atan2(2 * mu11, mu20 - mu02))
                # The formula above gives the minor-axis angle in
                # y-down coordinates for some quadrants; normalise
                # by checking the eigenvector of the larger value.
                theta = math.radians(orient)
                var_along = (mu20 * math.cos(theta) ** 2
                             - 2 * mu11 * math.sin(theta)
                             * math.cos(theta)
                             + mu02 * math.sin(theta) ** 2)
                if var_along < lam1 - 1e-12:
                    orient += 90
                if orient > 90:
                    orient -= 180
                elif orient <= -90:
                    orient += 180
            ecc = math.sqrt(max(0.0, 1 - lam2 / lam1)) if lam1 > 0 else 0.0
            # Solidity: area / convex area.  Convex area from the
            # hull of pixel corners (each pixel is a unit square).
            corners = set()
            for r, c in zip(rows_idx.tolist(), cols_idx.tolist()):
                for dr in (0, 1):
                    for dc in (0, 1):
                        corners.add((c + dc, r + dr))
            pts = np.array(sorted(corners), dtype=float)
            if len(pts) >= 3:
                from scipy.spatial import ConvexHull, QhullError
                try:
                    hull_area = ConvexHull(pts).volume
                except QhullError:
                    hull_area = float(area)
            else:
                hull_area = float(area)
            solidity = area / hull_area if hull_area > 0 else 1.0
            idx = (cols_idx * h_img + rows_idx + 1).astype(float)
            numf = lambda v: np.array([[float(v)]])
            rows.append({
                "Area": numf(area),
                "Centroid": np.array([[cx, cy]]),
                "BoundingBox": bbox,
                "Perimeter": numf(per),
                "Extent": numf(extent),
                "EquivDiameter": numf(equiv_d),
                "MajorAxisLength": numf(major),
                "MinorAxisLength": numf(minor),
                "Orientation": numf(orient),
                "Eccentricity": numf(ecc),
                "Solidity": numf(min(1.0, solidity)),
                "PixelIdxList": idx.reshape(-1, 1),
            })
        if not rows:
            rows = [{f: np.empty((0, 0)) for f in fields}]
            return StructArray(fields, [rows])
        return StructArray(fields, [rows])

    cat = "پردازش تصویر"
    return {
        "bwlabel": (
            bwlabel,
            "[L, num] = bwlabel(BW, conn)\n"
            "برچسب‌گذاری مؤلفه‌های همبند پیش‌زمینهٔ تصویر دودویی BW با "
            "اتصال 8 (پیش‌فرض) یا 4؛ L ماتریس برچسب‌ها به ترتیب پویش و "
            "num شمار مؤلفه‌هاست و پس‌زمینه صفر است.\n"
            "مثال: [L, num] = bwlabel([1 0 1; 0 1 0; 1 0 1], 4)",
            (-1, 2), cat),
        "bwconncomp": (
            bwconncomp,
            "CC = bwconncomp(BW, conn)\n"
            "مؤلفه‌های همبند تصویر دودویی به صورت ساختار: Connectivity و "
            "ImageSize و NumObjects و PixelIdxList که سلول i اندیس‌های "
            "خطی ستون‌محور 1-مبنای پیکسل‌های مؤلفهٔ i است.\n"
            "مثال: CC = bwconncomp([1 0; 0 1], 8)",
            (-1, 1), cat),
        "regionprops": (
            regionprops,
            "stats = regionprops(L)\n"
            "ویژگی‌های هر ناحیهٔ برچسب‌خورده در L: Area و Centroid و "
            "BoundingBox و Perimeter و Extent و EquivDiameter و طول "
            "محورهای بزرگ و کوچک بیضی معادل و Orientation و "
            "Eccentricity و Solidity و PixelIdxList؛ stats(k) ناحیهٔ k "
            "است.\n"
            "مثال: stats = regionprops([1 1 0; 1 1 0; 0 0 2])",
            (-1, 1), cat),
    }
