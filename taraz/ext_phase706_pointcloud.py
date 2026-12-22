"""Phase 706: point-cloud processing (pointcloud).

Voxel-grid downsampling (centroid of each occupied voxel), statistical
outlier removal from mean k-nearest-neighbour distances, and surface
normals from the smallest eigenvector of each neighbourhood covariance,
oriented toward a viewpoint.  Neighbour searches are exact brute
force in row chunks, so memory stays bounded; the point count is
capped accordingly.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def pointcloud(it, a):
        if len(a) < 1 or len(a) % 2 == 0:
            raise EvalError("pointcloud یک ورودی و گزینه‌های جفت "
                            "نام-مقدار می‌خواهد: [Q, normals, info] = "
                            "pointcloud(P, 'Voxel', 0.1)")
        try:
            P = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("pointcloud: P باید ماتریس عددی باشد") \
                from None
        if P.ndim != 2 or P.shape[1] != 3 or P.shape[0] == 0 \
                or not np.all(np.isfinite(P)):
            raise EvalError("pointcloud: P ماتریس N×3 با ستون‌های "
                            "[x, y, z] و مقادیر متناهی و ناتهی است")
        if P.shape[0] > 50000:
            raise EvalError("pointcloud: شمار نقطه‌ها از سقف 50000 "
                            "بیشتر است")
        opts = H["name_value"]("pointcloud", list(a[1:]),
                               ["Voxel", "Neighbors", "OutlierStd",
                                "Viewpoint"])
        voxel = float(H["scalar"](opts["Voxel"])) \
            if "Voxel" in opts else 0.0
        if not np.isfinite(voxel) or voxel < 0:
            raise EvalError("pointcloud: Voxel نامنفی است (صفر یعنی "
                            "بدون کم‌نمونه‌برداری)")
        k = int(H["scalar"](opts["Neighbors"])) \
            if "Neighbors" in opts else 10
        if k < 3 or k > 200:
            raise EvalError("pointcloud: Neighbors میان 3 و 200 است")
        std_mult = float(H["scalar"](opts["OutlierStd"])) \
            if "OutlierStd" in opts else 2.0
        if np.isnan(std_mult) or std_mult <= 0:
            raise EvalError("pointcloud: OutlierStd مثبت است "
                            "(Inf یعنی بدون حذف پرت)")
        if "Viewpoint" in opts:
            vp = np.asarray(H["as_array"](opts["Viewpoint"]),
                            dtype=float).ravel()
            if vp.size != 3 or not np.all(np.isfinite(vp)):
                raise EvalError("pointcloud: Viewpoint بردار [x, y, z] "
                                "است")
        else:
            vp = P.mean(axis=0) + np.array([0.0, 0.0, 1.0])

        Q = P
        if voxel > 0:
            keys = np.floor(Q / voxel).astype(np.int64)
            _, inv = np.unique(keys, axis=0, return_inverse=True)
            counts = np.bincount(inv).astype(float)
            sums = np.zeros((counts.size, 3))
            np.add.at(sums, inv, Q)
            Q = sums / counts[:, None]
        n = Q.shape[0]
        kk = min(k, n - 1) if n > 1 else 0

        def knn(idx_rows):
            # Exact neighbours of the given rows within Q (chunked).
            out_idx = []
            out_dist = []
            for i in idx_rows:
                d2 = np.einsum("ij,ij->i", Q - Q[i], Q - Q[i])
                d2[i] = np.inf
                part = np.argpartition(d2, kk - 1)[:kk]
                out_idx.append(part)
                out_dist.append(np.sqrt(d2[part]))
            return np.array(out_idx), np.array(out_dist)

        removed = 0
        if kk >= 3 and np.isfinite(std_mult):
            _, dist = knn(range(n))
            mean_d = dist.mean(axis=1)
            thresh = mean_d.mean() + std_mult * mean_d.std()
            keep = mean_d <= thresh
            removed = int((~keep).sum())
            if removed and keep.sum() >= 4:
                Q = Q[keep]
                n = Q.shape[0]
                kk = min(k, n - 1)
            else:
                removed = 0
        normals = np.zeros((n, 3))
        curvature = np.zeros(n)
        if kk >= 3:
            nbr, _ = knn(range(n))
            for i in range(n):
                pts = np.vstack([Q[i], Q[nbr[i]]])
                cov = np.cov(pts.T)
                vals, vecs = np.linalg.eigh(cov)
                nv = vecs[:, 0]
                if np.dot(nv, vp - Q[i]) < 0:
                    nv = -nv
                normals[i] = nv
                total = vals.sum()
                curvature[i] = vals[0] / total if total > 0 else 0.0
        fields = ["centroid", "boundsMin", "boundsMax", "inputCount",
                  "outputCount", "removedOutliers", "curvature"]
        row = {
            "centroid": Q.mean(axis=0).reshape(1, 3),
            "boundsMin": Q.min(axis=0).reshape(1, 3),
            "boundsMax": Q.max(axis=0).reshape(1, 3),
            "inputCount": num(P.shape[0]),
            "outputCount": num(n),
            "removedOutliers": num(removed),
            "curvature": curvature.reshape(-1, 1),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [Q, normals, info])

    return {"pointcloud": (
        pointcloud,
        "[Q, normals, info] = pointcloud(P, 'Voxel', s, 'Neighbors', "
        "k, 'OutlierStd', m, 'Viewpoint', vp)\n"
        "پردازش ابر نقطهٔ N×3: کم‌نمونه‌برداری شبکهٔ وکسل با ضلع s "
        "(مرکز جرم هر وکسل اشغال‌شده)، حذف آماری پرت‌ها از فاصلهٔ "
        "میانگین k همسایهٔ نزدیک (آستانه میانگین + m انحراف معیار؛ "
        "m=Inf یعنی بدون حذف) و نرمال سطح هر نقطه از بردار ویژهٔ "
        "کوچک‌ترین مقدار ویژهٔ کوواریانس همسایگی، رو به Viewpoint. "
        "info مرکز جرم، کران‌ها، شمارها و انحنای هر نقطه را دارد.\n"
        "مثال: [X, Y] = meshgrid(0:0.5:2, 0:0.5:2); "
        "P = [X(:), Y(:), zeros(numel(X),1)]; "
        "[Q, normals] = pointcloud(P, 'Voxel', 1)",
        (-1, 3), "بینایی و صوت")}
