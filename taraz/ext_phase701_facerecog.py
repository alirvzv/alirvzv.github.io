"""Phase 701: eigenface face recognition (facerecog).

Classical Turk-Pentland eigenfaces: the training faces (one flattened
image per row) are centred, projected on the leading principal
components of the face space, and each test face is labelled by its
nearest neighbour in that subspace.  Distances are also reported in
the full pixel space through the reconstruction residual, so a face
that does not belong to the face space at all is visible as a large
residual instead of a confident label.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            m = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"facerecog: {what} باید ماتریس عددی باشد") \
                from None
        if m.ndim != 2 or m.size == 0 or not np.all(np.isfinite(m)):
            raise EvalError(f"facerecog: {what} باید ماتریس عددی متناهی "
                            "و ناتهی باشد")
        return m

    def facerecog(it, a):
        if len(a) < 3 or len(a) % 2 == 0:
            raise EvalError("facerecog سه ورودی و گزینه‌های جفت "
                            "نام-مقدار می‌خواهد: [lab, dist, info] = "
                            "facerecog(trainX, labels, testX, "
                            "'Components', 10)")
        X = mat(a[0], "trainX")
        labels = mat(a[1], "labels").ravel()
        T = mat(a[2], "testX")
        opts = H["name_value"]("facerecog", list(a[3:]),
                               ["Components", "Whiten"])
        n, d = X.shape
        if labels.size != n:
            raise EvalError("facerecog: شمار برچسب‌ها باید با شمار "
                            "ردیف‌های trainX برابر باشد")
        if T.shape[1] != d:
            raise EvalError("facerecog: testX باید همان شمار ستون "
                            "trainX را داشته باشد")
        if n < 2:
            raise EvalError("facerecog: دست‌کم دو چهرهٔ آموزشی لازم است")
        if n > 5000 or d > 200000 or T.shape[0] > 5000:
            raise EvalError("facerecog: اندازهٔ داده از سقف پشتیبانی "
                            "(5000 نمونه، 200000 ویژگی) بزرگ‌تر است")
        k = int(H["scalar"](opts["Components"])) \
            if "Components" in opts else min(n - 1, d, 50)
        if k < 1 or k > min(n - 1, d):
            raise EvalError("facerecog: Components میان 1 و "
                            "min(n-1, d) است")
        whiten = bool(H["scalar"](opts["Whiten"])) \
            if "Whiten" in opts else False

        mean = X.mean(axis=0)
        Xc = X - mean
        # Economy SVD of the centred training set: rows of Vt are the
        # eigenfaces, s^2/(n-1) the eigenvalues of the covariance.
        try:
            _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        except np.linalg.LinAlgError:
            raise EvalError("facerecog: تجزیهٔ SVD همگرا نشد") from None
        eig = s ** 2 / (n - 1)
        total = float(eig.sum())
        basis = Vt[:k]                       # k x d eigenfaces
        scale = 1.0 / np.sqrt(np.maximum(eig[:k], 1e-300)) \
            if whiten else np.ones(k)
        W = (Xc @ basis.T) * scale           # training projections
        Tc = T - mean
        Wt = (Tc @ basis.T) * scale
        # Squared distances test x train, chunked to bound memory.
        dist2 = np.empty((T.shape[0], n))
        for i in range(T.shape[0]):
            diff = W - Wt[i]
            dist2[i] = np.einsum("ij,ij->i", diff, diff)
        nearest = np.argmin(dist2, axis=1)
        lab = labels[nearest].reshape(-1, 1)
        dist = np.sqrt(np.maximum(dist2[np.arange(T.shape[0]),
                                        nearest], 0.0)).reshape(-1, 1)
        # Reconstruction residual: distance from the face space.
        recon = (Tc @ basis.T) @ basis
        resid = np.sqrt(np.einsum("ij,ij->i", Tc - recon,
                                  Tc - recon)).reshape(-1, 1)
        explained = float(eig[:k].sum() / total) if total > 0 else 0.0
        classes = np.unique(labels)
        fields = ["meanFace", "eigenfaces", "eigenvalues",
                  "explainedVariance", "residual", "classes",
                  "components", "trainCount"]
        row = {
            "meanFace": mean.reshape(1, -1),
            "eigenfaces": basis,
            "eigenvalues": eig[:k].reshape(1, -1),
            "explainedVariance": num(explained),
            "residual": resid,
            "classes": classes.reshape(1, -1),
            "components": num(k),
            "trainCount": num(n),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [lab, dist, info])

    return {"facerecog": (
        facerecog,
        "[lab, dist, info] = facerecog(trainX, labels, testX, "
        "'Components', k, 'Whiten', 0)\n"
        "شناسایی چهره با چهره‌های ویژه (Eigenfaces): هر ردیف trainX یک "
        "تصویر تخت‌شده است؛ داده میانگین‌زدایی و بر k مؤلفهٔ اصلی فضای "
        "چهره تصویر می‌شود و برچسب هر ردیف testX از نزدیک‌ترین همسایه "
        "در آن زیرفضا می‌آید. info میانگین چهره، چهره‌های ویژه، "
        "مقادیر ویژه، سهم واریانس توضیح‌داده‌شده و ماندهٔ بازسازی هر "
        "آزمون (فاصله از فضای چهره) را دارد.\n"
        "مثال: X = [1 0 0 0; 0.9 0.1 0 0; 0 0 1 0; 0 0.1 0.9 0]; "
        "[lab, dist] = facerecog(X, [1;1;2;2], [0.95 0.05 0 0])",
        (-1, 3), "بینایی و صوت")}
