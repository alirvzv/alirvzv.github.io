"""Phase 233: series-parallel block reliability + Birnbaum importance."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"relblock: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"relblock: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"relblock: {what} باید ماتریس ناتهی باشد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"relblock: {what} نباید NaN یا Inf داشته باشد")
        return a

    def relblock(it, a):
        if len(a) != 2:
            raise EvalError(
                "relblock دو ورودی می‌خواهد: relblock(p, groups)")
        p_mat = _mat(a[0], "p (قابلیت اطمینان هر جزء)")
        if min(p_mat.shape) != 1:
            raise EvalError("relblock: p باید بردار باشد")
        p = p_mat.ravel()
        if np.any((p < 0) | (p > 1)):
            raise EvalError(
                "relblock: قابلیت اطمینان هر جزء میان 0 و 1 است")
        groups = _mat(a[1], "groups (ساختار سری-موازی)")
        if np.any(groups != np.round(groups)) or np.any(groups < 0) \
                or np.any(groups > p.size):
            raise EvalError(
                "relblock: groups شمارهٔ جزءها (1 تا شمار جزءها) و "
                "0 برای جای خالی است")
        used = groups[groups > 0].astype(int)
        if used.size == 0:
            raise EvalError("relblock: groups هیچ جزئی ندارد")
        if np.unique(used).size != used.size:
            raise EvalError(
                "relblock: هر جزء حداکثر یک بار در ساختار می‌آید؛ "
                "جزء تکراری اهمیت بیرنباوم تحلیلی را می‌شکند")
        stage_rel = []
        for row in groups:
            members = row[row > 0].astype(int) - 1
            if members.size == 0:
                raise EvalError(
                    "relblock: هر سطر groups (یک مرحلهٔ سری) دست‌کم "
                    "یک جزء می‌خواهد")
            stage_rel.append(1.0 - float(np.prod(1.0 - p[members])))
        stage_rel = np.array(stage_rel)
        reliability = float(np.prod(stage_rel))
        # Birnbaum importance I_i = dR/dp_i, exact for this structure:
        # product of the other stages' reliabilities times the chance
        # that every parallel partner in the same stage has failed.
        birnbaum = np.zeros(p.size)
        for s, row in enumerate(groups):
            members = row[row > 0].astype(int) - 1
            others = float(np.prod(np.delete(stage_rel, s))) \
                if stage_rel.size > 1 else 1.0
            for idx in members:
                partners = members[members != idx]
                birnbaum[idx] = others * float(
                    np.prod(1.0 - p[partners])) if partners.size \
                    else others
        criticality = birnbaum * p / reliability if reliability > 0 \
            else np.zeros_like(p)
        table = np.column_stack([
            np.arange(1, p.size + 1, dtype=float), p, birnbaum,
            criticality])
        fields = ["reliability", "unreliability", "stageReliability",
                  "mostImportant", "numComponents", "numStages"]
        summary = H["StructArray"](fields, [[{
            "reliability": np.array([[reliability]]),
            "unreliability": np.array([[1.0 - reliability]]),
            "stageReliability": stage_rel.reshape(1, -1),
            "mostImportant": np.array(
                [[float(np.argmax(birnbaum) + 1)]]),
            "numComponents": np.array([[float(p.size)]]),
            "numStages": np.array([[float(groups.shape[0])]]),
        }]])
        return H["multi_out"](it, [
            np.array([[reliability]]), birnbaum.reshape(1, -1),
            table, summary])

    help_text = (
        "[R, importance, table, summary] = relblock(p, groups)\n"
        "قابلیت اطمینان بلوک سری-موازی: p قابلیت اطمینان هر جزء و هر "
        "سطر groups یک مرحلهٔ سری است که جزءهایش موازی‌اند (0 جای خالی)؛ "
        "سامانه وقتی کار می‌کند که در هر مرحله دست‌کم یک جزء سالم باشد. "
        "R قابلیت اطمینان سامانه، importance اهمیت بیرنباوم dR/dp هر جزء "
        "به ترتیب ورودی و table ستون‌های [جزء، p، بیرنباوم، اهمیت بحرانی "
        "I*p/R] را دارد؛ جزء بیرون از ساختار اهمیت صفر می‌گیرد.\n"
        "مثال: [R, imp] = relblock([0.9 0.8 0.95], [1 2; 3 0])")
    return {"relblock": (relblock, help_text, (2, 4),
                         "جعبه‌ابزار مهندسی صنایع")}
