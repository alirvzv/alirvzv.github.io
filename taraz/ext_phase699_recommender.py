"""Phase 699: recommender -- user/item collaborative filtering.

[pred, info] = recommender(R, 'Method', 'user'|'item', ...
    'TopN', k, 'Neighbors', m)
R is the user x item rating matrix; 0 or NaN marks a missing rating.
Mean-centred cosine similarity over co-rated entries (shrunk by the
co-rating count) drives a neighbourhood prediction: for 'user' each
missing rating is the user's mean plus the similarity-weighted
deviations of the m nearest users who rated the item; 'item' is the
transpose analogue.  Items nobody can predict fall back to the item
mean, then the global mean.  pred keeps observed ratings and fills
the rest; info.topItems / info.topScores give each user's k best
unrated items and info.similarity the similarity matrix.
Deterministic, no randomness.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def recommender(it, a):
        if not a:
            raise EvalError("recommender ماتریس امتیاز می‌خواهد: "
                            "[pred, info] = recommender(R)")
        R = np.asarray(H["as_array"](a[0]), dtype=float)
        if R.ndim != 2 or R.size == 0 or np.any(np.isinf(R)):
            raise EvalError("recommender: R ماتریس امتیاز است "
                            "(0 یا NaN یعنی گمشده)")
        users, items = R.shape
        opts = H["name_value"]("recommender", a[1:], [
            "Method", "TopN", "Neighbors"])
        method = H["text_of"](opts["Method"]).lower() \
            if "Method" in opts else "user"
        if method not in ("user", "item"):
            raise EvalError("recommender: Method یا user یا item است")
        top_n = int(float(H["scalar"](opts["TopN"]))) \
            if "TopN" in opts else 3
        neighbors = int(float(H["scalar"](opts["Neighbors"]))) \
            if "Neighbors" in opts else 10
        if top_n < 1 or neighbors < 1:
            raise EvalError("recommender: TopN و Neighbors مثبت‌اند")

        observed = ~np.isnan(R) & (R != 0)
        if not observed.any():
            raise EvalError("recommender: هیچ امتیازی در R نیست")
        global_mean = R[observed].mean()
        # Work on M (entities x features): users for 'user', items
        # for 'item'; predictions are transposed back at the end.
        M = R if method == "user" else R.T
        obs = observed if method == "user" else observed.T
        ent, feat = M.shape
        counts = obs.sum(1)
        means = np.where(counts > 0,
                         np.where(obs, M, 0).sum(1)
                         / np.maximum(counts, 1), global_mean)
        centred = np.where(obs, M - means[:, None], 0.0)
        sim = np.zeros((ent, ent))
        for i in range(ent):
            for j in range(ent):
                if i == j:
                    sim[i, j] = 1.0
                    continue
                both = obs[i] & obs[j]
                if both.sum() < 2:
                    continue
                u, v = centred[i, both], centred[j, both]
                denom = np.linalg.norm(u) * np.linalg.norm(v)
                if denom == 0:
                    continue
                # Shrinkage: trust grows with co-rated count.
                sim[i, j] = (u @ v / denom) \
                    * both.sum() / (both.sum() + 2.0)
        item_means = np.where(
            obs.sum(0) > 0,
            np.where(obs, M, 0).sum(0) / np.maximum(obs.sum(0), 1),
            global_mean)
        pred_m = np.where(obs, M, 0.0)
        for i in range(ent):
            order = np.argsort(-np.abs(sim[i]))
            for f in range(feat):
                if obs[i, f]:
                    continue
                num_s, den_s, used = 0.0, 0.0, 0
                for j in order:
                    if j == i or not obs[j, f] or sim[i, j] == 0:
                        continue
                    num_s += sim[i, j] * (M[j, f] - means[j])
                    den_s += abs(sim[i, j])
                    used += 1
                    if used >= neighbors:
                        break
                pred_m[i, f] = means[i] + num_s / den_s \
                    if den_s > 0 else item_means[f]
        pred = pred_m if method == "user" else pred_m.T
        # Top-N unrated items per user from the filled matrix.
        k = min(top_n, items)
        top_items = np.zeros((users, k))
        top_scores = np.zeros((users, k))
        for u in range(users):
            cand = np.where(~observed[u])[0]
            cand = cand[np.argsort(-pred[u, cand])]
            take = cand[:k]
            top_items[u, :len(take)] = take + 1
            top_scores[u, :len(take)] = pred[u, take]
        fields = ["topItems", "topScores", "similarity", "method",
                  "globalMean", "density"]
        row = {"topItems": top_items, "topScores": top_scores,
               "similarity": sim, "method": method,
               "globalMean": num(global_mean),
               "density": num(observed.mean())}
        info = StructArray(fields, [[row]])
        return multi_out(it, [pred, info])

    return {"recommender": (
        recommender,
        "[pred, info] = recommender(R, 'Method', 'user', 'TopN', 3)\n"
        "توصیه‌گر پالایش مشارکتی: R ماتریس امتیاز کاربر×قلم است و 0 "
        "یا NaN گمشده. شباهت کسینوسی میانگین‌مرکز روی امتیازهای مشترک "
        "(با انقباض به شمار مشترک) همسایگی را می‌سازد؛ امتیاز گمشده "
        "میانگین کاربر به‌علاوهٔ انحراف وزن‌دار همسایه‌هاست و روش "
        "'item' قرینهٔ آن است. پیش‌بینی‌ناپذیرها به میانگین قلم "
        "می‌افتند. info.topItems بهترین اقلام ندیدهٔ هر کاربر است.\n"
        "مثال: R = [5 4 0; 5 4 1; 1 2 5]; [pred, info] = "
        "recommender(R)",
        (-1, 2), "یادگیری ماشین")}
