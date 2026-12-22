"""Phase 637: extractive summarization (summarizer).

TextRank (Mihalcea & Tarau 2004): sentences are graph nodes, edge
weights are cosine similarity over stopword-filtered word counts,
and PageRank (damping 0.85) scores centrality.  Selection then runs
Maximal Marginal Relevance so near-duplicate sentences do not fill
the summary: score = lambda * rank - (1 - lambda) * max similarity
to already-chosen sentences.  Output sentences keep original order.
"""
import math
import re
from collections import Counter

_WORD = re.compile(r"[^\W\d_]+(?:['’\-‌][^\W\d_]+)*", re.UNICODE)
_SENT_END = re.compile(r"[.!?؟…]+[\"'»”’)\]]*")
_STOP = set("the a an and or but if then else of at by for with about "
            "into through after over between out against during "
            "without before under around among is are was were be "
            "been being have has had do does did will would shall "
            "should can could may might must i you he she it we they "
            "this that these those as to in on from not no so than "
            "too very just".split()) | set(
            "و در به از که این را با است برای آن یک خود تا شود شد "
            "می‌شود نمی‌شود بر یا اما اگر چون نیز هم چه هر بود باشد "
            "دارد دارند کرد کرده شود".split())
_MAX_SENT = 2000


def _sentences(text):
    out, start = [], 0
    for m in _SENT_END.finditer(text):
        if (m.group(0).startswith(".") and m.start() > 0
                and text[m.start() - 1].isdigit()
                and m.end() < len(text) and text[m.end()].isdigit()):
            continue
        piece = text[start:m.end()].strip()
        if piece:
            out.append(piece)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def summarizer(it, a):
        if len(a) < 1 or len(a) % 2 == 0:
            raise EvalError("summarizer متن و گزینه‌های نام-مقدار "
                            "می‌خواهد: [summary, idx, scores] = "
                            "summarizer(text, 'Sentences', 3)")
        text = H["text_of"](a[0])
        if text is None:
            raise EvalError("summarizer: ورودی باید رشتهٔ متنی باشد")
        opts = H["name_value"]("summarizer", a[1:],
                               ["Sentences", "Ratio", "Lambda"])
        want, ratio, lam = None, None, 0.7
        if "Sentences" in opts:
            try:
                want = int(H["scalar"](opts["Sentences"]))
            except EvalError:
                raise EvalError("summarizer: Sentences عدد صحیح "
                                "است") from None
            if want < 1:
                raise EvalError("summarizer: Sentences دست‌کم 1 است")
        if "Ratio" in opts:
            try:
                ratio = float(H["scalar"](opts["Ratio"]))
            except EvalError:
                raise EvalError("summarizer: Ratio عدد است") from None
            if not 0 < ratio <= 1:
                raise EvalError("summarizer: Ratio میان 0 و 1 است")
        if "Lambda" in opts:
            try:
                lam = float(H["scalar"](opts["Lambda"]))
            except EvalError:
                raise EvalError("summarizer: Lambda عدد است") from None
            if not 0 <= lam <= 1:
                raise EvalError("summarizer: Lambda میان 0 و 1 است")
        if want is not None and ratio is not None:
            raise EvalError("summarizer: Sentences و Ratio با هم "
                            "نمی‌آیند")
        sents = _sentences(text)
        if not sents:
            raise EvalError("summarizer: متن هیچ جمله‌ای ندارد")
        if len(sents) > _MAX_SENT:
            raise EvalError("summarizer: بیش از 2000 جمله پذیرفته نیست")
        n = len(sents)
        if want is None:
            want = (max(1, math.ceil(ratio * n)) if ratio is not None
                    else min(3, n))
        want = min(want, n)

        bags = []
        for s in sents:
            words = [w.lower().replace("ي", "ی").replace("ك", "ک")
                     for w in _WORD.findall(s)]
            bags.append(Counter(w for w in words if w not in _STOP))
        vocab = sorted({w for b in bags for w in b})
        index = {w: j for j, w in enumerate(vocab)}
        X = np.zeros((n, len(vocab)))
        for i, bag in enumerate(bags):
            for w, c in bag.items():
                X[i, index[w]] = c
        norms = np.linalg.norm(X, axis=1)
        norms[norms == 0] = 1.0
        unit = X / norms[:, None]
        sim = unit @ unit.T
        np.fill_diagonal(sim, 0.0)
        # PageRank on the similarity graph (dangling rows uniform).
        row_sum = sim.sum(axis=1, keepdims=True)
        trans = np.where(row_sum > 0, sim / np.maximum(row_sum, 1e-300),
                         1.0 / n)
        rank = np.full(n, 1.0 / n)
        for _ in range(200):
            new = 0.15 / n + 0.85 * (trans.T @ rank)
            if np.abs(new - rank).sum() < 1e-10:
                rank = new
                break
            rank = new
        # MMR selection over normalized rank.
        rank_n = rank / rank.max() if rank.max() > 0 else rank
        chosen = []
        while len(chosen) < want:
            best_i, best_v = None, -np.inf
            for i in range(n):
                if i in chosen:
                    continue
                redundancy = max((sim[i, j] for j in chosen),
                                 default=0.0)
                v = lam * rank_n[i] - (1 - lam) * redundancy
                if v > best_v:
                    best_i, best_v = i, v
            chosen.append(best_i)
        chosen_sorted = sorted(chosen)
        summary = " ".join(sents[i] for i in chosen_sorted)
        info = StructArray(
            ["sentenceCount", "selectedCount", "compression"],
            [[{"sentenceCount": num(n), "selectedCount": num(want),
               "compression": num(want / n)}]])
        return multi_out(it, [summary,
                              np.array([[float(i + 1)
                                         for i in chosen_sorted]]),
                              rank.reshape(1, -1), info])

    return {"summarizer": (
        summarizer,
        "[summary, idx, scores, info] = summarizer(text, 'Sentences', 3)\n"
        "خلاصه‌سازی استخراجی TextRank: جمله‌ها گره‌های گراف شباهت "
        "کسینوسی‌اند و PageRank مرکزیت هر جمله را می‌سنجد؛ گزینش با "
        "MMR (گزینهٔ Lambda) از تکرار جمله‌های هم‌معنا می‌کاهد و "
        "ترتیب اصلی جمله‌ها حفظ می‌شود. به‌جای Sentences می‌توان "
        "Ratio داد؛ idx اندیس یک‌مبنای جمله‌های برگزیده است.\n"
        "مثال: [summary, idx] = summarizer('Cats sleep all day. Dogs "
        "bark at night. Cats and dogs are common pets. Stocks fell "
        "today.', 'Sentences', 2)",
        (-1, 4), "متن و رشته")}
