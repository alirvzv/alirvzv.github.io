"""Phase 632: TF-IDF document vectorization (tfidf).

sklearn-compatible weighting: tf is the raw term count (or
1 + log(count) with 'Sublinear'), idf = ln((1 + N) / (1 + df)) + 1,
and every document row is L2-normalized (zero rows stay zero).
Options: 'MinDF' drops terms in fewer documents, 'MaxFeatures' keeps
the highest-df terms, 'StopWords' removes a cellstr list, 'NGram' 2
adds adjacent word bigrams to the vocabulary.  Vocabulary order is
alphabetical, so results are deterministic.
"""
import math
import re
from collections import Counter

_WORD = re.compile(r"[^\W\d_]+(?:['’\-‌][^\W\d_]+)*", re.UNICODE)
_MAX_DOCS = 20000
_MAX_TERMS = 200000


def _terms(doc, ngram, stop):
    words = [w.lower().replace("ي", "ی").replace("ك", "ک")
             for w in _WORD.findall(doc)]
    words = [w for w in words if w not in stop]
    terms = list(words)
    if ngram == 2:
        terms += [words[i] + " " + words[i + 1]
                  for i in range(len(words) - 1)]
    return terms


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def docs_of(v):
        if isinstance(v, CellArray):
            items = v.flat_column_major()
        elif isinstance(v, H["StringArray"]):
            items = v.flat_column_major()
        else:
            t = H["text_of"](v)
            if t is None:
                raise EvalError("tfidf: سندها باید cellstr یا آرایهٔ "
                                "string باشند، مانند {'cat dog', 'dog'}")
            items = [t]
        docs = []
        for item in items:
            t = H["text_of"](item)
            if t is None:
                raise EvalError("tfidf: هر سند باید رشتهٔ متنی باشد")
            docs.append(t)
        if not docs:
            raise EvalError("tfidf: فهرست سندها خالی است")
        if len(docs) > _MAX_DOCS:
            raise EvalError("tfidf: بیش از 20000 سند پذیرفته نیست")
        return docs

    def tfidf(it, a):
        if len(a) < 1 or len(a) % 2 == 0:
            raise EvalError("tfidf سندها و گزینه‌های نام-مقدار "
                            "می‌خواهد: [X, vocab, info] = tfidf(docs, "
                            "'Sublinear', true)")
        docs = docs_of(a[0])
        opts = H["name_value"]("tfidf", a[1:],
                               ["Sublinear", "MinDF", "MaxFeatures",
                                "StopWords", "NGram"])
        sublinear = False
        if "Sublinear" in opts:
            try:
                sublinear = bool(H["scalar"](opts["Sublinear"]))
            except EvalError:
                raise EvalError("tfidf: Sublinear منطقی است") from None
        min_df = 1
        if "MinDF" in opts:
            try:
                min_df = int(H["scalar"](opts["MinDF"]))
            except EvalError:
                raise EvalError("tfidf: MinDF عدد صحیح است") from None
            if min_df < 1:
                raise EvalError("tfidf: MinDF دست‌کم 1 است")
        max_feat = None
        if "MaxFeatures" in opts:
            try:
                max_feat = int(H["scalar"](opts["MaxFeatures"]))
            except EvalError:
                raise EvalError("tfidf: MaxFeatures عدد صحیح است") from None
            if max_feat < 1:
                raise EvalError("tfidf: MaxFeatures دست‌کم 1 است")
        ngram = 1
        if "NGram" in opts:
            try:
                ngram = int(H["scalar"](opts["NGram"]))
            except EvalError:
                raise EvalError("tfidf: NGram عدد صحیح است") from None
            if ngram not in (1, 2):
                raise EvalError("tfidf: NGram یکی از 1 و 2 است")
        stop = set()
        if "StopWords" in opts:
            sw = opts["StopWords"]
            if isinstance(sw, CellArray):
                items = sw.flat_column_major()
            elif isinstance(sw, H["StringArray"]):
                items = sw.flat_column_major()
            else:
                raise EvalError("tfidf: StopWords باید cellstr باشد")
            for item in items:
                t = H["text_of"](item)
                if t is None:
                    raise EvalError("tfidf: هر واژهٔ توقف رشته است")
                stop.add(t.lower())

        doc_terms = [_terms(d, ngram, stop) for d in docs]
        df = Counter()
        for terms in doc_terms:
            df.update(set(terms))
        vocab = [t for t, c in df.items() if c >= min_df]
        if not vocab:
            raise EvalError("tfidf: هیچ واژه‌ای پس از پالایش نماند؛ "
                            "MinDF یا StopWords را کم کنید")
        if max_feat is not None and len(vocab) > max_feat:
            vocab.sort(key=lambda t: (-df[t], t))
            vocab = vocab[:max_feat]
        if len(vocab) > _MAX_TERMS:
            raise EvalError("tfidf: واژگان بیش از 200000 اصطلاح شد؛ "
                            "MinDF یا MaxFeatures بدهید")
        vocab.sort()
        index = {t: j for j, t in enumerate(vocab)}
        n_docs = len(docs)
        idf = np.array([math.log((1 + n_docs) / (1 + df[t])) + 1.0
                        for t in vocab])
        X = np.zeros((n_docs, len(vocab)))
        for i, terms in enumerate(doc_terms):
            for term, c in Counter(terms).items():
                j = index.get(term)
                if j is not None:
                    X[i, j] = (1.0 + math.log(c)) if sublinear else c
            X[i] *= idf
            norm = np.linalg.norm(X[i])
            if norm > 0:
                X[i] /= norm
        fields = ["docCount", "vocabSize", "idf", "df", "docLengths",
                  "sparsity"]
        row = {
            "docCount": num(n_docs),
            "vocabSize": num(len(vocab)),
            "idf": idf.reshape(1, -1),
            "df": np.array([[float(df[t]) for t in vocab]]),
            "docLengths": np.array([[float(len(t))]
                                     for t in doc_terms]),
            "sparsity": num(float(np.mean(X == 0))),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [X, CellArray([vocab]), info])

    return {"tfidf": (
        tfidf,
        "[X, vocab, info] = tfidf(docs, 'Sublinear', true, 'MinDF', 2)\n"
        "بردارسازی TF-IDF سندها (cellstr) با وزن‌دهی sklearn: "
        "idf = ln((1+N)/(1+df)) + 1 و نرمال‌سازی L2 هر سطر؛ هر سطر X "
        "یک سند و هر ستون یک اصطلاح از vocab است. گزینه‌ها: Sublinear "
        "(tf لگاریتمی)، MinDF، MaxFeatures، StopWords و NGram با 2 "
        "برای دوواژه‌ای‌ها. info بردار idf و df و طول سندها را دارد.\n"
        "مثال: [X, vocab] = tfidf({'cat dog cat', 'dog bird'})",
        (-1, 3), "متن و رشته")}
