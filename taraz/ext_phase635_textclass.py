"""Phase 635: Naive Bayes text classification (textclass).

Multinomial or Bernoulli Naive Bayes over word counts with Laplace
(add-alpha) smoothing and log-space scoring, so long documents do
not underflow.  Training: textclass(docs, labels) with cellstr docs
and cellstr/numeric labels.  Prediction reuses the same builtin on
the model struct and returns the winning label plus the full
posterior row aligned with model.classes.  Training info reports
resubstitution accuracy and the confusion matrix.
"""
import math
import re
from collections import Counter

_WORD = re.compile(r"[^\W\d_]+(?:['’\-‌][^\W\d_]+)*", re.UNICODE)
_MAX_DOCS = 50000


def _tokens(doc):
    return [w.lower().replace("ي", "ی").replace("ك", "ک")
            for w in _WORD.findall(doc)]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def texts_of(v, what):
        if isinstance(v, CellArray):
            items = v.flat_column_major()
        elif isinstance(v, H["StringArray"]):
            items = v.flat_column_major()
        else:
            raise EvalError(f"textclass: {what} باید cellstr باشد")
        out = []
        for item in items:
            t = H["text_of"](item)
            if t is None:
                raise EvalError(f"textclass: هر عضو {what} رشته است")
            out.append(t)
        return out

    def labels_of(v, n):
        if isinstance(v, (CellArray, H["StringArray"])):
            labels = texts_of(v, "برچسب‌ها")
            numeric = False
        else:
            arr = np.asarray(H["as_array"](v), dtype=float)
            labels = [float(x) for x in arr.ravel(order="F")]
            numeric = True
        if len(labels) != n:
            raise EvalError("textclass: شمار برچسب‌ها با شمار سندها "
                            "برابر نیست")
        return labels, numeric

    def train(a):
        docs = texts_of(a[0], "سندها")
        if not docs or len(docs) > _MAX_DOCS:
            raise EvalError("textclass: شمار سندها میان 1 و 50000 است")
        labels, numeric = labels_of(a[1], len(docs))
        classes = sorted(set(labels), key=lambda x: (str(type(x)), x))
        if len(classes) < 2:
            raise EvalError("textclass: دست‌کم دو کلاس لازم است")
        opts = H["name_value"]("textclass", a[2:],
                               ["Alpha", "Method", "MinDF"])
        alpha = 1.0
        if "Alpha" in opts:
            try:
                alpha = float(H["scalar"](opts["Alpha"]))
            except EvalError:
                raise EvalError("textclass: Alpha عدد است") from None
            if alpha <= 0:
                raise EvalError("textclass: Alpha مثبت است")
        method = "multinomial"
        if "Method" in opts:
            m = H["text_of"](opts["Method"])
            if m is None or m.strip().lower() not in (
                    "multinomial", "bernoulli"):
                raise EvalError("textclass: Method یکی از "
                                "'multinomial' و 'bernoulli' است")
            method = m.strip().lower()
        min_df = 1
        if "MinDF" in opts:
            try:
                min_df = int(H["scalar"](opts["MinDF"]))
            except EvalError:
                raise EvalError("textclass: MinDF عدد صحیح است") from None
            if min_df < 1:
                raise EvalError("textclass: MinDF دست‌کم 1 است")

        doc_tokens = [_tokens(d) for d in docs]
        df = Counter()
        for toks in doc_tokens:
            df.update(set(toks))
        vocab = sorted(t for t, c in df.items() if c >= min_df)
        if not vocab:
            raise EvalError("textclass: واژگان خالی شد؛ MinDF را کم کنید")
        index = {t: j for j, t in enumerate(vocab)}
        K, V = len(classes), len(vocab)
        class_idx = {c: i for i, c in enumerate(classes)}
        counts = np.zeros((K, V))
        doc_counts = np.zeros(K)
        for toks, lab in zip(doc_tokens, labels):
            k = class_idx[lab]
            doc_counts[k] += 1
            seen = set(toks) if method == "bernoulli" else toks
            for t in seen:
                j = index.get(t)
                if j is not None:
                    counts[k, j] += 1
        if method == "multinomial":
            log_prob = np.log((counts + alpha) /
                              (counts.sum(axis=1, keepdims=True)
                               + alpha * V))
        else:
            p = (counts + alpha) / (doc_counts[:, None] + 2 * alpha)
            log_prob = np.log(p)
            log_absent = np.log(1 - p)
        log_prior = np.log(doc_counts / doc_counts.sum())

        def posterior(toks):
            vec = np.zeros(V)
            seen = set(toks) if method == "bernoulli" else toks
            for t in seen:
                j = index.get(t)
                if j is not None:
                    vec[j] += 1
            if method == "multinomial":
                scores = log_prior + log_prob @ vec
            else:
                present = (vec > 0).astype(float)
                scores = (log_prior + log_prob @ present
                          + log_absent @ (1 - present))
            scores = scores - scores.max()
            post = np.exp(scores)
            return post / post.sum()

        confusion = np.zeros((K, K))
        for toks, lab in zip(doc_tokens, labels):
            pred = int(np.argmax(posterior(toks)))
            confusion[class_idx[lab], pred] += 1
        accuracy = float(np.trace(confusion) / confusion.sum())

        fields = ["classes", "vocab", "logProb", "logPrior", "method",
                  "alpha", "numericLabels"]
        row = {
            "classes": (np.array([classes], dtype=float) if numeric
                        else CellArray([classes])),
            "vocab": CellArray([vocab]),
            "logProb": log_prob,
            "logPrior": log_prior.reshape(1, -1),
            "method": method,
            "alpha": num(alpha),
            "numericLabels": H["logical_scalar"](numeric),
        }
        if method == "bernoulli":
            fields.append("logAbsent")
            row["logAbsent"] = log_absent
        model = StructArray(fields, [[row]])
        info = StructArray(
            ["accuracy", "confusion", "classCounts", "vocabSize"],
            [[{"accuracy": num(accuracy), "confusion": confusion,
               "classCounts": doc_counts.reshape(1, -1),
               "vocabSize": num(V)}]])
        return model, info

    def predict(a):
        model = a[0]
        if not isinstance(model, StructArray) or model.size != 1:
            raise EvalError("textclass: مدل باید ساختار خروجی آموزش "
                            "textclass باشد")
        d = model.data[0][0]
        for f in ("classes", "vocab", "logProb", "logPrior", "method"):
            if f not in d:
                raise EvalError("textclass: مدل ناقص است؛ با textclass "
                                "آموزشش دهید")
        if len(a) != 2:
            raise EvalError("textclass: پیش‌بینی یک سند می‌خواهد: "
                            "[label, probs] = textclass(model, doc)")
        doc = H["text_of"](a[1])
        if doc is None:
            raise EvalError("textclass: سند پیش‌بینی رشتهٔ متنی است")
        vocab = [H["text_of"](w)
                 for w in d["vocab"].flat_column_major()]
        index = {t: j for j, t in enumerate(vocab)}
        log_prob = np.asarray(d["logProb"], dtype=float)
        log_prior = np.asarray(d["logPrior"], dtype=float).ravel()
        method = d["method"]
        toks = _tokens(doc)
        vec = np.zeros(len(vocab))
        seen = set(toks) if method == "bernoulli" else toks
        known = 0
        for t in seen:
            j = index.get(t)
            if j is not None:
                vec[j] += 1
                known += 1
        if method == "bernoulli":
            present = (vec > 0).astype(float)
            scores = (log_prior + log_prob @ present
                      + np.asarray(d["logAbsent"], dtype=float)
                      @ (1 - present))
        else:
            scores = log_prior + log_prob @ vec
        scores = scores - scores.max()
        post = np.exp(scores)
        post /= post.sum()
        best = int(np.argmax(post))
        classes = d["classes"]
        if isinstance(classes, CellArray):
            label = classes.flat_column_major()[best]
        else:
            label = num(np.asarray(classes, dtype=float).ravel()[best])
        info = StructArray(["knownWords", "totalWords"],
                           [[{"knownWords": num(known),
                              "totalWords": num(len(toks))}]])
        return label, post.reshape(1, -1), info

    def textclass(it, a):
        if not a:
            raise EvalError("textclass ورودی می‌خواهد: [model, info] = "
                            "textclass(docs, labels)")
        if isinstance(a[0], StructArray):
            return multi_out(it, list(predict(a)))
        if len(a) < 2 or len(a) % 2:
            raise EvalError("textclass سندها، برچسب‌ها و گزینه‌های "
                            "نام-مقدار می‌خواهد")
        return multi_out(it, list(train(a)))

    return {"textclass": (
        textclass,
        "[model, info] = textclass(docs, labels, 'Method', 'bernoulli')\n"
        "طبقه‌بندی متن با بیز ساده (چندجمله‌ای یا برنولی) و هموارسازی "
        "لاپلاس؛ info دقت بازجایگذاری و ماتریس درهم‌ریختگی را دارد. "
        "پیش‌بینی با همان تابع روی مدل: [label, probs, info] = "
        "textclass(model, doc) که probs پسین هر کلاس به ترتیب "
        "model.classes است.\n"
        "مثال: [model, info] = textclass({'cat dog pet', 'stock bond "
        "market', 'dog puppy pet', 'bond trade market'}, {'animal', "
        "'finance', 'animal', 'finance'})",
        (-1, 3), "متن و رشته")}
