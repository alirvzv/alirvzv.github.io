"""Phase 633: word embeddings (word2vec).

Skip-gram with negative sampling (Mikolov et al. 2013), trained from
scratch with numpy: dynamic window, frequent-word subsampling
(t = 1e-3), unigram^0.75 noise distribution, linear learning-rate
decay, fixed seed by default so runs are reproducible.  Training
returns a model struct (words, vectors); the same builtin answers
queries on a trained model: 'similar' lists nearest neighbours by
cosine, 'similarity' scores a pair, 'analogy' solves a - b + c.
"""
import math
import re
from collections import Counter

_WORD = re.compile(r"[^\W\d_]+(?:['’\-‌][^\W\d_]+)*", re.UNICODE)
_MAX_TOKENS = 500000
_MAX_VOCAB = 20000


def _tokens(text):
    return [w.lower().replace("ي", "ی").replace("ك", "ک")
            for w in _WORD.findall(text)]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def sentences_of(v):
        if isinstance(v, CellArray):
            items = v.flat_column_major()
        elif isinstance(v, H["StringArray"]):
            items = v.flat_column_major()
        else:
            t = H["text_of"](v)
            if t is None:
                raise EvalError("word2vec: پیکره باید cellstr جمله‌ها "
                                "یا یک متن باشد")
            items = re.split(r"[.!?؟…\n]+", t)
        sents = []
        for item in items:
            t = H["text_of"](item)
            if t is None:
                raise EvalError("word2vec: هر جمله باید رشتهٔ متنی باشد")
            toks = _tokens(t)
            if toks:
                sents.append(toks)
        if not sents:
            raise EvalError("word2vec: پیکره هیچ واژه‌ای ندارد")
        return sents

    def opt_int(opts, name, default, lo, hi):
        if name not in opts:
            return default
        try:
            v = int(H["scalar"](opts[name]))
        except EvalError:
            raise EvalError(f"word2vec: {name} عدد صحیح است") from None
        if not lo <= v <= hi:
            raise EvalError(f"word2vec: {name} میان {lo} و {hi} است")
        return v

    def train(a):
        sents = sentences_of(a[0])
        opts = H["name_value"]("word2vec", a[1:],
                               ["Dim", "Window", "Epochs", "MinCount",
                                "Negative", "Seed", "LearningRate"])
        dim = opt_int(opts, "Dim", 50, 2, 300)
        window = opt_int(opts, "Window", 5, 1, 15)
        epochs = opt_int(opts, "Epochs", 30, 1, 500)
        min_count = opt_int(opts, "MinCount", 1, 1, 1000)
        negative = opt_int(opts, "Negative", 5, 1, 25)
        seed = opt_int(opts, "Seed", 42, 0, 2 ** 31 - 1)
        lr0 = 0.025
        if "LearningRate" in opts:
            try:
                lr0 = float(H["scalar"](opts["LearningRate"]))
            except EvalError:
                raise EvalError("word2vec: LearningRate عدد است") from None
            if not 0 < lr0 <= 1:
                raise EvalError("word2vec: LearningRate میان 0 و 1 است")

        counts = Counter(t for s in sents for t in s)
        total = sum(counts.values())
        if total > _MAX_TOKENS:
            raise EvalError("word2vec: پیکره بیش از 500000 توکن است")
        vocab = [w for w, c in counts.most_common()
                 if c >= min_count][:_MAX_VOCAB]
        if len(vocab) < 3:
            raise EvalError("word2vec: واژگان دست‌کم سه واژه می‌خواهد؛ "
                            "MinCount را کم کنید")
        index = {w: i for i, w in enumerate(vocab)}
        encoded = [[index[t] for t in s if t in index] for s in sents]
        encoded = [s for s in encoded if len(s) >= 2]
        if not encoded:
            raise EvalError("word2vec: هیچ جملهٔ دوواژه‌ای نماند")

        rng = np.random.default_rng(seed)
        V = len(vocab)
        W = (rng.random((V, dim)) - 0.5) / dim
        C = np.zeros((V, dim))
        freq = np.array([counts[w] for w in vocab], dtype=float)
        noise_p = freq ** 0.75
        noise_p /= noise_p.sum()
        # Frequent-word subsampling keep-probability (Mikolov).
        keep_p = np.minimum(1.0, np.sqrt(1e-3 / (freq / total)))
        pairs_per_epoch = sum(len(s) * 2 * window for s in encoded)
        step, total_steps = 0, max(1, pairs_per_epoch * epochs)
        losses = []
        for _ in range(epochs):
            epoch_loss, epoch_pairs = 0.0, 0
            for sent in encoded:
                kept = [i for i in sent if rng.random() < keep_p[i]]
                for pos, center in enumerate(kept):
                    span = int(rng.integers(1, window + 1))
                    for q in range(max(0, pos - span),
                                   min(len(kept), pos + span + 1)):
                        if q == pos:
                            continue
                        target = kept[q]
                        lr = max(lr0 * 0.0001,
                                 lr0 * (1 - step / total_steps))
                        step += 1
                        negs = rng.choice(V, size=negative, p=noise_p)
                        grad = np.zeros(dim)
                        for label, idx in [(1, target)] + \
                                [(0, int(n)) for n in negs
                                 if n != target]:
                            score = float(np.dot(W[center], C[idx]))
                            sig = 1.0 / (1.0 + math.exp(
                                -max(-30.0, min(30.0, score))))
                            g = (label - sig) * lr
                            grad += g * C[idx]
                            C[idx] += g * W[center]
                            epoch_loss += -(math.log(sig + 1e-12)
                                            if label else
                                            math.log(1 - sig + 1e-12))
                            epoch_pairs += 1
                        W[center] += grad
            losses.append(epoch_loss / max(1, epoch_pairs))
        fields = ["words", "vectors", "dim", "vocabSize", "counts"]
        row = {"words": CellArray([vocab]), "vectors": W,
               "dim": num(dim), "vocabSize": num(V),
               "counts": np.array([[float(counts[w]) for w in vocab]])}
        model = StructArray(fields, [[row]])
        info_fields = ["epochs", "finalLoss", "lossHistory",
                       "tokenCount", "sentenceCount"]
        info = StructArray(info_fields, [[{
            "epochs": num(epochs),
            "finalLoss": num(losses[-1]),
            "lossHistory": np.array([losses]),
            "tokenCount": num(total),
            "sentenceCount": num(len(encoded)),
        }]])
        return model, CellArray([vocab]), info

    def model_parts(v):
        if not isinstance(v, StructArray) or v.size != 1:
            return None
        d = v.data[0][0]
        if "words" not in d or "vectors" not in d:
            return None
        words_cell = d["words"]
        if not isinstance(words_cell, CellArray):
            return None
        words = [H["text_of"](w)
                 for w in words_cell.flat_column_major()]
        vecs = np.asarray(d["vectors"], dtype=float)
        if vecs.ndim != 2 or vecs.shape[0] != len(words):
            return None
        return words, vecs

    def query(a):
        parts = model_parts(a[0])
        if parts is None:
            raise EvalError("word2vec: مدل باید ساختار خروجی آموزش "
                            "word2vec باشد")
        words, vecs = parts
        index = {w: i for i, w in enumerate(words)}
        mode = H["text_of"](a[1]) if len(a) >= 2 else None
        if mode is None or mode.strip().lower() not in (
                "similar", "similarity", "analogy"):
            raise EvalError("word2vec: پرس‌وجو یکی از 'similar' و "
                            "'similarity' و 'analogy' است")
        mode = mode.strip().lower()
        norms = np.linalg.norm(vecs, axis=1)
        norms[norms == 0] = 1.0
        unit = vecs / norms[:, None]

        def vec_of(v):
            t = H["text_of"](v)
            if t is None or t.lower() not in index:
                raise EvalError(f"word2vec: واژهٔ '{t}' در واژگان "
                                "مدل نیست")
            return index[t.lower()]

        if mode == "similarity":
            if len(a) != 4:
                raise EvalError("word2vec: similarity دو واژه می‌خواهد")
            i, j = vec_of(a[2]), vec_of(a[3])
            return [num(float(unit[i] @ unit[j]))]
        if mode == "similar":
            if len(a) not in (3, 4):
                raise EvalError("word2vec: similar یک واژه و شمار "
                                "اختیاری می‌خواهد")
            i = vec_of(a[2])
            k = 5
            if len(a) == 4:
                try:
                    k = int(H["scalar"](a[3]))
                except EvalError:
                    raise EvalError("word2vec: شمار همسایه عدد صحیح "
                                    "است") from None
                if k < 1:
                    raise EvalError("word2vec: شمار همسایه دست‌کم 1 است")
            sims = unit @ unit[i]
            sims[i] = -np.inf
            order = np.argsort(-sims)[:min(k, len(words) - 1)]
            return [CellArray([[words[j] for j in order]]),
                    np.array([[float(sims[j]) for j in order]])]
        # analogy: a - b + c
        if len(a) != 5:
            raise EvalError("word2vec: analogy سه واژه می‌خواهد: "
                            "word2vec(model, 'analogy', 'king', 'man', "
                            "'woman')")
        ia, ib, ic = vec_of(a[2]), vec_of(a[3]), vec_of(a[4])
        target = unit[ia] - unit[ib] + unit[ic]
        n = np.linalg.norm(target)
        if n == 0:
            raise EvalError("word2vec: بردار قیاس صفر شد")
        sims = unit @ (target / n)
        for i in (ia, ib, ic):
            sims[i] = -np.inf
        order = np.argsort(-sims)[:5]
        return [CellArray([[words[j] for j in order]]),
                np.array([[float(sims[j]) for j in order]])]

    def word2vec(it, a):
        if not a:
            raise EvalError("word2vec ورودی می‌خواهد: [model, vocab, "
                            "info] = word2vec(corpus, 'Dim', 50)")
        if isinstance(a[0], StructArray):
            return multi_out(it, query(a))
        if len(a) % 2 == 0:
            raise EvalError("word2vec: گزینه‌ها جفت نام-مقدارند")
        return multi_out(it, list(train(a)))

    return {"word2vec": (
        word2vec,
        "[model, vocab, info] = word2vec(corpus, 'Dim', 50, 'Epochs', 30)\n"
        "جاسازی واژه با skip-gram و نمونه‌گیری منفی (Mikolov) روی "
        "پیکرهٔ cellstr جمله‌ها یا یک متن؛ پنجرهٔ پویا، زیرنمونه‌گیری "
        "واژه‌های پرتکرار و بذر ثابت برای تکرارپذیری. مدل آموزش‌دیده "
        "پرس‌وجو هم می‌پذیرد: word2vec(model,'similar','king',5)، "
        "'similarity' برای شباهت کسینوسی دو واژه و 'analogy' برای "
        "قیاس a-b+c.\n"
        "مثال: [model, vocab] = word2vec({'king rules the land', "
        "'queen rules the land', 'man walks home', 'woman walks home'}, "
        "'Dim', 10, 'Epochs', 20)",
        (-1, 3), "متن و رشته")}
