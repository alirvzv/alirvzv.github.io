"""Phase 636: Latent Dirichlet Allocation (topicmodel).

Collapsed Gibbs sampling (Griffiths & Steyvers) for LDA with
symmetric Dirichlet priors alpha (document-topic) and beta
(topic-word).  Deterministic under a fixed seed.  Returns the model
struct (vocab, top words per topic), theta (document-topic rows) and
phi (topic-word rows); both are proper distributions.  Perplexity of
the training corpus is reported in the model.
"""
import math
import re
from collections import Counter

_WORD = re.compile(r"[^\W\d_]+(?:['’\-‌][^\W\d_]+)*", re.UNICODE)
_MAX_DOCS = 5000
_MAX_TOKENS = 500000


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

    def topicmodel(it, a):
        if len(a) < 2 or len(a) % 2:
            raise EvalError("topicmodel سندها و شمار موضوع و گزینه‌های "
                            "نام-مقدار می‌خواهد: [model, theta, phi] = "
                            "topicmodel(docs, 3)")
        v = a[0]
        if isinstance(v, CellArray):
            items = v.flat_column_major()
        elif isinstance(v, H["StringArray"]):
            items = v.flat_column_major()
        else:
            raise EvalError("topicmodel: سندها باید cellstr باشند")
        docs = []
        for item in items:
            t = H["text_of"](item)
            if t is None:
                raise EvalError("topicmodel: هر سند رشتهٔ متنی است")
            docs.append(t)
        if not 2 <= len(docs) <= _MAX_DOCS:
            raise EvalError("topicmodel: دست‌کم دو سند لازم است")
        try:
            K = int(H["scalar"](a[1]))
        except EvalError:
            raise EvalError("topicmodel: شمار موضوع عدد صحیح است") from None
        if not 1 <= K <= 100:
            raise EvalError("topicmodel: شمار موضوع میان 1 و 100 است")
        opts = H["name_value"]("topicmodel", a[2:],
                               ["Alpha", "Beta", "Iterations", "Seed",
                                "TopWords", "MinDF"])
        alpha, beta = 0.1, 0.01
        for name in ("Alpha", "Beta"):
            if name in opts:
                try:
                    val = float(H["scalar"](opts[name]))
                except EvalError:
                    raise EvalError(f"topicmodel: {name} عدد است") from None
                if val <= 0:
                    raise EvalError(f"topicmodel: {name} مثبت است")
                if name == "Alpha":
                    alpha = val
                else:
                    beta = val
        iterations, seed, top_n, min_df = 200, 42, 10, 1
        for name, lo, hi in (("Iterations", 1, 5000),
                             ("Seed", 0, 2 ** 31 - 1),
                             ("TopWords", 1, 50), ("MinDF", 1, 1000)):
            if name in opts:
                try:
                    val = int(H["scalar"](opts[name]))
                except EvalError:
                    raise EvalError(f"topicmodel: {name} عدد صحیح "
                                    "است") from None
                if not lo <= val <= hi:
                    raise EvalError(f"topicmodel: {name} میان {lo} و "
                                    f"{hi} است")
                if name == "Iterations":
                    iterations = val
                elif name == "Seed":
                    seed = val
                elif name == "TopWords":
                    top_n = val
                else:
                    min_df = val

        doc_tokens = [_tokens(d) for d in docs]
        total = sum(len(t) for t in doc_tokens)
        if total > _MAX_TOKENS:
            raise EvalError("topicmodel: پیکره بیش از 500000 توکن است")
        df = Counter()
        for toks in doc_tokens:
            df.update(set(toks))
        vocab = sorted(t for t, c in df.items() if c >= min_df)
        if len(vocab) < K:
            raise EvalError("topicmodel: واژگان از شمار موضوع کمتر است")
        index = {t: j for j, t in enumerate(vocab)}
        encoded = [[index[t] for t in toks if t in index]
                   for toks in doc_tokens]
        if any(not e for e in encoded):
            raise EvalError("topicmodel: سندی بی‌واژه ماند؛ MinDF را "
                            "کم کنید")
        D, V = len(encoded), len(vocab)
        rng = np.random.default_rng(seed)
        n_dk = np.zeros((D, K))
        n_kw = np.zeros((K, V))
        n_k = np.zeros(K)
        z = []
        for d, toks in enumerate(encoded):
            assign = rng.integers(0, K, size=len(toks))
            z.append(assign)
            for w, k in zip(toks, assign):
                n_dk[d, k] += 1
                n_kw[k, w] += 1
                n_k[k] += 1
        for _ in range(iterations):
            for d, toks in enumerate(encoded):
                for i, w in enumerate(toks):
                    k = z[d][i]
                    n_dk[d, k] -= 1
                    n_kw[k, w] -= 1
                    n_k[k] -= 1
                    p = ((n_dk[d] + alpha) * (n_kw[:, w] + beta)
                         / (n_k + V * beta))
                    p /= p.sum()
                    k = int(rng.choice(K, p=p))
                    z[d][i] = k
                    n_dk[d, k] += 1
                    n_kw[k, w] += 1
                    n_k[k] += 1
        theta = (n_dk + alpha) / (n_dk.sum(axis=1, keepdims=True)
                                  + K * alpha)
        phi = (n_kw + beta) / (n_k[:, None] + V * beta)
        # Training perplexity under the fitted theta/phi.
        loglik, ntok = 0.0, 0
        for d, toks in enumerate(encoded):
            pw = theta[d] @ phi[:, toks]
            loglik += float(np.log(np.maximum(pw, 1e-300)).sum())
            ntok += len(toks)
        perplexity = math.exp(-loglik / ntok)
        top = []
        for k in range(K):
            order = np.argsort(-phi[k])[:min(top_n, V)]
            top.append([vocab[j] for j in order])
        fields = ["vocab", "topWords", "numTopics", "perplexity",
                  "iterations"]
        row = {"vocab": CellArray([vocab]),
               "topWords": CellArray(top),
               "numTopics": num(K),
               "perplexity": num(perplexity),
               "iterations": num(iterations)}
        model = StructArray(fields, [[row]])
        return multi_out(it, [model, theta, phi])

    return {"topicmodel": (
        topicmodel,
        "[model, theta, phi] = topicmodel(docs, K, 'Iterations', 300)\n"
        "مدل موضوعی LDA با نمونه‌گیری گیبس فروکاسته و پیشین‌های "
        "دیریشلهٔ Alpha و Beta؛ theta توزیع موضوع هر سند و phi توزیع "
        "واژهٔ هر موضوع است (سطرها جمع یک دارند) و model واژه‌های "
        "برتر هر موضوع و پرپلکسیتی آموزش را نگه می‌دارد. بذر ثابت "
        "نتیجه را تکرارپذیر می‌کند.\n"
        "مثال: [model, theta] = topicmodel({'cat dog pet cat', 'dog "
        "puppy pet', 'stock bond market', 'bond trade stock market'}, 2)",
        (-1, 3), "متن و رشته")}
