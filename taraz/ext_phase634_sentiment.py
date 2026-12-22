"""Phase 634: lexicon sentiment analysis (sentiment).

VADER-style rule system over English and Persian valence lexicons:
negation flips and dampens the next sentiment word (x -0.74),
intensifiers and diminishers scale it, ALL-CAPS and exclamation
marks add emphasis, and the compound score s / sqrt(s^2 + 15) maps
the raw sum into [-1, 1].  Labels use the VADER thresholds
(compound >= 0.05 positive, <= -0.05 negative, else neutral).
"""
import math
import re

_EN = {
    "love": 3.2, "loved": 3.0, "great": 3.1, "excellent": 3.4,
    "amazing": 3.3, "awesome": 3.5, "fantastic": 3.4, "wonderful": 3.3,
    "best": 3.2, "perfect": 3.3, "brilliant": 3.2, "superb": 3.3,
    "good": 1.9, "nice": 1.8, "happy": 2.7, "glad": 2.4, "pleased": 2.3,
    "enjoy": 2.4, "enjoyed": 2.4, "like": 1.5, "liked": 1.5,
    "beautiful": 2.9, "win": 2.6, "winner": 2.7, "success": 2.7,
    "successful": 2.7, "fast": 1.2, "easy": 1.7, "helpful": 2.2,
    "thanks": 2.0, "thank": 1.8, "welcome": 1.9, "hope": 1.9,
    "smart": 2.2, "strong": 1.9, "safe": 1.9, "free": 1.7,
    "bad": -2.5, "terrible": -3.4, "awful": -3.2, "horrible": -3.3,
    "worst": -3.4, "hate": -3.2, "hated": -3.0, "poor": -2.2,
    "sad": -2.4, "angry": -2.7, "fail": -2.6, "failed": -2.6,
    "failure": -2.7, "wrong": -2.1, "broken": -2.6, "useless": -2.9,
    "stupid": -2.8, "boring": -2.3, "slow": -1.4, "hard": -1.2,
    "difficult": -1.6, "problem": -1.9, "error": -2.0, "bug": -1.9,
    "crash": -2.8, "dangerous": -2.7, "ugly": -2.5, "dirty": -2.2,
    "expensive": -1.5, "weak": -1.9, "lose": -2.4, "lost": -2.3,
    "disappointed": -2.6, "annoying": -2.4, "frustrating": -2.7,
    "ok": 0.9, "okay": 0.9, "fine": 1.1, "decent": 1.3,
}
_FA = {
    "عالی": 3.3, "فوق‌العاده": 3.4, "بی‌نظیر": 3.3, "محشر": 3.3,
    "خوب": 1.9, "بهتر": 1.8, "بهترین": 3.0, "خوشحال": 2.7,
    "شاد": 2.6, "دوست": 1.6, "عاشق": 3.1, "زیبا": 2.8,
    "قشنگ": 2.5, "موفق": 2.7, "موفقیت": 2.7, "پیروز": 2.7,
    "برنده": 2.6, "سریع": 1.3, "آسان": 1.7, "راحت": 1.8,
    "مفید": 2.2, "ممنون": 2.0, "تشکر": 1.9, "امید": 1.9,
    "قوی": 1.9, "امن": 1.9, "درست": 1.5, "لذت": 2.6,
    "بد": -2.5, "افتضاح": -3.4, "وحشتناک": -3.3, "بدترین": -3.4,
    "متنفر": -3.2, "ضعیف": -2.0, "ناراحت": -2.5, "غمگین": -2.5,
    "عصبانی": -2.7, "شکست": -2.7, "اشتباه": -2.1, "خراب": -2.6,
    "بی‌فایده": -2.9, "احمقانه": -2.8, "خسته‌کننده": -2.4,
    "کند": -1.4, "سخت": -1.4, "مشکل": -1.9, "خطا": -2.0,
    "خطرناک": -2.7, "زشت": -2.5, "کثیف": -2.2, "گران": -1.5,
    "ناامید": -2.6, "آزاردهنده": -2.4, "درد": -2.4, "ترس": -2.3,
}
_LEX = {**_EN, **_FA}
_NEG = {"not", "no", "never", "n't", "cannot", "can't", "don't",
        "doesn't", "didn't", "isn't", "aren't", "wasn't", "without",
        "نه", "نیست", "نبود", "هرگز", "هیچ", "بدون", "نمی‌شود"}
_BOOST = {"very": 1.3, "really": 1.25, "extremely": 1.5,
          "absolutely": 1.45, "so": 1.2, "totally": 1.35,
          "خیلی": 1.3, "بسیار": 1.35, "واقعا": 1.25, "واقعاً": 1.25,
          "کاملا": 1.35, "کاملاً": 1.35, "بشدت": 1.4, "به‌شدت": 1.4}
_DAMP = {"slightly": 0.7, "somewhat": 0.8, "barely": 0.6,
         "کمی": 0.75, "اندکی": 0.7, "نسبتا": 0.85, "نسبتاً": 0.85}
_WORD = re.compile(r"[^\W\d_]+(?:['’\-‌][^\W\d_]+)*", re.UNICODE)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def sentiment(it, a):
        if len(a) != 1:
            raise EvalError("sentiment یک ورودی می‌خواهد: "
                            "[score, label, info] = sentiment(text)")
        text = H["text_of"](a[0])
        if text is None:
            raise EvalError("sentiment: ورودی باید رشتهٔ متنی باشد")
        if len(text) > 1_000_000:
            raise EvalError("sentiment: متن بیش از یک میلیون نویسه است")
        raw_tokens = _WORD.findall(text)
        tokens = [t.lower().replace("ي", "ی").replace("ك", "ک")
                  for t in raw_tokens]
        total, matched = 0.0, []
        pos_sum = neg_sum = 0.0
        for i, tok in enumerate(tokens):
            if tok not in _LEX:
                continue
            v = _LEX[tok]
            window = tokens[max(0, i - 3):i]
            # Nearest modifier wins; negation anywhere in the window.
            for prev in reversed(window):
                if prev in _BOOST:
                    v *= _BOOST[prev]
                    break
                if prev in _DAMP:
                    v *= _DAMP[prev]
                    break
            if any(p in _NEG for p in window) or \
                    (i + 1 < len(tokens) and tokens[i + 1] in
                     ("نیست", "نبود")):
                v *= -0.74
            if raw_tokens[i].isupper() and len(raw_tokens[i]) > 1:
                v += 0.733 if v > 0 else -0.733
            total += v
            matched.append(tok)
            if v > 0:
                pos_sum += v
            else:
                neg_sum += -v
        excl = min(text.count("!") + text.count("！"), 4)
        if total != 0:
            total += (0.292 * excl) * (1 if total > 0 else -1)
        compound = total / math.sqrt(total * total + 15.0)
        label = ("positive" if compound >= 0.05 else
                 "negative" if compound <= -0.05 else "neutral")
        denom = pos_sum + neg_sum + max(0, len(tokens) - len(matched))
        fields = ["rawScore", "positive", "negative", "neutral",
                  "matchedWords", "wordCount"]
        row = {
            "rawScore": num(total),
            "positive": num(pos_sum / denom if denom else 0),
            "negative": num(neg_sum / denom if denom else 0),
            "neutral": num(max(0, len(tokens) - len(matched)) / denom
                           if denom else 1),
            "matchedWords": CellArray([matched]) if matched
                            else CellArray([[]]),
            "wordCount": num(len(tokens)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(compound), label, info])

    return {"sentiment": (
        sentiment,
        "[score, label, info] = sentiment(text)\n"
        "تحلیل احساسات واژگانی به روش VADER برای متن انگلیسی و فارسی: "
        "نفی، شدت‌دهنده‌ها (very، خیلی)، حروف بزرگ و علامت تعجب در "
        "امتیاز اثر می‌گذارند و score مرکب میان ‎-1‎ و 1 است؛ label "
        "یکی از positive و negative و neutral و info سهم هر قطب و "
        "واژه‌های شناخته‌شده را دارد.\n"
        "مثال: [score, label] = sentiment('این فیلم خیلی خوب بود!')",
        (-1, 3), "متن و رشته")}
