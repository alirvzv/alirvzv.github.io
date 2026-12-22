"""Phase 638: named-entity recognition (ner).

Rule-and-gazetteer NER for English and Persian: PERSON (titles +
capitalized names, known first names), ORG (company suffixes,
University of X, شرکت/دانشگاه + name), LOC (country/city gazetteer
in both languages), DATE, MONEY, PERCENT, EMAIL, URL and PHONE.
Overlaps resolve by priority then length, so an email inside a
sentence is never also a person.  Positions are 1-based character
indices into the original text.
"""
import re

_LOC_EN = ["Tehran", "Iran", "Paris", "France", "London", "England",
           "Berlin", "Germany", "New York", "America", "Tokyo",
           "Japan", "Beijing", "China", "Moscow", "Russia", "Dubai",
           "Istanbul", "Turkey", "Baghdad", "Iraq", "Kabul",
           "Afghanistan", "Delhi", "India", "Rome", "Italy", "Madrid",
           "Spain", "Toronto", "Canada", "Sydney", "Australia",
           "Isfahan", "Shiraz", "Mashhad", "Tabriz", "Karaj", "Qom"]
_LOC_FA = ["تهران", "ایران", "اصفهان", "شیراز", "مشهد", "تبریز",
           "کرج", "قم", "اهواز", "رشت", "کرمان", "یزد", "همدان",
           "پاریس", "فرانسه", "لندن", "انگلیس", "برلین", "آلمان",
           "نیویورک", "آمریکا", "توکیو", "ژاپن", "پکن", "چین",
           "مسکو", "روسیه", "دبی", "استانبول", "ترکیه", "بغداد",
           "عراق", "کابل", "افغانستان", "دهلی", "هند", "رم",
           "ایتالیا", "مادرید", "اسپانیا", "تورنتو", "کانادا"]
_FIRST = {"James", "Mary", "John", "Robert", "Michael", "William",
          "David", "Richard", "Joseph", "Thomas", "Sarah", "Emma",
          "Olivia", "Liam", "Noah", "Ava", "Sophia", "Ali", "Reza",
          "Fatima", "Mohammad", "Ahmad", "Sara", "Maryam", "Hossein",
          "Zahra", "Amir", "Anna", "Peter", "Paul", "George", "Henry"}

_PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("URL", re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+")),
    ("PHONE", re.compile(r"(?:\+98|0)9\d{9}\b|\+\d{1,3}[ -]\d{3,4}"
                         r"[ -]\d{3,4}[ -]\d{4}\b")),
    ("DATE", re.compile(
        r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"
        r"|\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b"
        r"|\b(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?"
        r"(?:,\s*\d{4})?\b"
        r"|[۰-۹]{4}/[۰-۹]{1,2}/[۰-۹]{1,2}"
        r"|\d{1,2}\s+(?:فروردین|اردیبهشت|خرداد|تیر|مرداد|شهریور|مهر|"
        r"آبان|آذر|دی|بهمن|اسفند)\s+\d{4}")),
    ("MONEY", re.compile(
        r"[$€£]\s?\d[\d,]*(?:\.\d+)?"
        r"|\b\d[\d,]*(?:\.\d+)?\s*(?:dollars?|euros?|pounds?|USD|EUR|"
        r"تومان|ریال|دلار|یورو)\b"
        r"|[۰-۹][۰-۹,٬]*\s*(?:تومان|ریال|دلار|یورو)")),
    ("PERCENT", re.compile(r"\b\d+(?:\.\d+)?\s?%|[۰-۹]+(?:[٫.][۰-۹]+)?\s?٪"
                           r"|\b\d+(?:\.\d+)?\s+percent\b")),
    ("ORG", re.compile(
        r"\b(?:[A-Z][\w&.-]*\s+){0,3}(?:Inc|Corp|Corporation|Ltd|LLC|"
        r"Company|University|Institute|Bank|Airlines|Technologies|"
        r"Systems|Group|Foundation)\b\.?"
        r"|\bUniversity of [A-Z][\w]+(?:\s[A-Z][\w]+)?"
        r"|(?:شرکت|دانشگاه|بانک|مؤسسه|سازمان)\s+[^\s،.؛:]+"
        r"(?:\s+[^\s،.؛:]+)?")),
    ("PERSON", re.compile(
        r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof|Professor|Sir|Madam)\.?\s+"
        r"[A-Z][a-z]+(?:\s[A-Z][a-z]+)?"
        r"|\b(?:آقای|خانم|دکتر|مهندس|استاد)\s+[^\s،.؛:]+"
        r"(?:\s+[^\s،.؛:]+)?")),
]
_PRIORITY = {"EMAIL": 0, "URL": 0, "PHONE": 1, "DATE": 1, "MONEY": 1,
             "PERCENT": 1, "ORG": 2, "PERSON": 3, "LOC": 4}


def _candidates(text):
    found = []
    for kind, pat in _PATTERNS:
        for m in pat.finditer(text):
            found.append((m.start(), m.end(), kind, m.group(0)))
    # Known first name + capitalized surname.
    for m in re.finditer(r"\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\b", text):
        if m.group(1) in _FIRST:
            found.append((m.start(), m.end(), "PERSON", m.group(0)))
    for name in _LOC_EN:
        for m in re.finditer(r"\b" + re.escape(name) + r"\b", text):
            found.append((m.start(), m.end(), "LOC", m.group(0)))
    for name in _LOC_FA:
        for m in re.finditer(re.escape(name), text):
            found.append((m.start(), m.end(), "LOC", m.group(0)))
    # Greedy non-overlap: priority, then longer span, then earlier.
    found.sort(key=lambda e: (_PRIORITY[e[2]], -(e[1] - e[0]), e[0]))
    kept = []
    for cand in found:
        if any(cand[0] < k[1] and k[0] < cand[1] for k in kept):
            continue
        kept.append(cand)
    kept.sort(key=lambda e: e[0])
    return kept


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def ner(it, a):
        if len(a) != 1:
            raise EvalError("ner یک ورودی می‌خواهد: "
                            "[entities, info] = ner(text)")
        text = H["text_of"](a[0])
        if text is None:
            raise EvalError("ner: ورودی باید رشتهٔ متنی باشد")
        if len(text) > 1_000_000:
            raise EvalError("ner: متن بیش از یک میلیون نویسه است")
        ents = _candidates(text)
        fields = ["text", "type", "start", "end"]
        rows = [[{"text": t, "type": kind,
                  "start": num(s + 1), "end": num(e)}]
                for s, e, kind, t in ents]
        entities = StructArray(fields, rows) if rows else \
            StructArray(fields, [])
        counts = {}
        for _, _, kind, _ in ents:
            counts[kind] = counts.get(kind, 0) + 1
        info_fields = ["count"] + [k.lower() + "Count" for k in
                                   ("PERSON", "ORG", "LOC", "DATE",
                                    "MONEY", "PERCENT", "EMAIL",
                                    "URL", "PHONE")]
        row = {"count": num(len(ents))}
        for k in ("PERSON", "ORG", "LOC", "DATE", "MONEY", "PERCENT",
                  "EMAIL", "URL", "PHONE"):
            row[k.lower() + "Count"] = num(counts.get(k, 0))
        info = StructArray(info_fields, [[row]])
        return multi_out(it, [entities, info])

    return {"ner": (
        ner,
        "[entities, info] = ner(text)\n"
        "شناسایی موجودیت نام‌دار فارسی و انگلیسی با قاعده و فرهنگ "
        "جغرافیایی: PERSON و ORG و LOC و DATE و MONEY و PERCENT و "
        "EMAIL و URL و PHONE. entities آرایهٔ ساختار با text و type "
        "و start و end یک‌مبنا در متن اصلی است و info شمار هر گونه "
        "را دارد؛ هم‌پوشانی‌ها با اولویت گونه و طول بزرگ‌تر حل "
        "می‌شوند.\n"
        "مثال: [entities, info] = ner('Dr. Sara Ahmadi paid $500 in "
        "Tehran on 2026-06-21.')",
        (-1, 2), "متن و رشته")}
