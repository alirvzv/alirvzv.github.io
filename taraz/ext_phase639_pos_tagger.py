"""Phase 639: part-of-speech tagging (pos_tagger).

Rule-based Universal-POS tagger for English and Persian.  English:
closed-class lexicons (determiners, pronouns, prepositions,
auxiliaries, conjunctions, adverbs), a common-verb/adjective/noun
lexicon, then morphological suffix rules (-ly ADV, -ing/-ed VERB,
-tion/-ness NOUN, -ous/-ful ADJ, -ize VERB), capitalization for
PROPN and context rules (after a determiner a noun is likelier,
after 'to' a verb).  Persian: function-word lexicons, می‌/نمی‌ verb
prefixes, plural ها/ان, comparative تر/ترین and the copula family.
Tags: NOUN VERB ADJ ADV PRON DET ADP AUX CCONJ SCONJ NUM PROPN
PART INTJ PUNCT.
"""
import re

_TOKEN = re.compile(
    r"[^\W_]+(?:['’\-‌][^\W_]+)*|\d+(?:[.,٫]\d+)?|[^\s]", re.UNICODE)

_EN_LEX = {}
for _tag, _words in {
    "DET": "the a an this that these those each every any some no "
           "all both either neither another",
    "PRON": "i you he she it we they me him her us them my your his "
            "its our their mine yours hers ours theirs who whom "
            "which what someone anyone everyone nobody somebody",
    "ADP": "of in on at by for with about into through after over "
           "between out against during without before under around "
           "among from to upon per via within across behind beyond "
           "plus except but",
    "AUX": "is are was were be been being am have has had do does "
           "did will would shall should can could may might must",
    "CCONJ": "and or nor yet",
    "SCONJ": "because although though while when where if unless "
             "until since whereas whenever wherever",
    "PART": "not n't to",
    "INTJ": "oh wow hey hello hi yes yeah",
    "ADV": "very quickly slowly often always never sometimes usually "
           "rarely already still just also too quite rather almost "
           "nearly really actually probably certainly perhaps maybe "
           "here there now then today tomorrow yesterday well fast "
           "hard together alone away back",
    "VERB": "go goes went gone come comes came see sees saw seen "
            "make makes made take takes took get gets got give "
            "gives gave find finds found tell tells told work works "
            "worked call calls called try tries tried ask asks "
            "asked need needs feel feels felt become became leave "
            "left put mean meant keep kept let begin began seem "
            "seemed help helped talk talked turn turned start "
            "started show showed hear heard play played run ran "
            "move moved live lived bring brought write wrote read "
            "sit sat stand stood lose lost pay paid meet met "
            "continue continued learn learned change changed lead "
            "led understand understood watch watched follow "
            "followed stop stopped speak spoke allow allowed add "
            "added spend spent grow grew open opened walk walked "
            "win won teach taught offer offered remember "
            "remembered consider considered appear appeared buy "
            "bought wait waited serve served die died send sent "
            "build built stay stayed fall fell cut reach reached "
            "kill killed remain remained love loves hate hates "
            "like likes want wants know knows think thinks",
    "ADJ": "good bad new first last long great little own other old "
           "right big high different small large next early young "
           "important few public same able free true full special "
           "easy clear recent certain strong possible whole "
           "available popular ready simple final common difficult "
           "beautiful happy sad quick slow hot cold warm cool "
           "bright dark heavy light hard soft",
    "NOUN": "time year people way day man woman child world life "
            "hand part place case week company system program "
            "question work government number night point home water "
            "room mother area money story fact month lot right "
            "study book eye job word business issue side kind head "
            "house service friend father power hour game line end "
            "member law car city community name team minute idea "
            "kid body information back parent face others level "
            "office door health person art war history party result "
            "change morning reason research girl boy moment air "
            "teacher force education cat dog bird fish tree sun "
            "moon star earth land sea river mountain",
}.items():
    for _w in _words.split():
        _EN_LEX.setdefault(_w, _tag)
_EN_LEX["but"] = "CCONJ"
_EN_LEX["to"] = "PART"

_FA_LEX = {}
for _tag, _words in {
    "PRON": "من تو او ما شما ایشان این آن اینها آنها خودم خودت خودش "
            "خودمان چه کسی هیچ‌کس همه",
    "ADP": "در به از با برای بر تا روی زیر کنار میان بین بدون پس "
           "پیش نزد دربارهٔ علیه سمت سوی",
    "CCONJ": "و یا اما ولی بلکه",
    "SCONJ": "که اگر چون وقتی زیرا هرچند تا اینکه",
    "AUX": "است بود باشد هستند بودم بودی بودیم بودید بودند نیست "
           "نبود خواهد خواهند",
    "ADV": "خیلی بسیار همیشه هرگز گاهی اغلب اکنون امروز فردا دیروز "
           "اینجا آنجا زود دیر خوب بد سریع آهسته واقعاً شاید حتماً "
           "هنوز نیز هم فقط",
    "DET": "یک هر این آن همان چنین چنان چند",
    "PART": "را نه بله",
    "VERB": "رفت آمد گفت دید شد کرد داد گرفت خورد خوابید نشست "
            "برخاست نوشت خواند خرید فروخت دوید خندید گریست",
    "ADJ": "بزرگ کوچک خوب بد زیبا زشت جدید قدیمی مهم سخت آسان سریع "
           "کند گرم سرد روشن تاریک قوی ضعیف خوشحال ناراحت",
    "NOUN": "کتاب خانه مدرسه شهر کشور مردم مرد زن کودک روز شب سال "
            "آب نان پول کار دوست پدر مادر برادر خواهر درخت گل "
            "خورشید ماه زمین دریا کوه رود هوا آتش",
}.items():
    for _w in _words.split():
        _FA_LEX.setdefault(_w, _tag)
_FA_LEX["خوب"] = "ADJ"
_FA_LEX["بد"] = "ADJ"


def _is_fa(tok):
    return any("؀" <= c <= "ۿ" for c in tok)


def _tag_en(tok, i, tokens, prev_tag):
    low = tok.lower()
    if low in _EN_LEX:
        # 'to' before a known verb stays PART; noun/verb ambiguity
        # after a determiner resolves to NOUN.
        return _EN_LEX[low]
    if tok[0].isdigit():
        return "NUM"
    if i > 0 and tok[0].isupper() and tok[1:].islower():
        return "PROPN"
    if low.endswith("ly") and len(low) > 3:
        return "ADV"
    if low.endswith(("ing", "ed")) and len(low) > 4:
        return "VERB"
    if low.endswith(("ize", "ise", "ify", "ate")) and len(low) > 4:
        return "VERB"
    if low.endswith(("tion", "sion", "ness", "ment", "ity", "ance",
                     "ence", "ship", "hood", "ism", "ist", "er",
                     "or")) and len(low) > 4:
        return "NOUN"
    if low.endswith(("ous", "ful", "less", "able", "ible", "ive",
                     "al", "ic", "ish", "est")) and len(low) > 4:
        return "ADJ"
    if prev_tag == "DET":
        return "NOUN"
    if prev_tag == "PART":
        return "VERB"
    if prev_tag in ("NOUN", "PROPN", "PRON") and low.endswith("s") \
            and not low.endswith(("ss", "us", "is")):
        return "VERB"          # third-person singular after subject
    if low.endswith("s") and len(low) > 3:
        return "NOUN"
    return "NOUN"


def _tag_fa(tok, prev_tag):
    if tok in _FA_LEX:
        return _FA_LEX[tok]
    if tok[0].isdigit() or tok[0] in "۰۱۲۳۴۵۶۷۸۹":
        return "NUM"
    if tok.startswith(("می‌", "نمی‌", "خواهد")):
        return "VERB"
    if tok.endswith(("ترین", "تر")) and len(tok) > 4:
        return "ADJ"
    if tok.endswith(("ها", "های", "هایی", "گان", "ان")) and \
            len(tok) > 4:
        return "NOUN"
    if tok.endswith(("ی",)) and prev_tag == "DET":
        return "NOUN"
    return "NOUN"


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def pos_tagger(it, a):
        if len(a) != 1:
            raise EvalError("pos_tagger یک ورودی می‌خواهد: "
                            "[tokens, tags, info] = pos_tagger(text)")
        text = H["text_of"](a[0])
        if text is None:
            raise EvalError("pos_tagger: ورودی باید رشتهٔ متنی باشد")
        if len(text) > 1_000_000:
            raise EvalError("pos_tagger: متن بیش از یک میلیون نویسه است")
        tokens = _TOKEN.findall(
            text.replace("ي", "ی").replace("ك", "ک"))
        if not tokens:
            raise EvalError("pos_tagger: متن هیچ توکنی ندارد")
        tags = []
        for i, tok in enumerate(tokens):
            if not any(c.isalnum() for c in tok):
                tags.append("PUNCT")
            elif _is_fa(tok):
                tags.append(_tag_fa(tok, tags[-1] if tags else None))
            else:
                tags.append(_tag_en(tok, i, tokens,
                                    tags[-1] if tags else None))
        counts = {}
        for t in tags:
            counts[t] = counts.get(t, 0) + 1
        fields = ["count"] + [t.lower() + "Count" for t in
                              ("NOUN", "VERB", "ADJ", "ADV", "PRON",
                               "DET", "ADP", "AUX", "PROPN", "NUM",
                               "PUNCT")]
        row = {"count": num(len(tokens))}
        for t in ("NOUN", "VERB", "ADJ", "ADV", "PRON", "DET", "ADP",
                  "AUX", "PROPN", "NUM", "PUNCT"):
            row[t.lower() + "Count"] = num(counts.get(t, 0))
        info = StructArray(fields, [[row]])
        return multi_out(it, [CellArray([tokens]),
                              CellArray([tags]), info])

    return {"pos_tagger": (
        pos_tagger,
        "[tokens, tags, info] = pos_tagger(text)\n"
        "برچسب‌گذاری نقش دستوری (Universal POS) برای متن انگلیسی و "
        "فارسی با واژگان بسته، قواعد پسوندی (-ly قید، -ing فعل، "
        "-tion اسم؛ می‌/نمی‌ فعل، ها جمع، تر/ترین صفت) و قواعد بافت. "
        "tags هم‌طول tokens است و info شمار هر برچسب را دارد.\n"
        "مثال: [tokens, tags] = pos_tagger('The quick cat runs "
        "quickly.')",
        (-1, 3), "متن و رشته")}
