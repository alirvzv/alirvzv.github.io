"""Phase 642: language identification (languagedetect).

Two-stage identification: script detection settles Persian vs Arabic
(پ چ گ ژ), Russian, Greek, Chinese, Japanese and Korean outright;
Latin-script languages (English, German, French, Spanish, Italian,
Portuguese, Dutch, Turkish) are separated by Cavnar-Trenkle
character-trigram profile distance against profiles built from the
embedded sample texts, blended with stopword evidence.  Confidence
is the normalized margin between the best and second-best language.
"""
import re
from collections import Counter

_SAMPLES = {
    "en": "the quick brown fox jumps over the lazy dog and then "
          "runs through the forest to the river where the water is "
          "cold and clear in the morning light of the early spring",
    "de": "der schnelle braune fuchs springt über den faulen hund "
          "und läuft dann durch den wald zum fluss wo das wasser "
          "kalt und klar ist im morgenlicht des frühen frühlings "
          "und die vögel singen in den bäumen",
    "fr": "le renard brun rapide saute par dessus le chien "
          "paresseux puis court dans la forêt vers la rivière où "
          "l'eau est froide et claire dans la lumière du matin du "
          "début du printemps et les oiseaux chantent",
    "es": "el zorro marrón rápido salta sobre el perro perezoso y "
          "luego corre por el bosque hacia el río donde el agua "
          "está fría y clara en la luz de la mañana de la "
          "primavera temprana y los pájaros cantan",
    "it": "la volpe marrone veloce salta sopra il cane pigro e poi "
          "corre nella foresta verso il fiume dove l'acqua è "
          "fredda e limpida nella luce del mattino della primavera "
          "e gli uccelli cantano sugli alberi",
    "pt": "a raposa marrom rápida salta sobre o cachorro preguiçoso "
          "e depois corre pela floresta até o rio onde a água está "
          "fria e clara na luz da manhã da primavera e os pássaros "
          "cantam nas árvores",
    "nl": "de snelle bruine vos springt over de luie hond en rent "
          "dan door het bos naar de rivier waar het water koud en "
          "helder is in het ochtendlicht van de vroege lente en de "
          "vogels zingen in de bomen",
    "tr": "hızlı kahverengi tilki tembel köpeğin üzerinden atlar ve "
          "sonra ormandan nehre koşar suyun soğuk ve berrak olduğu "
          "yerde erken baharın sabah ışığında kuşlar ağaçlarda "
          "şarkı söyler",
}
_STOP = {
    "en": set("the of and a to in is you that it he was for on are "
              "with as his they at be this have from or one had by "
              "but not what all were we when your can said there "
              "use an each which she do how their if will up other "
              "about out many then them these so some her would "
              "make like him into time has look two more".split()),
    "de": set("der die und in den von zu mit sich des auf für ist "
              "im dem nicht ein eine als auch es an werden aus er "
              "hat dass sie nach wird bei einer um am sind noch "
              "wie einem über einen so zum haben nur oder aber vor "
              "bis mehr durch man war sei ich".split()),
    "fr": set("le la les de des du un une et est dans que qui pour "
              "pas sur plus par au aux ce il ne se son avec être "
              "on mais nous vous ils elle comme tout faire aussi "
              "bien où très sans sous entre vers chez".split()),
    "es": set("el la los las de un una unos unas y en es que los "
              "del se las por un para con no una su al lo como más "
              "pero sus le ya o este sí porque esta entre cuando "
              "muy sin sobre también me hasta hay donde quien "
              "desde todo nos durante uno ni contra otros ese eso "
              "ante ellos esto mí antes algunos qué unos yo otro "
              "otras otra él tanto esa estos mucho quienes nada "
              "muchos cual poco ella estar estas algunas algo "
              "nosotros mi mis tú te ti tu tus ellas nosotras "
              "vosotros vosotras os mío mía".split()),
    "it": set("il lo la i gli le di un una uno che e è in con del "
              "della dei delle a da per su tra fra non si più anche "
              "come ma se ne io tu lui lei noi voi loro questo "
              "quello quello sono stato essere avere fare dire "
              "potere volere sapere stare vedere andare venire "
              "dovere parlare trovare lasciare prendere guardare "
              "mettere pensare tenere sentire".split()),
    "pt": set("o a os as de um uma uns umas e em é que do da dos "
              "das se por para com não uma seu ao ele das tem à "
              "seu sua ou ser quando muito há nos já está eu "
              "também só pelo pela até isso ela entre era depois "
              "sem mesmo aos ter seus quem nas me esse eles estão "
              "você tinha foram essa num nem suas meu às minha "
              "têm numa pelos elas havia seja qual será nós tenho "
              "lhe deles essas esses pelas este fosse dele".split()),
    "nl": set("de het een van ik te dat die in een hij het niet "
              "zijn is op aan met als voor had er maar om hem door "
              "over ze bij ook tot je mij uit der daar haar naar "
              "heb hoe heeft hebben deze aan het nog zal mij nu "
              "geen wat worden wie wij onder wordt tegen".split()),
    "tr": set("bir ve bu da de ne çok için gibi daha en hiç kadar "
              "sonra önce ben sen o biz siz onlar benim senin onun "
              "bizim sizin onların ki mi mu mü ile ama fakat veya "
              "ya hem ise çünkü eğer belki şimdi bugün yarın dün "
              "burada orada nerede nasıl neden kim hangi kaç".split()),
}
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def _trigrams(text):
    text = " " + re.sub(r"\s+", " ", text.lower()) + " "
    return Counter(text[i:i + 3] for i in range(len(text) - 2))


def _profile(text, size=300):
    counts = _trigrams(text)
    return {g: rank for rank, (g, _) in
            enumerate(counts.most_common(size))}


_PROFILES = {lang: _profile(sample)
             for lang, sample in _SAMPLES.items()}


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def languagedetect(it, a):
        if len(a) != 1:
            raise EvalError("languagedetect یک ورودی می‌خواهد: "
                            "[lang, confidence, info] = "
                            "languagedetect(text)")
        text = H["text_of"](a[0])
        if text is None:
            raise EvalError("languagedetect: ورودی رشتهٔ متنی است")
        letters = [c for c in text if c.isalpha()]
        if len(letters) < 3:
            raise EvalError("languagedetect: متن دست‌کم سه حرف می‌خواهد")
        if len(text) > 1_000_000:
            raise EvalError("languagedetect: متن بیش از یک میلیون "
                            "نویسه است")

        def script_share(lo, hi):
            return sum(1 for c in letters if lo <= c <= hi) / len(letters)

        ranked = None
        confidence = None
        if script_share("؀", "ۿ") > 0.5:
            # Persian-specific letters settle fa vs ar.
            fa_marks = sum(1 for c in letters if c in "پچگژ")
            fa_words = len(set(_WORD.findall(text)) &
                           {"است", "می‌شود", "نمی‌شود", "برای", "این",
                            "که", "را", "با", "در", "از", "به", "و"})
            lang = "fa" if fa_marks or fa_words >= 2 else "ar"
            ranked = [(lang, 1.0),
                      ("ar" if lang == "fa" else "fa", 0.2)]
            confidence = 0.95 if fa_marks else 0.8
        elif script_share("Ѐ", "ӿ") > 0.5:
            lang, confidence = "ru", 0.97
            ranked = [("ru", 1.0)]
        elif script_share("Ͱ", "Ͽ") > 0.5:
            lang, confidence = "el", 0.97
            ranked = [("el", 1.0)]
        elif script_share("぀", "ヿ") > 0.1:
            lang, confidence = "ja", 0.97
            ranked = [("ja", 1.0)]
        elif script_share("가", "힣") > 0.5:
            lang, confidence = "ko", 0.97
            ranked = [("ko", 1.0)]
        elif script_share("一", "鿿") > 0.5:
            lang, confidence = "zh", 0.97
            ranked = [("zh", 1.0)]
        else:
            profile = _profile(text)
            words = [w.lower() for w in _WORD.findall(text)]
            scores = {}
            for lang_code, ref in _PROFILES.items():
                dist = 0
                for gram, rank in profile.items():
                    dist += abs(rank - ref.get(gram, 300))
                stop_hits = sum(1 for w in words
                                if w in _STOP[lang_code])
                scores[lang_code] = dist - 40 * stop_hits
            order = sorted(scores, key=scores.get)
            lang = order[0]
            best, second = scores[order[0]], scores[order[1]]
            confidence = float(min(0.99, max(0.05,
                                             (second - best)
                                             / max(1.0, abs(second)))))
            worst = max(scores.values())
            ranked = [(code, float(1 - scores[code] / worst)
                       if worst > 0 else 0.0) for code in order]
        info = StructArray(
            ["candidates", "scores", "letterCount"],
            [[{"candidates": CellArray([[c for c, _ in ranked]]),
               "scores": np.array([[s for _, s in ranked]]),
               "letterCount": num(len(letters))}]])
        return multi_out(it, [lang, num(confidence), info])

    return {"languagedetect": (
        languagedetect,
        "[lang, confidence, info] = languagedetect(text)\n"
        "تشخیص زبان متن: خط، فارسی را از عربی (پ چ گ ژ) و روسی و "
        "یونانی و چینی و ژاپنی و کره‌ای را جدا می‌کند و زبان‌های "
        "لاتین (en de fr es it pt nl tr) با فاصلهٔ پروفایل سه‌گرامی "
        "Cavnar-Trenkle و شواهد واژه‌های توقف رتبه‌بندی می‌شوند؛ "
        "confidence حاشیهٔ نرمال‌شدهٔ بهترین و دومین نامزد و info "
        "فهرست رتبه‌بندی‌شدهٔ نامزدها با امتیازشان است.\n"
        "مثال: [lang, confidence] = languagedetect('این یک متن فارسی "
        "برای تشخیص زبان است')",
        (-1, 3), "متن و رشته")}
