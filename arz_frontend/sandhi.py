"""Cross-word rules (within a clause; a pause stops every one of them).

espeak reads each word alone, so nothing it emits knows its neighbours. Three
Cairene processes cross the word boundary:

1. **Article elision** after a vowel-final word: في البيت -> fi lbeːt,
   على الفاضي -> ʕala lfɑːdi, في الشارع -> fi ʃʃaːriʕ. The real speaker of the
   dataset elides 81% of the time after a vowel (7% after a consonant). The
   ʔi of the article goes; the article consonant stays on its host by default
   (``placement="host"``), so the vowel-final word keeps its own form;
   ``placement="previous"`` moves it to the previous word as tts7/arz_g2p.py
   did (fil beːt). Decided from both sides: the text word starts with ال (so
   إن / إزاي, whose phonemes also start ʔiCC, are never touched) and the
   previous phoneme word ends in a vowel.
2. **ة construct state** (-it): an indefinite ة-noun before a definite noun
   or a proper name takes -it (خدمة العملاء xidmit ʔilʕumalaːʔ, جامعة القاهرة
   ɡamʕit ʔilqaːhira, مدينة نصر madiːnit nasr), and a measure noun before any
   content noun (شوية ملح ʃwajjit malħ). Not when the ة-word is definite or a
   predicate after a pronoun (هي عاملة الأكل), nor before a pause.
3. **CC#C epenthesis** (``epenthesis=True``; off by default, the speaker does
   it only ~6% of the time by the audit's measure): a word ending in two
   consonants before a consonant-initial word takes -i: كل حاجة kulli ħaːɡa.
"""

import re

from .gender import FEMALE_NAMES, MALE_NAMES, NAME_WORDS

V = "aeiouɑ"
_VOWEL_END = re.compile(r"[" + V + r"]ː?$")
_ARTICLE = re.compile(r"^ʔ?i(l|([^" + V + r"ː])\2)(.*)$")
_HARAKAT = re.compile("[ً-ْ]")

PLACES = frozenset("""
مصر نصر شمس الأهرام اسكندرية إسكندرية دبي السعودية الرياض جدة لبنان سوريا الأردن تونس
المغرب الجزائر ليبيا السودان العراق الكويت قطر البحرين عمان اليمن فلسطين غزة أسوان الأقصر
بورسعيد السويس الإسماعيلية طنطا المنصورة الزقازيق دمنهور بنها شبرا المعادي الزمالك
مدينتي التجمع أكتوبر اكتوبر زايد حلوان المهندسين الدقي العجوزة الهرم فيصل
""".split())
# measure / quantity nouns that take -it before any content noun
PARTNERS = frozenset("""
شوية شويه حتة حته كباية كبايه كوباية علبة علبه حبة حبه قطعة قطعه ازازة قزازة زجاجة
كمية كميه باقة باقه
""".split())
# words that never start a construct partner (function words, pronouns ...)
FUNCTION = frozenset("""
في فى من على علي عن مع إلى الى لحد لغاية أو او ولا يعني بس كمان برضه برضو كده كدا زي بعد
قبل تحت فوق جوه بره برا لكن علشان عشان لما و ف إن ان اللي الي هو هي هما احنا إحنا أنا
انا دول ده دي دا كان كانت يبقى مش لسه لسة خلاص يا إيه ايه ليه فين امتى إمتى إزاي ازاي
مين كام قد أكتر اكتر أوي اوي جدا جداً خالص تاني بقى بقا ما لا لأ آه اه أيوه ايوه كل
""".split())
# ة/ه-final words that are not a construct head: adverbs (كده برة بصراحة) and the
# common feminine adjectives and participles (خايفة الناس, مفيدة الصحة)
NOT_NOUN = frozenset("""
حاجة حاجه لسه لسة وده ودة وبره وجوه وكده ولسه تلاتة أربعة اربعة خمسة ستة سبعة تمانية
تسعة عشرة واحدة تلاته اربعه خمسه سته سبعه تمانيه تسعه عشره واحده
كده كدا كدة بره برة برا جوه جوة أيوة ايوة ايوه أيوه آيوة بصراحة بصراحه صراحة عادة عاده
خاصة خاصه خصوصا مرة مره فجأة فجأه بسرعة بسرعه بالنسبة بالنسبه وبالنسبة
طبعا شوية? ده دة دي هوه وهوه إيه ايه ليه عليه فيه منه عنه بيه ليه معاه وراه
خايفة عاملة جاية رايحة عايزة عاوزة شايفة عارفة فاكرة قاعدة نايمة واخدة ماشية مفيدة كبيرة
صغيرة جديدة قديمة كويسة حلوة جميلة مهمة كاملة طويلة قصيرة واضحة صعبة سهلة كتيرة قليلة
أكيدة اكيدة مختلفة متأكدة مبسوطة محتاجة مستعدة ممكنة عادية طبيعية حقيقية جاهزة شاطرة
مشغولة تعبانة زعلانة فاضية مليانة غالية رخيصة قريبة بعيدة سريعة بطيئة كبيره صغيره جديده
""".split()) - {"شوية?"}
# quantifiers / elatives / ordinals before the ة-word: what follows is a
# predicate, not a partner (أهم حاجة البركة, تالت حاجة التوزيع, آخر كام سنة الفريق)
QUANT_BEFORE = frozenset("كل أي اي كام أول اول آخر اخر تاني تالت رابع خامس نفس ونفس بنفس أكتر اكتر أقل اقل".split())
_ELATIVE = re.compile(r"^(?:و|ف)?[أا][^\s]{3}$")
IDIOMS = {("على", "فكرة"), ("علي", "فكرة"), ("ع", "فكرة"), ("على", "فكره")}
_VERB_PREFIX = re.compile(r"^(?:و|ف)?(?:ي|هي|بي|هت|بت|هن|بن|حي|حت|ما|م)")
PREDICATE_BEFORE = frozenset("هي هيا إنتي انتي أنا انا احنا إحنا مش وهي وانتي".split())
# definite-looking adverbs: not a construct partner (حاجة حلوة النهارده)
DEF_ADVERBS = frozenset("""
النهارده النهاردة النهارد الصبح الضهر العصر المغرب الليلة الليله السنة السنه الأول الاول
التاني الآخر الاخر الحمد الآن الان البارح امبارح البارحة اللي الي اللى الأيام الايام
""".split())


def _bare(w):
    return _HARAKAT.sub("", w)


def _definite(w):
    return re.match(r"^(?:و|ف)?(?:ب|ك|ل)?(?:ال|لل)", w) is not None


def construct_state(units):
    """Rule 2 on one clause, in place."""
    for i in range(len(units) - 1):
        u, nxt = units[i], units[i + 1]
        if u.fixed or not u.ipa or not nxt.ipa:
            continue
        w = _bare(u.text)
        if not re.search(r"[ةه]$", w) or len(w) < 3 or _definite(w) or w in NOT_NOUN:
            continue
        last = u.ipa[-1]
        if not re.search(r"[aɑ]$", last) or re.search(r"[aɑ]ː$", last):
            continue
        if w.endswith("ه") and (len(w) <= 3 or _VERB_PREFIX.match(w)):
            continue                    # هيجيله, لسه: ه is the 3ms suffix or part of a particle
        prev = _bare(units[i - 1].text) if i else ""
        if prev in PREDICATE_BEFORE or prev in QUANT_BEFORE or _ELATIVE.match(prev) or \
                (prev, w) in IDIOMS:
            continue                    # أهم حاجة الناس, كل حاجة, على فكرة الموضوع
        n = _bare(nxt.text)
        if nxt.fixed:
            ok = not nxt.numeric and (w in PARTNERS or nxt.prefix == "ال")
        elif n.startswith("ال") and n not in DEF_ADVERBS:
            ok = True                   # not بال/وال/لل: a prepositional phrase is no partner
        elif n in PLACES or ((n in FEMALE_NAMES or n in MALE_NAMES) and n not in NAME_WORDS):
            ok = True
        elif w in PARTNERS:
            ok = n not in FUNCTION and len(n) >= 2 and not n.startswith(("و", "ف"))
        else:
            ok = False
        if ok:
            u.ipa[-1] = last[:-1] + "it"


def elide_article(units, placement="host"):
    """Rule 1 on one clause, in place."""
    for i in range(1, len(units)):
        u, prev = units[i], units[i - 1]
        if not u.ipa or not prev.ipa:
            continue
        w = _bare(u.text)
        if not (w.startswith("ال") or (u.fixed and u.prefix == "ال")):
            continue
        if not _VOWEL_END.search(prev.ipa[-1]):
            continue
        m = _ARTICLE.match(u.ipa[0])
        if not m or not m.group(3):
            continue
        cons = m.group(2) or "l"
        rest = m.group(3) if m.group(2) is None else cons + m.group(3)
        if re.match(r"[" + V + r"]", rest):
            rest = "ʔ" + rest          # a vowel-initial host keeps its glottal
        if placement == "previous":
            prev.ipa[-1] = prev.ipa[-1] + cons          # fil beːt, fiʃ ʃaːriʕ
            u.ipa[0] = rest
        else:
            u.ipa[0] = cons + rest                       # fi lbeːt, fi ʃʃaːriʕ


_FINAL_CC = re.compile(r"[^" + V + r"ːˈˌ][^" + V + r"ːˈˌ]$")
_INITIAL_C = re.compile(r"^[^" + V + r"ːˈˌ]")


def epenthesis(units):
    """Rule 3 on one clause, in place."""
    for i in range(len(units) - 1):
        u, nxt = units[i], units[i + 1]
        if not u.ipa or not nxt.ipa or u.hand:
            continue
        if _FINAL_CC.search(u.ipa[-1]) and _INITIAL_C.match(nxt.ipa[0]) and re.search("[" + V + "]", u.ipa[-1]):
            u.ipa[-1] = u.ipa[-1] + "i"
