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

from .gender import FEMALE_NAMES, MALE_NAMES, NAME_WORDS, pron_person, verb_person

V = "aeiouɑ"
_VOWEL_END = re.compile(r"[" + V + r"]ː?$")
_ARTICLE = re.compile(r"^ʔ?[ie](l|([^" + V + r"ː])\2)(.*)$")      # e: by an emphatic (ʔessobħ)
_HARAKAT = re.compile("[ً-ْ]")

PLACES = frozenset("""
مصر نصر شمس الأهرام اسكندرية إسكندرية دبي السعودية الرياض جدة لبنان سوريا الأردن تونس
المغرب الجزائر ليبيا السودان العراق الكويت قطر البحرين عمان اليمن فلسطين غزة أسوان الأقصر
بورسعيد السويس الإسماعيلية طنطا المنصورة الزقازيق دمنهور بنها شبرا المعادي الزمالك
مدينتي التجمع أكتوبر اكتوبر زايد حلوان المهندسين الدقي العجوزة الهرم فيصل
""".split())
# measure / quantity / container nouns that take -it before any content noun
# that is not an adjective (شوية ملح, علبة سجاير, كوباية شاي; not كمية كبيرة)
PARTNERS = frozenset("""
شوية شويه حتة حته كباية كبايه كوباية كوبايه علبة علبه حبة حبه قطعة قطعه ازازة إزازة قزازة زجاجة
كمية كميه باقة باقه ربطة ربطه حلة حله صينية صينيه كرتونة كرتونه شريحة شريحه ملعقة معلقة رشة
قرصة لقمة شربة وجبة أكلة اكلة طبقة شنطة شنطه شوربة شوربه تذكرة فاتورة لعبة جرعة جرعه سلة سله
قطعة كيلة نقطة نقطه كمشة حزمة حزمه ورقة ورقه فنجانة صحن طاسة زبدية بقية بقيه نسبة نسبه قيمة قيمه
""".split())
# heads that name a kind of thing: -it before a bare noun of its subject,
# material, flavour or occasion (حصة رسم, تورتة شوكولاتة, عزومة غدا)
TYPE_HEADS = frozenset("""
حصة حصه تورتة تورته كيكة كيكه شوربة شوربه هدية هديه حفلة حفله عزومة عزومه رحلة رحله جلسة جلسه
دورة دوره مسابقة مسابقه مباراة ماتش بدلة بدله جزمة جزمه شنطة شنطه ساعة ساعه لعبة لعبه قصة قصه
حكاية حكايه أغنية اغنية مجلة مجله صورة صوره رسالة رساله مدرسة مدرسه كلية كليه شركة شركه شقة شقه
عربية عربيه أوضة اوضة ماكينة ماكينه مكنة مكنه آلة طيارة طياره تذكرة تذكره فاتورة فاتوره ورقة ورقه
علبة علبه ازازة قزازة كباية كوباية طبقة وجبة وجبه أكلة اكلة لحمة لحمه سلطة سلطه صلصة صلصه ريحة
ريحه نكهة نكهه شهادة شهاده مادة ماده نسخة نسخه محطة محطه قاعة قاعه
بطولة بطوله ضربة ضربه جريمة جريمه طريقة طريقه بطريقة صفقة صفقه عينة عينه تأشيرة تاشيرة
مقابلة مقابله شعبة شعبه سلسلة سلسله قناة إدارة ادارة سرعة سرعه عمولة فقرة فقره حلقة حلقه
مكالمة مكالمه وظيفة وظيفه درجة درجه براءة لمدة بمدة بنسبة كورة كوره ماكينة ماكينه بقيادة
جامعة جامعه
""".split())
_VERBISH = frozenset("استنى استني استنوا اقعد اقعدي نام نامي ارتاح ارتاحي اصبر اصبري خليك خليكي".split())
# heads that take -it before a number (سنة 2020, صفحة 5, دقيقة 90)
NUMBER_HEADS = frozenset("""
سنة سنه صفحة صفحه حلقة حلقه دقيقة دقيقه غرفة أوضة اوضة شقة شقه عمارة عماره محطة بوابة قاعة
نسخة مرحلة سورة آية اية مادة فقرة خطوة جولة الحلقة دفعة دفعه طبعة نمرة نمره
لمدة بمدة بنسبة نسبة نسبه
""".split())
# fixed indefinite collocations: head -> partners (أوضة نوم, شنطة إيد, كلية طب)
COLLOCATIONS = {
    "أوضة": "نوم سفرة أطفال اطفال معيشة مكتب ضيوف عمليات", "اوضة": "نوم سفرة أطفال اطفال معيشة مكتب ضيوف",
    "شنطة": "إيد ايد سفر ظهر مدرسة", "ساعة": "إيد ايد حيطة", "مدرسة": "لغات بنات ولاد",
    "كلية": "طب هندسة تجارة حقوق آداب اداب علوم صيدلة إعلام اعلام", "شركة": "سياحة تأمين",
    "عربية": "إسعاف اسعاف نقل مطافي بوليس", "قلة": "أدب ادب ذوق حيلة", "مية": "ورد معدنية",
    "علبة": "كبريت", "بدلة": "رقص", "حفلة": "عيد", "عيد": "ميلاد", "كرة": "قدم سلة", "كورة": "قدم",
    "صلاة": "الجمعة العيد الفجر الضهر العصر المغرب العشا", "دقيقة": "واحدة",
}
COLLOCATIONS = {k: frozenset(v.split()) for k, v in COLLOCATIONS.items()} | {"دقيقة": frozenset()}
# kin and people with a possessive (عربية بابا, شقة أخويا, مدرسة ابني)
KIN = frozenset("""
بابا ماما مامي أبويا ابويا أمي امي أخويا اخويا أختي اختي ابني إبني بنتي جوزي مراتي جدي جدتي
تيتة تيته جدو عمو عمي عمتي خالي خالتي خالو خالتو مامتي مامته مامتها مامتك ابنه ابنها ابنك بنته
بنتها بنتك أخوه اخوه أخوها اخوها أخوك اخوك أخته اخته أختها اختها أختك اختك جوزها جوزك مراته
مراتك أبوه ابوه أبوها ابوها أبوك ابوك أمه امه أمها امها أمك امك صاحبي صاحبتي صاحبه صاحبها صاحبك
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
الخميس الجمعة الجمعه السبت الحد الأحد الاحد الاتنين التلات التلاتاء الأربع الاربع الأربعاء
الاربعاء الفجر الضهر
النهارده النهاردة النهارد الصبح الضهر العصر المغرب الليلة الليله السنة السنه الأول الاول
التاني الآخر الاخر الحمد الآن الان البارح امبارح البارحة اللي الي اللى الأيام الايام
""".split())


_DAY_NAMES = frozenset("""
السبت الحد الأحد الاحد الاتنين التلات الثلاثاء التلاتاء الأربع الاربع الأربعاء الاربعاء الخميس الجمعة الجمعه
سبت حد أحد اتنين تلات أربع خميس جمعة جمعه
""".split())


def _bare(w):
    return _HARAKAT.sub("", w)


def _definite(w):
    return re.match(r"^(?:و|ف)?(?:ب|ك|ل)?(?:ال|لل)", w) is not None


# adjectival construct: a feminine adjective + a definite noun of the body /
# manners (قليلة الأدب ʔaliːlit ʔilʔadab, طويلة الإيد, خفيفة الدم)
ADJ_HEADS = frozenset("""
قليلة قليله طويلة طويله قصيرة قصيره خفيفة خفيفه تقيلة تقيله حلوة حلوه وحشة وحشه كتيرة كتيره
ضعيفة ضعيفه قوية قويه عريضة واسعة واسعه ضيقة ضيقه سريعة سريعه بطيئة طيبة طيبه
""".split())
ADJ_PARTNERS = frozenset("""
الأدب الادب الذوق الإيد الايد اللسان الدم الحيلة الحيله الأصل الاصل الكلام الروح العقل البال
القلب الشخصية الشخصيه الصبر النفس الوش الشعر الملامح الضمير الفهم الحظ الكلام المخ
""".split())


def _is_adjective(n, lex=None):
    """A word that is an adjective / participle (the ة-noun before it is not
    in construct: عربية حمرا, كمية كبيرة, مرة واحدة)."""
    from .gender import MASC_ADJ, _EVALUATIVE
    from .lexicon import ADJF, ADJM, ADJP, NOUN, NPOSS
    n0 = re.sub(r"^(?:و|ف)", "", n) if len(n) > 4 else n
    if n0 in _EVALUATIVE or n0 in MASC_ADJ or n0 in ORDINAL_ADJ:
        return True
    if lex is not None and (lex.tag(n0) & (ADJF | ADJM | ADJP) or n0 in lex.adjectives):
        return True
    # فعلانة / مفعولة shapes (and plural -ين); not the nisba -ية (مية, عربية
    # are nouns as often), which the lexicon decides
    if re.match(r"^(?:[^\s]{2,}ان[ةه]|م[^\s]{2,}[ةه]|[^\s]{2,}ين)$", n0) and not (
            lex is not None and lex.tag(n0) & (NOUN | NPOSS)):
        return True
    return False


ORDINAL_ADJ = frozenset("""
تانية تانيه تالتة رابعة خامسة أولى اولى أخيرة اخيرة واحدة واحده تانيين حمرا خضرا زرقا صفرا سودا
بيضا سادة ساده ساقعة سخنة مشوية مقلية محشية مسلوقة طازة طازه
""".split())


# words that follow a noun without being its genitive: adverbs, prepositional
# pronouns, evaluatives, copulas (حلقة عندي, كورة أصلاً, حلقة تحفة, بطولة كنا)
NOT_PARTNER = frozenset("""
أصلا أصلاً اصلا اصلاً دلوقتي دلوقت هنا هناك مؤخرا مؤخرًا مؤخراً حوالي تقريبا تقريبًا تقريباً
عندي عندك عنده عندها عندنا عندهم عندكم معايا معاك معاه معاها معانا معاهم معاكم منهم منه منها منك
مني منا قدام قدامي قدامك ورايا جنبي تحفة زفت رائعة رايعة رهيبة جامدة إلا الا كنا كان كانت كانوا
محدش مافيش مفيش مافيهاش فيها فيه فيهم إننا إنه إنها إنهم انه انها اننا لسه خالص أوي اوي قوي جدا جدًا
كده كدا بقى برضه برضو كمان تاني ليه ليها ليهم لينا ليا ليك
""".split())


_ELATIVES = frozenset("""
أحسن احسن أهم اهم أعلى اعلى أقل اقل أكتر اكتر أكبر اكبر أصغر اصغر أسوأ اسوأ أسوء أوسخ أجمل اجمل أحلى احلى
أغلى اغلى أرخص ارخص أسرع اسرع أقوى اقوى أضعف اضعف أطول اطول أقصر اقصر أبعد ابعد أقرب اقرب أنضف أوضح اوضح
أسهل اسهل أصعب اصعب أخطر اخطر أذكى أشطر أفضل افضل أقدم اقدم أحدث احدث أتقل أخف أوحش اوحش أجدد
""".split())


def _bad_partner(n, lex):
    """n cannot be the genitive of a head: an adverb / pronoun word, an
    elative (أحسن أهم أعلى), a verb form other than the bare 3ms (which is
    its own verbal noun: قصة شعر, ماكينة طحن)."""
    from .gender import _VERB_TAGS
    from .lexicon import P3MS
    if n in NOT_PARTNER or n in _ELATIVES:
        return True
    if re.search("[ةه]$", n):
        return False                # (حتة حنية: a ة-noun, whatever its letters)
    if lex is not None and lex.is_ambiguous(n) and lex.voice_is_other(n):
        return False                # حصة عربي: the voice's word is the adjective
    if lex is not None and lex.tag(n) & (_VERB_TAGS & ~P3MS):
        return True
    return verb_person(n, lex) not in (None, "3ms")


def construct_state(units, lex=None):
    """Rule 2 on one clause, in place."""
    from .lexicon import NPOSS, NOUN
    for i in range(len(units) - 1):
        u, nxt = units[i], units[i + 1]
        if u.fixed or not u.ipa or not nxt.ipa:
            continue
        w = _bare(u.text)
        adj_cx = w in ADJ_HEADS and i + 1 < len(units) and _bare(units[i + 1].text) in ADJ_PARTNERS
        if not re.search(r"[ةه]$", w) or len(w) < 3 or _definite(w) or (w in NOT_NOUN and not adj_cx) \
                or " " in w:
            continue                    # (a lexicon phrase -- كل سنة -- is not a head)
        last = u.ipa[-1]
        aah = bool(re.search(r"[aɑ]ːh$", last)) and w.endswith("ة")   # صلاة, حياة: -aːt in construct
        if not aah and (not re.search(r"[aɑ]$", last) or re.search(r"[aɑ]ː$", last)):
            continue
        if w.endswith("ه") and (len(w) <= 3 or _VERB_PREFIX.match(w)):
            continue                    # هيجيله, لسه: ه is the 3ms suffix or part of a particle
        prev = _bare(units[i - 1].text) if i else ""
        elative = _ELATIVE.match(prev) and not (lex is not None and (lex.is_ambiguous(prev) or lex.tag(prev)))
        if prev in PREDICATE_BEFORE or prev in QUANT_BEFORE or elative or \
                (prev, w) in IDIOMS or prev == "يا":
            continue                    # أهم حاجة الناس, كل حاجة, على فكرة الموضوع, يا حلوة
        n = _bare(nxt.text)
        if w in ("شوية", "شويه") and prev and (verb_person(prev, lex) or prev in _VERBISH) and (
                nxt.fixed or n.startswith("ال") or n in FUNCTION or _is_adjective(n, lex)
                or verb_person(n, lex) or (lex is not None and lex.is_ambiguous(n))):
            continue                    # استنى شوية الأكل يخلص: شوية is an adverb
                                        # (اشربي شوية مية: before a bare noun, a measure)
        w0 = w[1:] if w[:1] in "وف" and len(w) > 4 else w
        if pron_person(n) or n in FUNCTION or (n[:1] == "و" and len(n) > 2 and n not in KIN):
            continue                    # كل سنة وانتي طيبة: a pronoun, و ... is no partner
        nn = _bare(units[i + 2].text) if i + 2 < len(units) else ""
        if nxt.fixed:
            ok = (not nxt.numeric and (w0 in PARTNERS or nxt.prefix == "ال")) or \
                (nxt.numeric and not nxt.prefix and w0 in NUMBER_HEADS)
        elif n in ("الساعة", "الساعه") and (i + 2 < len(units) and units[i + 2].numeric
                                            or nn in DEF_ADVERBS):
            ok = False                  # حصة الساعة 3: a time adverbial, no partner
        elif n in ("يوم", "ليلة", "ليله", "صباح", "بكرة", "بكره", "امبارح", "إمبارح") and (
                not nn or nn in DEF_ADVERBS or nn in _DAY_NAMES or n not in ("يوم", "ليلة", "ليله", "صباح")):
            ok = False                  # عزومة يوم الخميس, حفلة بكرة: a time adverbial
        elif n.startswith("ال") and n not in DEF_ADVERBS:
            # an adjective head only in the fixed adjectival constructs
            # (قليلة الأدب, طويلة الإيد)
            ok = w0 not in NOT_NOUN or w0 in ADJ_HEADS and n in ADJ_PARTNERS
        elif n in PLACES or ((n in FEMALE_NAMES or n in MALE_NAMES) and n not in NAME_WORDS):
            ok = True
        elif n in COLLOCATIONS.get(w0, ()) or n in KIN:
            ok = True
        elif lex is not None and lex.tag(n) & NPOSS and not _is_adjective(n, lex):
            ok = True                   # صورة بنتي, شقة صاحبي
        elif w0 in PARTNERS:
            ok = n not in FUNCTION and len(n) >= 2 and not n.startswith(("و", "ف")) \
                and not _is_adjective(n, lex) and not _bad_partner(n, lex)
        elif w0 in TYPE_HEADS:
            # حصة رسم, تورتة شوكولاتة, هدية عيد ميلاد: a head naming a kind of
            # thing before a bare noun that is not an adjective or a verb
            # (a masculine adjective cannot agree with the feminine head: حصة
            # عربي is the Arabic lesson; a bare 3ms lemma is its noun here: حصة رسم)
            ok = len(n) >= 2 and not n.startswith(("و", "ف", "ب", "ل")) \
                and (not _is_adjective(n, lex) or re.search("ي$", n) and not re.search("[ةه]$", n)) \
                and not re.search("(?:ية|يه|ين)$", n) and verb_person(n, lex) in (None, "3ms") \
                and not (lex is not None and lex.is_ambiguous(n) and not lex.voice_is_other(n)
                         and (lex.default_kind(n) or ("",))[0] in ("perf", "impf", "imp")) \
                and n not in DEF_ADVERBS and not _bad_partner(n, lex)
        else:
            ok = False
        if ok and aah:
            u.ipa[-1] = last[:-1] + "t"          # صلاة الجمعة sɑlɑːt, حياة الناس ħajaːt
        elif ok:
            # -it; -et after ħ / ʕ or an emphatic, as the voice writes the
            # possessed form (جامعتي ɡamʕeti, شنطتي ʃɑnteti, شركتنا ʃirkitna)
            low = re.search(r"[ħʕ][aɑ]$", last) or re.search("[صضطظ][ةه]$", w)
            u.ipa[-1] = last[:-1] + ("et" if low else "it")


# written numerals 3-10, long and short (construct) forms
_NUMERAL = {}
for _n, _forms in {3: "تلاتة تلاته ثلاثة تلات ثلاث", 4: "أربعة اربعة أربعه اربعه أربع اربع",
                   5: "خمسة خمسه خمس", 6: "ستة سته ست", 7: "سبعة سبعه سبع",
                   8: "تمانية تمانيه تمنية تمن تماني", 9: "تسعة تسعه تسع",
                   10: "عشرة عشره عشر"}.items():
    for _f in _forms.split():
        _NUMERAL[_f] = _n
_SHORT_NUMERAL = frozenset("تلات ثلاث أربع اربع خمس ست سبع تمن تماني تسع عشر".split())
# the counted nouns that take t- after a numeral 3-10 (تلات تيام, خمس تلاف, ست تشهر)
_T_NOUNS = {"أيام": "tijjaːm", "ايام": "tijjaːm", "إيام": "tijjaːm", "آلاف": "talaːf",
            "الاف": "talaːf", "ألاف": "talaːf", "تيام": "tijjaːm", "شهور": "tuʃhur"}
# written hundreds: the voice reads خمسمية xamsamijja; Cairene xumsumijja
_HUNDRED_WORDS = {"تلتمية": "tultumijja", "تلتميه": "tultumijja", "ربعمية": "rubʕumijja",
                  "ربعميه": "rubʕumijja", "خمسمية": "xumsumijja", "خمسميه": "xumsumijja",
                  "ستمية": "suttumijja", "ستميه": "suttumijja", "سبعمية": "subʕumijja",
                  "سبعميه": "subʕumijja", "تمنمية": "tumnumijja", "تمنميه": "tumnumijja",
                  "تسعمية": "tusʕumijja", "تسعميه": "tusʕumijja"}


def numerals(units):
    """Written numerals on one clause, in place: the hundreds (خمسمية
    xumsumijja); a numeral 3-10 before أيام / آلاف / شهور takes the construct
    form and the noun its t- (تلاتة أيام talat tijjaːm, خمس شهور xamas
    tuʃhur); the short form خمس is xamas before a noun."""
    from .numbers import CONSTRUCT
    for i, u in enumerate(units):
        if u.fixed or len(u.ipa) != 1:
            continue
        w = _bare(u.text)
        w0 = w[1:] if w[:1] == "و" and w[1:] in _HUNDRED_WORDS else w
        if w0 in _HUNDRED_WORDS:
            conj = re.match(r"^w[iuo]", u.ipa[0]) if w0 != w else None
            u.ipa = [(conj.group() if conj else "") + _HUNDRED_WORDS[w0]]
            continue
        if w not in _NUMERAL or i + 1 >= len(units):
            continue
        nxt = units[i + 1]
        if nxt.fixed or len(nxt.ipa) != 1:
            continue
        n = _bare(nxt.text)
        if n in _T_NOUNS:
            u.ipa = [CONSTRUCT[_NUMERAL[w]]]
            nxt.ipa = [_T_NOUNS[n]]
        elif w in ("خمس",) and len(n) >= 3 and not n.startswith("ال") and n not in FUNCTION:
            u.ipa = [CONSTRUCT[5]]


# ولا: walla "or" (questions, alternatives: شاي ولا قهوة؟, ولا إيه) -- wala only
# "nor / not even" after a negation in its clause (لا ده ولا ده, مش عايز ده
# ولا ده) or before حاجة / حد / مرة ... (ولا حاجة, ولا يهمك)
_WALA = frozenset("ولا ولّا وَلا وَلَا".split())
_NEG = frozenset("""
لا ما مش مفيش مافيش مافيش محدش ماحدش بلاش مبقاش مابقاش ولا لأ لاء مكانش ماكانش مكنش
""".split())
_WALA_NEXT = frozenset("""
حاجة حاجه حد واحد واحدة واحده مرة مره كلمة كلمه يهمك يهمكيش يهمكوا يوم أي اي كأن كإن
لحظة لحظه ثانية ثانيه دقيقة دقيقه نص ربع جنيه مليم قرش
""".split())


def walla(units):
    """ولا on one clause, in place: walla unless it negates (the v4 voice
    says walla by default since bd1ff110; earlier, wala)."""
    words = [_bare(u.text) for u in units]
    for i, u in enumerate(units):
        if u.fixed or len(u.ipa) != 1 or words[i] not in ("ولا",) and _bare(u.text) not in _WALA:
            continue
        nxt = words[i + 1] if i + 1 < len(words) else ""
        if nxt in ("لأ", "لا", "لاء", "إيه", "ايه", "أيه"):
            u.ipa = ["walla"]           # ... ولا لأ؟ / ولا إيه: "or not", "or what"
            continue
        neg = nxt in _WALA_NEXT or any(
            w in _NEG or (len(w) >= 4 and w[0] == "م" and w.endswith("ش") and not w.endswith("يش") and w != "مش")
            or (len(w) >= 5 and w.startswith(("م", "ما")) and w.endswith("ش"))
            for w in words[:i])
        u.ipa = ["wala" if neg else "walla"]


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
            # after a consonant the article keeps its vowel but, inside the
            # phrase, not the glottal of its hamzat al-waṣl (min ilbeːt)
            if placement != "off" and re.match(r"^ʔ[ie]", u.ipa[0]):
                u.ipa[0] = u.ipa[0][1:]
            continue
        m = _ARTICLE.match(u.ipa[0])
        if not m or not m.group(3):
            continue
        cons = m.group(2) or "l"
        rest = m.group(3) if m.group(2) is None else cons + m.group(3)
        if re.match(r"[" + V + r"]", rest) and not _WASL.match(rest):
            rest = "ʔ" + rest          # a vowel-initial host keeps its glottal
            # (not a hamzat-al-waṣl host, i + a cluster: في الامتحان fi limtiħaːn,
            # as the voice reads للامتحان lilimtiħaːn)
        if placement == "previous":
            prev.ipa[-1] = prev.ipa[-1] + cons          # fil beːt, fiʃ ʃaːriʕ
            u.ipa[0] = rest
        else:
            u.ipa[0] = cons + rest                       # fi lbeːt, fi ʃʃaːriʕ


_WASL = re.compile(r"^[ie][^" + V + r"ːˈˌʔ][^" + V + r"ːˈˌ]")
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
