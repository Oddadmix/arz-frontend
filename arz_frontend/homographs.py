"""Homographs: one undiacritized spelling, two common Cairene readings, and
only the sentence tells which one is meant.

espeak gives every spelling one reading (the voice's default). This pass,
run over a whole sentence before the gender pass (:func:`senses`), switches
a word to its other reading when a cue around it asks for it, the way
:func:`arz_frontend.gender.word_senses` does for مية / حمام / الضهر. Each
rule is narrow on purpose: with no cue, or a cue for both readings, the
default stands. The readings were chosen from the TTS corpus (24k Cairene
sentences), its frequent spellings read in their sentences:

* نفسي / نفسك / نفسه ... is nafs- "self" (لازم تخلي بالك من نفسك) or nifs-
  "the wish" (نفسي أسافر, كان نفسي أشوفك, اللي نفسك فيه); نفس is nafas
  "breath" after خد / آخد (خد نفس);
* عمر is the name ʕomar (يا عمر, عمر خالد: ~95% of the corpus), the noun
  ʕomr "life, age" only in عمر ما "never" and after طول / من / آخر ...;
* فرق / الفرق is farʔ "difference" or firaʔ "teams" (تلات فرق, فرق قوية,
  الفرق الكبيرة بتلعب: a number, an elative, a feminine adjective or a
  feminine verb);
* دقيقة is diʔiːʔa "minute" (the voice: daʔiːʔa "precise"), دقيق diʔiːʔ
  "flour"; the adjective after a feminine / plural noun or before جدا;
* noun vs Form I perfect (كتب kutub / katab, لعب leʕb / leʕeb, درس dars /
  daras, تعب taʕab / teʕeb ...): the noun after a preposition, a quantifier
  or a noun it is the complement of (عربية نقل, طريقة لعب, سوء فهم) and
  before an adjective; the verb after a subject pronoun, اللي, لما, لو, ما
  or a name, and before a pronoun object of a preposition (زعل مني);
* a few more with one sharp cue each: جد gadd "serious" (بكلمك جد), حس
  ħass "felt" (حس إن), قدر الله ʔaddar, علم مصر ʕalam "flag", عيش حياتك
  ʕiːʃ, مقدم البرنامج muʔaddim, منظم الرحلة munazzim, حسن الحظ ħusn,
  حكم الماتش / الحكم على, بيت شعر ʃiʕr, لما صحي sˤiħi, كل سبت sabt,
  يا مني muna, لما بص basˤsˤ, قلب عليه ʔalab.

A rule rewrites the voice's IPA (stress already stripped at this stage); a
rewrite that does not find the voice's default reading in the IPA (another
lexicon row, an unexpected spelling) leaves the word alone.
"""

import re

_HARAKA = re.compile("[\u064B-\u0652]")

# ── shared cue sets ─────────────────────────────────────────────────────────
PREP = frozenset("""
في فى من على علي عن مع زي زى بعد قبل بدون غير لحد جنب ورا قدام تحت فوق جوه بين وفي ومن وعلى ومع وزي
بـ لـ
""".split())
# before a word, these make it a noun (a preposition, a quantifier, an
# existential, a construct head that takes a verbal noun)
NOUN_SLOT = PREP | frozenset("""
فيه مفيش مافيش أي اي كل وكل شوية بلاش ولا عندي عنده عندها عندك عندنا عندهم عندكم بسبب
طريقة طريقه أسلوب اسلوب نوع وسيلة وسائل عربية عربيه عربيات مصدر مصادر سوء حركة شركة شركات
تكلفة عملية بتاع بتاعة كتير أكتر اكتر بطل بطلي بطلوا
""".split())
# before a perfect: its subject or a conjunction (the verb reading)
VERB_SLOT = frozenset("""
هو وهو فهو اللي واللي لما ولما لو ولو إنه انه لإنه لانه لأنه عشان علشان مين حد محدش ما
وبعدين فجأة وفجأة الراجل الولد العيل الواد
""".split()) - {"عشان", "علشان"}
# after a perfect: a pronoun object of a preposition, a complement clause
VERB_NEXT = frozenset("""
وقال وقالي وقاله إن إنه انه ان أن إنها انها إني اني إنك انك منه منها مني منك منهم منكم
عليه عليها عليا علينا عليك عليكي عليهم معايا معاه معاها معانا معاهم معاك لي ليا له لها لنا لهم
""".split())
ADVERBS = frozenset("""
كتير قوي أوي اوي جدا جداً خالص بسرعة شوية كمان بقى برضه تاني دلوقتي النهارده امبارح كويس حلو جامد وحش
عادي صح غلط تمام
""".split())
# words with which a following ـسي / ـسك ... is a reflexive object (لقيت نفسي)
SUBJ_PRON = frozenset("""
أنا انا وأنا وانا فأنا إنت انت أنت وانت وإنت إنتي انتي وانتي هو هي وهو وهي إحنا احنا واحنا وإحنا
هما همه وهما إنتو انتو
""".split())
DESIRE_PREV = SUBJ_PRON | frozenset("""
كان كانت كنت كنا كانوا كنتي وكان وكنت يكون بقى بقيت بس والله فعلا فعلاً بجد اللي واللي لو ولو
رب لسه دايما دايمًا مش ومش كمان برضه ياما أوي قوي حاجة حاجه
""".split())
_ELATIVE = frozenset("""
أقوى اقوى أكبر اكبر أهم اهم أصعب اصعب أحسن احسن أضعف اضعف أفضل افضل أغلب اغلب معظم بعض باقي أشهر
اشهر أكتر اكتر أقل اقل أغنى أعظم كل
""".split())
_NUMBER = frozenset("""
تلات تلاتة اتنين أربع اربع أربعة خمس خمسة ست ستة سبع سبعة تمن تمانية تسع تسعة عشر عشرة كام عدة
تلاته أربعه خمسه سته سبعه
""".split())
_ELATIVES_NOT_IMPF = frozenset("""
أكتر اكتر أحسن احسن أكبر اكبر أقل اقل أصغر اصغر أول اول أبدا ابدا أهم اهم أجمل أسرع أخيرا أصلا
أكيد اكيد أهو اهو أوي اوي أيوه أبو أخو أمي أبويا أهلا أصل إيه ايه إن ان إنه إني إنك إنها يعني يلا يا ياريت تقريبا تحت تاني تالت تمام
""".split())
_BE = frozenset("يكون تكون أكون اكون نكون يبقى تبقى أبقى ابقى نبقى يبقوا يكونوا".split())


def _strip_wa(w):
    return w[1:] if len(w) > 3 and w[0] in "وف" else w


def bare_imperfect(w, lex=None):
    """A bare (subjunctive) imperfect: أسافر, يجي, تتجوز, نكسب (not بـ / هـ,
    not و + a verb: ماسك نفسه وياخد)."""
    from .lexicon import P1S, P3MS, P23, PPL, P2FS, NOUN, NPOSS, ADJF, ADJM, ADJP
    if w in _BE:
        return True
    if not re.match("^[أاينت][\u0621-\u064A]{2,}$", w) or w in _ELATIVES_NOT_IMPF \
            or re.search("(?:ة|ا|ية|ين|ات|يا)$", w) and not w.endswith(("وا",)):
        return False
    from .gender import _NOT_IMPF
    if w in _NOT_IMPF:
        return False
    if lex is not None:
        if lex.is_ambiguous(w):
            kind = lex.default_kind(w)
            return bool(kind) and kind[0] == "impf"
        m = lex.tag(w)
        if m & (NOUN | NPOSS | ADJF | ADJM | ADJP):
            return False
        if w[0] == "ا":                 # اروح (a bare-alef 1s), not the perfect ابتدى
            return bool(m & P1S) and not m & P3MS
        if m & (P1S | P23 | PPL | P2FS) or m & P3MS and w[0] == "ي":
            return True
        if m:
            return False
    return w[0] in "ينتأ" and len(w) >= 3


# participles and verbs that take نفسـ as their object (ماسك نفسه, حطيت نفسي)
REFL_PREV = frozenset("""
ماسك ماسكة شايف شايفة شايفين عامل عاملة عاملين فاكر فاكرة فاكرين حاسس حاسة لاقي لاقية سايب سايبة
مخلي مدي مهيأ مجهز حاطط حاطة واخد واخدة ملزم مقنع لقيت لقى لقت لقينا حطيت حط حطت عدل عدّل
""".split())


def _is_verb(w, lex=None):
    from .gender import verb_person, _NOT_IMPF
    from .lexicon import P1S, P3MS, P23, PPL, P2FS, P3FS, NOUN, NPOSS
    if not w or w in PREP or w in SUBJ_PRON:
        return False
    if w in REFL_PREV or _strip_wa(w) in REFL_PREV:
        return True
    if verb_person(w, lex):
        return True
    if lex is not None:
        if lex.is_ambiguous(w):
            kind = lex.default_kind(w)
            if kind and kind[0] in ("perf", "impf", "imp"):
                return True
        m = lex.tag(w)
        if m & (P1S | P3MS | P23 | PPL | P2FS | P3FS) and not m & (NOUN | NPOSS):
            return True
    if w.startswith(("ال", "وال")) or w in _NOT_IMPF or w in _ELATIVES_NOT_IMPF:
        return False
    if w.endswith("يت") and len(w) >= 4 or bare_imperfect(w, lex) or bare_imperfect(_strip_wa(w), lex):
        return True                     # حطيت, لقيت, خليت; يلاقوا
    return bool(re.match("^(?:و|ف)?(?:م|ما)?(?:ب|ه|ح)[يتنأ][\u0621-\u064A]{2,}$", w))


def _sub(ipa, old, new):
    """Rewrite the stem reading old -> new at the end of the word (after a
    و / ف proclitic or the article); None when the voice said otherwise."""
    m = re.search("(" + old + ")$", ipa)
    if not m:
        return None
    return ipa[:m.start()] + new


# ── noun vs Form I perfect ──────────────────────────────────────────────────
# spelling -> (noun IPA, verb IPA, default, next-word verb cues on); the
# default with no cue: "v" / "n" keep the voice's reading, "N" is the noun
# even where the voice says the verb (درس: 15 of 19 corpus tokens are dars)
NOUN_VERB = {
    "كتب": ("kutub", "katab", "v", True),
    "لعب": ("leʕb", "leʕeb", "v", True),
    "نقل": ("naʔl", "naʔal", "v", False),
    "جمع": ("ɡamʕ", "ɡamaʕ", "v", False),
    "فهم": ("fahm", "fihim", "v", True),
    "شرب": ("ʃurb", "ʃirib", "v", True),
    "لبس": ("libs", "libis", "v", True),
    "سمع": ("samʕ", "simeʕ", "v", True),
    "ضحك": ("deħk", "deħek", "v", True),
    "جري": ("ɡari", "ɡiri", "v", True),
    "مشي": ("maʃi", "miʃi", "v", True),
    "قفل": ("ʔifl", "ʔafal", "v", True),
    "رسم": ("rasm", "rasam", "v", True),
    "درس": ("dars", "daras", "N", False),
    "تعب": ("taʕab", "teʕeb", "N", True),
    "زعل": ("zaʕal", "zeʕel", "N", True),
    "حب": ("ħobb", "ħabb", "n", False),
    "فكر": ("fikr", "fakkar", "n", False),
    "أكل": ("ʔakl", "ʔakal", "n", False),
    "قلق": ("ʔalaʔ", "ʔiliʔ", "n", False),
    "حزن": ("ħozn", "ħezin", "n", True),
    "صور": ("sowɑr", "sɑwwɑr", "n", False),
}
# a noun before these is their construct head, not a subject (بيت شعر)
_NOUN_NEXT_ADJ_NOT = ADVERBS | frozenset("زي مع في من على عن".split())


_COMMON_ADJ = frozenset("""
شيك رياضي جديد قديم خفيف تقيل غالي رخيص بيتي صحي عالي واطي طويل قصير نضيف بسيط هستيري عامي
""".split())


def _adjective_after(nxt, lex):
    """An adjective the lexicon knows (لبس جديد, أكل إنجليزي), not an adverb
    and not a shape guess (سنين, ماتشين, بحرية are no adjectives here)."""
    from .gender import MASC_ADJ, _EVALUATIVE
    from .lexicon import ADJF, ADJM, ADJP
    if not nxt or nxt in _NOUN_NEXT_ADJ_NOT or nxt.startswith(("ال", "ب", "ل")):
        return False
    if nxt in MASC_ADJ or nxt in _EVALUATIVE or nxt in _COMMON_ADJ:
        return True
    return lex is not None and bool(lex.tag(nxt) & (ADJF | ADJM | ADJP)) and not _is_verb(nxt, lex)


# verbs of a state: تعب من الشغل, زعل قوي
_STATE_NEXT = frozenset("من على عليا عليه قوي أوي اوي جدا".split())


def _verb_cue(w0, prev, nxt, lex, next_cues):
    from .gender import MALE_NAMES, pron_person
    if prev in VERB_SLOT or pron_person(prev) == "3ms" or prev in MALE_NAMES:
        return True
    if w0 in ("تعب", "زعل") and nxt in _STATE_NEXT:
        return True
    return next_cues and nxt in VERB_NEXT


def _noun_verb(w, ipa, prev, nxt, lex):
    w0 = _strip_wa(w) if _strip_wa(w) in NOUN_VERB else w
    noun, verb, default, next_cues = NOUN_VERB[w0]
    # a preposition / quantifier before it wins; then, for a word the voice
    # reads as a verb, the subject before it (الراجل لعب كويس) over an
    # adjective after it; for a noun the adjective wins (هو أكل إنجليزي)
    adj = _adjective_after(nxt, lex) or nxt in ("ده", "دي", "دا")
    if prev in NOUN_SLOT:
        n_cue, v_cue = True, False
    elif default != "v" and adj:
        n_cue, v_cue = True, False
    else:
        v_cue = _verb_cue(w0, prev, nxt, lex, next_cues)
        n_cue = not v_cue and adj
    if w0 == "حب" and not n_cue and bare_imperfect(nxt, lex) and not nxt.startswith("أ"):
        v_cue = True                    # لو حب يجي, نجار حب يدي بنته
    want = "n" if n_cue else "v" if v_cue else "n" if default == "N" else None
    if want is None:
        return None
    if want == "n":
        return _sub(ipa, verb, noun)
    return _sub(ipa, noun, verb)


# ── the rules ───────────────────────────────────────────────────────────────
_NAFS = re.compile("^(?:و|ف)?نفس(ي|ك|ه|ها|نا|كم|كو|هم)$")
_TAKE = frozenset("خد خدي خدوا آخد اخد ناخد ياخد تاخد بياخد باخد بتاخد هاخد هتاخد نخد واخد واخدة أخد اخدت أخدت".split())
_FIH = frozenset("فيه فيها فيهم فيك فيكي فيكم".split())
_OMR_PREV = frozenset("طول وطول من في على آخر اخر باقي بقية نص قد طوال".split())
_OMR_NEXT = frozenset("ما ماهو الإنسان الانسان الواحد طويل مديد".split())
_TEAMS_NEXT_NOT = frozenset("بين بينك بيني بينه بينها بينهم بيننا بينكم كبير ده دا".split())
_DIFF_FEM_HEADS = frozenset("السرعة القوة الخبرة الجودة الإمكانيات الامكانيات".split())
_MINUTE_PREV = frozenset("""
آخر اخر أول اول كام نص ربع كل في من لحد بعد قبل خلال حوالي لمدة مدة استنى استني ثانية ثواني دقيقة ساعة
""".split())
_PRECISE_NEXT = frozenset("جدا جداً أوي اوي قوي أكتر اكتر ومظبوطة".split())
_PRECISE_PREV = frozenset("""
بطريقة بصورة بصوره بشكل مش مشكلة معلومات حسابات تفاصيل أرقام ارقام بيانات نتايج نتائج إجابة إجابات
عملية عمليات ملاحظة ملاحظات دقيقة
""".split())
_FLOUR_NOT = frozenset("بشكل أكون اكون يكون تكون نكون مش جدا".split())
_SERIOUS_NEXT = frozenset("يا ولا قوي أوي اوي جدا علشان عشان بقى خالص كده ولا وأنا وانا".split())
_FLAG_PREV = frozenset("رفع رفعوا رافع رافعين شايل شايلين ألوان الوان بألوان بالوان لون".split())
_FLAG_NEXT = frozenset("""
مصر البلد المغرب ألمانيا المانيا فلسطين السعودية الجزائر تونس العراق سوريا لبنان الأردن الاردن
قطر الإمارات الامارات فرنسا إنجلترا انجلترا أمريكا امريكا الدولة النادي الأهلي الاهلي الزمالك
""".split())
_LIFE = frozenset("حياتك حياتها حياته حياتي حياتكم حياتنا لحظتك اللحظة يومك".split())
_PRESENTER_NEXT = frozenset("له لها ليه ليها ليك ليكي لنا لينا ليهم لهم شكوى عرض طلب".split())
_HUSN_NEXT = frozenset("الحظ النية النيه نية نيته نيتها نيتك الخلق الظن التصرف الاختيار الاستماع الجوار".split())
_REFEREE_NEXT = frozenset("""
الماتش المباراة الراية الرايه اللقاء الفيديو الساحة ساحة مساعد دولي أجنبي اجنبي مصري المقابلة
""".split())
_POETRY_PREV = frozenset("بيت بيوت إلقاء القاء ديوان دواوين قصيدة يكتب بيكتب بيكتبوا بتكتب كتب يقول بيقول شاعر أبيات ابيات درس".split())
_POETRY_NEXT = frozenset("عامي حر عربي جاهلي".split())
_WOKE_PREV = frozenset("لما ولما هو وهو اللي ما أول بعد".split())
_SAT_PREV = frozenset("كل يوم لحد من للسبت".split())
_SAT_NEXT = frozenset("الجاي اللي الصبح بالليل".split())
_PRON_ALA = frozenset("عليه عليها عليهم علينا عليا عليك عليكي عليكم".split())


def _sense(i, seq, words, lex):
    w, raw, ipa, c = seq[i]
    if _HARAKA.search(raw):
        return None                     # the writer chose the reading (فكّر, مشِي, وشُرب)
    n = len(seq)
    prev = words[i - 1] if i and seq[i - 1][3] == c else ""
    prev2 = words[i - 2] if i > 1 and seq[i - 2][3] == c else ""
    nxt = words[i + 1] if i + 1 < n and seq[i + 1][3] == c else ""
    nxt2 = words[i + 2] if i + 2 < n and seq[i + 2][3] == c else ""
    prev_num = bool(i) and seq[i - 1][3] == c and seq[i - 1][2] is None
    nxt_num = i + 1 < n and seq[i + 1][3] == c and seq[i + 1][2] is None
    w0 = _strip_wa(w)

    m = _NAFS.match(w)
    if m:
        # nifs- "the wish": before the subjunctive (نفسي أسافر), before the
        # resumptive فيه (اللي نفسك فيه), after كان / a subject (كان نفسي
        # في); never after a preposition or a verb (من نفسك, لقيت نفسي)
        if prev in PREP or (_is_verb(prev, lex) and prev not in DESIRE_PREV) or \
                re.match("^(?:و|ف)?ال", prev) and prev not in ("اللي", "الي", "اللى", "واللي"):
            return None
        desire = bare_imperfect(nxt, lex) \
            or (nxt in _FIH and not nxt2.startswith("ال")) \
            or (nxt == "في" and (not prev or prev in DESIRE_PREV) and nxt2 in ("إيه", "ايه", "حاجة", "حاجه", "")) \
            or (nxt == "في" and prev in ("كان", "كانت", "كنت", "رب"))
        if desire and re.search("nafs[a-zɑː]*$", ipa):
            return re.sub("nafs([a-zɑː]*)$", r"nifs\1", ipa)
        return None
    if w0 == "نفس" and prev in _TAKE and not nxt.startswith("ال") and not nxt_num:
        return _sub(ipa, "nafs", "nafas")
    if w0 == "عمر":
        if nxt in _OMR_NEXT or prev in _OMR_PREV or nxt_num:
            return None                                     # ʕomr "life"
        return _sub(ipa, "ʕomr", "ʕomar")
    if w0 in ("فرق", "الفرق", "للفرق", "بالفرق", "فالفرق"):
        definite = w0 != "فرق"
        if nxt in _TEAMS_NEXT_NOT or nxt2 in ("بين", "بينهم"):
            return None
        fem = re.match("^[ء-ي]{2,}(?:ة|ه|ية|يه)$", nxt) and nxt not in ("فيه", "عليه", "منه", "ليه", "إنه", "انه")
        if definite:
            teams = (nxt.startswith("ال") and fem and nxt not in _DIFF_FEM_HEADS) \
                or nxt in ("دي", "دول", "كلها", "نفسها", "بتاعتنا") \
                or re.match("^(?:بت|هت|مابت)[ء-ي]{2,}$", nxt) \
                or (nxt == "اللي" and re.match("^(?:بت|هت|ت)[ء-ي]{2,}$", nxt2)) \
                or prev in _ELATIVE or prev in ("كل", "وكل", "باقي", "بقية")
        else:
            teams = (fem and not nxt.startswith("ال") and nxt not in ("حاجة", "حاجه", "مرة")) \
                or prev in _NUMBER or prev_num or prev in _ELATIVE or prev in ("ضد", "قدام")
        if teams:
            return _sub(ipa, "farʔ", "firaʔ")
        return None
    if w0 in ("دقيقة", "دقيقه", "الدقيقة", "الدقيقه", "بالدقيقة"):
        precise = nxt in _PRECISE_NEXT or prev in _PRECISE_PREV and prev != "دقيقة" or (
            not w0.startswith(("ال", "بال")) and re.search("(?:ات|ة)$", prev) and prev not in _MINUTE_PREV
            and not prev_num and not prev.startswith("ال")) or (
            w0.startswith("ال") and re.match("^ال[ء-ي]+(?:ات|ة)$", prev))
        if precise:
            return None
        return _sub(ipa, "daʔiːʔa", "diʔiːʔa")
    if w0 in ("دقيق", "الدقيق"):
        if prev in _FLOUR_NOT or nxt in _PRECISE_NEXT or (w0 == "دقيق" and prev.startswith("ال")):
            return None
        return _sub(ipa, "daʔiːʔ", "diʔiːʔ")
    if w == "جد" and (not nxt or nxt in _SERIOUS_NEXT) and prev != "يا":
        return _sub(ipa, "ɡidd", "ɡadd")
    if w0 == "حس" and prev not in ("عنده", "عندي", "عندها", "عندك", "عندهم", "ال", "بنفس", "نفس", "صوت"):
        if re.match("^(?:إن|ان|أن|كإن|كأن|كان)", nxt) and nxt not in ("انت", "إنت", "انتي", "إنتي") \
                or re.match("^ب(?:ال|[ء-ي]{3,})", nxt) and not _is_verb(nxt, lex) \
                or prev in VERB_SLOT and not nxt.startswith("ال"):
            return _sub(ipa, "ħess", "ħass")
        return None
    if w0 == "قدر" and nxt == "الله":
        return _sub(ipa, "ʔidir", "ʔaddar")
    if w0 == "علم" and (nxt in _FLAG_NEXT or prev in _FLAG_PREV):
        return _sub(ipa, "ʕelm", "ʕalam")
    if w0 == "عيش" and nxt in _LIFE:
        return _sub(ipa, "ʕeːʃ", "ʕiːʃ")
    if w0 == "مقدم" and (nxt.startswith("ال") or nxt in _PRESENTER_NEXT):
        return _sub(ipa, "muʔaddam", "muʔaddim")
    if w0 == "منظم" and nxt.startswith("ال"):
        return _sub(ipa, "munɑzzɑm", "munɑzzim")
    if w0 == "حسن" and nxt in _HUSN_NEXT:
        return _sub(ipa, "ħasan", "ħosn")
    if w0 == "الحكم" and (nxt in ("على", "علي", "عليه", "عليها", "عليهم", "بالإعدام", "بالاعدام", "بالسجن")
                          or prev in ("نظام", "صدر")):
        return _sub(ipa, "ħakam", "ħokm")
    if w0 == "حكم" and (nxt in _REFEREE_NEXT or prev in ("زي",) and nxt in _REFEREE_NEXT):
        return _sub(ipa, "ħokm", "ħakam")
    if w0 in ("شعر", "الشعر") and (prev in _POETRY_PREV or nxt in _POETRY_NEXT):
        return _sub(ipa, "ʃaʕr", "ʃeʕr")
    if w0 == "صحي" and (prev in _WOKE_PREV and nxt not in _PRECISE_NEXT and not _adjective_after(nxt, lex)
                        or nxt == "من" and nxt2 == "النوم"):
        return _sub(ipa, "seħħi", "seħi")
    if w0 == "سبت" and (prev in _SAT_PREV or nxt in _SAT_NEXT):
        return _sub(ipa, "sibt", "sabt")
    if w == "مني" and prev == "يا":
        return _sub(ipa, "minni", "muna")
    if w0 == "بص" and (prev in VERB_SLOT - {"ما"} or prev in ("وبعدين", "فـ")):
        return _sub(ipa, "boss", "bɑss")
    if w0 == "قلب" and nxt in _PRON_ALA:
        return _sub(ipa, "ʔalb", "ʔalab")
    if w0 in NOUN_VERB or w in NOUN_VERB:
        return _noun_verb(w, ipa, prev, nxt, lex)
    return None


def senses(seq, lex=None):
    """{index: ipa} for the homographs of one sentence. seq: (bare word, raw
    text, voice IPA or None, clause index) per unit, as gender.plan gets it."""
    words = [x[0] for x in seq]
    out = {}
    for i, (w, raw, ipa, c) in enumerate(seq):
        if not ipa:
            continue
        new = _sense(i, seq, words, lex)
        if new and new != ipa:
            out[i] = new
    return out
