"""Addressee gender (2ms vs 2fs) and the 3fs perfect, chosen from context.

Egyptian spelling leaves several person/gender contrasts unwritten:

* the object/possessive pronoun ـك is -ak (2ms) or -ik (2fs): نفسك nafsak /
  nafsik, عليك ʕaleːk / ʕaleːki, قلتلك ʔultilak / ʔultilik;
* a perfect verb in ـت is 1s/2ms -t, 2fs -ti or 3fs -it: عملت ʕamalt /
  ʕamalti / ʕamalit;
* إنت is ʔinta or ʔinti.

espeak always reads the first (masculine / first person). This module picks
the reading from the sentence and rewrites the word's IPA after espeak --
nothing in espeak is changed.

The feminine addressee is chosen (``addressee="auto"``) when the sentence has
a cue: إنتي / انتي / إنتِ; يا + a feminine noun or a female name (يا مدام,
يا حبيبتي, يا مريم); a feminine adjective or participle agreeing with إنت
(إنت تعبانة); an explicitly feminine form elsewhere in the sentence (عليكي,
روحتي, خليكي); or a kasra written on the suffix (ـكِ, ـتِ). Masculine is the
default when there is no cue. ``"m"`` / ``"f"`` force it (a document-level
setting).

The 3fs reading of a ت-final perfect needs its subject: هي / هيا / إنها, a
female name, or a feminine noun (ending in ة, or البنت, مراتي, ماما ...)
right before the verb.
"""

import re

from .lexdata import K_STEM as _K_STEM_LEX, T_NOUN as _T_NOUN_LEX, T_VERB as _T_VERB_LEX

V = "aeiouɑ"

# ── cue lexicons ────────────────────────────────────────────────────────────
FEMALE_NAMES = frozenset("""
فاطمة فاطمه مريم سارة ساره نور هدى هدي منى مني سلمى سلمي ياسمين دينا رنا ريم هبة هبه
إيمان ايمان أميرة اميرة آية اية ايه نادية ناديه سعاد ليلى ليلي مي شيماء شيما أسماء اسماء
ندى ندي رحاب رضوى رضوي علا سمر نهى نهي نهال نرمين جميلة زينب خديجة عائشة عايشة حنان سهام
أمل امل رانيا داليا مروة مروه نيرة هالة هاله غادة غاده عبير إسراء اسراء بسمة بسمه ملك جنى
جنا حبيبة حبيبه فرح ريهام شيرين نسرين منة منه روان لمياء ماجدة نجلاء سوزان دعاء وفاء
صفاء هناء سناء عزة نجوى سحر مها رشا لبنى هند ولاء أماني اماني سمية سماح نشوى رحمة تسنيم
حلا لين ليان كنزي ساندي نانسي ماريا مارينا كريستين مارتينا ميرنا مريهان شهد شروق رغدة
إنجي انجي رقية جهاد نعمة سوسن عفاف ثريا نوال كريمة فريدة نيفين هايدي يارا جودي لارا
تقى سلوى زهراء صابرين منار نادين ياسمينا شاهندة سهى سهير عزيزة عواطف إلهام الهام مديحة
""".split())
MALE_NAMES = frozenset("""
محمد أحمد احمد محمود علي على عمر حسن حسين مصطفى مصطفي إبراهيم ابراهيم يوسف خالد طارق كريم
عمرو مينا مينا شادي هاني وليد ياسر سامح سامي شريف أشرف اشرف عادل عماد جمال كمال مجدي حمدي
أيمن ايمن إسلام اسلام زياد مروان يحيى يحيي آدم ادم حازم تامر هشام رامي باسم سيف عبدالله
""".split())
FEM_VOCATIVE = frozenset("""
مدام أستاذة استاذة حبيبتي حبيبتى ماما مامي أمي امي طنط تيتة تيته ستي ست هانم آنسة انسة
دكتورة دكتوره باشمهندسة مهندسة أختي اختي بنتي بنت عروسة عروسه حلوة حلوه جميلة جميله شاطرة
شاطره خالتي عمتي مراتي ستهم أميرة قمر عسل روحي قلبي حياتي عمري بنوتة بنوته كوكي ستنا
""".split()) - {"قمر", "عسل", "روحي", "قلبي", "حياتي", "عمري"}
MASC_VOCATIVE = frozenset("""
باشا أستاذ استاذ عم ابني إبني حبيبي حبيبى معلم كابتن ريس باشمهندس دكتور راجل رجل صاحبي جدع
أخويا اخويا عمو بابا بيه حج حاج شيخ برنس فندم ابن
""".split()) - {"فندم"}
# 2fs explicit forms: their presence makes the whole sentence feminine
FEM_FORMS = frozenset("""
عليكي ليكي بيكي فيكي معاكي عندكي منكي خليكي بحبكي بحبك عنكي إليكي اليكي حواليكي إزيكي
ازيكي شكلكي بتاعتكي بتاعكي روحتي رحتي كنتي قلتي عملتي شفتي شوفتي جيتي عرفتي فهمتي سمعتي
نسيتي خلصتي وصلتي نمتي أكلتي اكلتي شربتي بقيتي اتأخرتي اتعلمتي اتكلمتي لقيتي جبتي حبيتي
حسيتي قريتي كتبتي لبستي دخلتي خرجتي رجعتي نزلتي طلعتي قعدتي صحيتي ناديتي اخترتي
تعالي روحي اسمعي شوفي استني اقعدي بصي خدي هاتي اشربي نامي قومي اتفضلي ادخلي اطلعي
انزلي امشي اعملي قولي متخافيش ماتخافيش متقلقيش ماتقلقيش متزعليش ماتزعليش اتكلمي ابعتي
عايزاك عاوزاك بتحبيني بتعملي هتعملي تعملي بتقولي هتقولي بتروحي هتروحي تروحي تيجي هتيجي
بتيجي تقدري هتقدري بتقدري تحبي بتحبي عارفة شايفة فاكرة عايزة عاوزة محتاجة متأكدة جاهزة
""".split()) - {"بحبك", "روحي", "قولي", "عارفة", "شايفة", "فاكرة", "عايزة", "عاوزة",
                "محتاجة", "متأكدة", "جاهزة", "تيجي", "امشي"}
# feminine adjectives / participles that agree with an addressee after إنت
FEM_ADJ_RE = re.compile(
    r"^(?:و|ف|مش)?(?:"
    r"[^\s]{2,}انة|[^\s]{2,}انه"                     # تعبانة زعلانة جعانة
    r"|م[^\s]{2,}ة"                                  # مبسوطة متأكدة مستعدة محتاجة
    r"|[^\s]ا[^\s]{2}ة"                             # عارفة شايفة عاملة (not ـه: عايزه is ʕajzu too)
    r"|[^\s]{2,}ية|كويسة|كويسه|حلوة|حلوه|جميلة|جميله|شاطرة|شاطره|جاهزة|جاهزه"
    r"|سعيدة|سعيده|صغيرة|كبيرة|مرتاحة|فاضية|فاضيه|عايزة|عاوزة|ناوية"
    r")$")
SECOND_PRON = frozenset("إنت انت أنت إنتى انتى وانت وإنت وأنت فانت فإنت".split())
# that-you / because-you: a 2nd-person subject for the verb after them
SECOND_CONJ = frozenset("إنك انك لإنك لانك لأنك عشانك علشانك كإنك كانك وإنك وانك".split())
FEM_PRON = frozenset("إنتي انتي أنتي إنتى انتى أنتى وانتي وإنتي وأنتي فانتي فإنتي".split())
FIRST_PERSON = frozenset("أنا انا إني اني إنّي وأنا وانا فأنا لإني لاني عشاني علشاني".split())
THIRD_F = frozenset("هي هيا هى وهي وهيا فهي إنها انها لإنها لانها لأنها عشانها علشانها".split())
THIRD_M_OR_OTHER = frozenset("هو هوا وهو فهو إنه انه احنا إحنا هما همه إنتو انتو إنتم".split())
FEM_NOUNS = frozenset("""
البنت بنت الست ست أمي امي ماما مراتي أختي اختي بنتي مامتي خالتي عمتي تيتة جدتي
مصر الدنيا الشمس الأرض الارض النار الحرب الدار العين الإيد الايد الرجل السوق
""".split())
_ADVERBS = frozenset("كمان برضه برضو بس خلاص لسه لسة أصلا اصلا أصلاً اصلاً فعلا فعلاً اللي اللى قد".split())

# ك-final words whose ك is part of the stem: the lexicon rows (lexdata), the
# common nouns and loans, and every inflection of the frequent ك-final roots
# (ضحك يضحك بيضحك اتحرك بيتحرك ماسك مبروك ...). Whole words only: a suffix
# match would catch اسمك (your name) on سمك, عملك on ملك, حضرتك on تك.
_K_NOUNS = frozenset("""
شباك سمك ملك ملاك بنك بنوك سلك شوك سكك شكوك معارك زمالك دنمارك مكسيك نيويورك هناك
ذلك كذلك هنالك ديك كحك شبك شريك مبارك مبروك ماسك ضاحك مشارك مشترك اشتراك متحرك
مشتبك اشتباك ممسك مستهلك استهلاك سلوك ملوك مماليك ترك تراك بارك فيسبوك لايك مارك
شيك مايك باك كيك هاتريك تريك دايك ريسك ماك تانك بلوك تيك بريك بلاستيك فرانك إريك
اريك أوتوماتيك اوتوماتيك أتلتيك اتلتيك دوك لينك كلاسيك كليك ستيك فريك تيكتوك بلاك
نك ميكانيك ديسك شاك جاك؟ بيك؟ توك؟
""".split()) - {"جاك؟", "بيك؟", "توك؟"}
_K_ROOTS = ("ضحك", "مسك", "حرك", "شارك", "شترك", "بارك", "شك", "فك", "ترك", "درك",
            "ملك", "هلك", "سلك", "فبرك", "حك", "دك", "فرك", "عرك", "برك", "تحرك")
_K_PREFIXES = ("", "ي", "بي", "هي", "ت", "بت", "هت", "ن", "بن", "هن", "أ", "ا", "ب",
               "ه", "ما", "م", "ات", "يت", "بيت", "هيت", "تت", "بتت", "هتت", "نت",
               "بنت", "هنت", "أت", "مت", "ميت", "مات", "مبي", "متت")
_K_STEM = (_K_STEM_LEX | _K_NOUNS | frozenset(p + r for r in _K_ROOTS for p in _K_PREFIXES)
           | frozenset("بك فك شك".split())) - {"يقلللك"}
# ت-final words that are not perfect verbs
_T_NOUN = _T_NOUN_LEX | frozenset("""
وقت بنت ست أخت اخت تحت سبت تخت بخت صمت كبت زفت نت انترنت إنترنت دلوقت لوقت زيت بيت
جت كنت الوقت عفريت كبريت توقيت صوت موت كويت الكويت بيروت تابوت ياقوت قوت سكوت
""".split()) - {"كنت"}
_CLITIC = re.compile(r"^(?:و|ف)?(?:ب|ل|ك)?")
_DEFINITE = re.compile(r"^(?:و|ف|ب|ك|ل)?(?:ال|لل)")


def _strip_clitic(w):
    return re.sub(r"^(?:و|ف)", "", w) if len(w) > 3 else w


def is_k_suffix(word: str) -> bool:
    """True when the final ك (or ك + negation ش) is the 2nd-person pronoun."""
    w = word
    if w.endswith("كش") and len(w) > 3:
        w = w[:-1]
    if not w.endswith("ك") or len(w) < 2:
        return False
    if w == "لك":
        return True
    if _DEFINITE.match(w) and not w.startswith(("لك", "للك")):
        return False
    for cand in (w, _strip_clitic(w), re.sub(r"^(?:و|ف)?(?:ب|ل|ك)", "", w)):
        if cand in _K_STEM:
            return False
    return len(w) >= 3


_T_SHAPE = re.compile(r"[" + V + r"][^" + V + r"ː]t$")
_T_LONG_SHAPE = re.compile(r"[ei]ːt$")


def t_perfect(word: str, ipa: str, third: bool = False) -> bool:
    """True when a ت-final word reads as a 1s/2ms perfect (-t) that has a
    2fs (-ti) and a 3fs (-it) twin."""
    w = word
    if not w.endswith("ت") or _DEFINITE.match(w):
        return False
    if w in _T_NOUN or _strip_clitic(w) in _T_NOUN:
        return False
    plain = ipa.replace("ˈ", "").replace("ˌ", "")
    nucl = len(re.findall("[" + V + "]", plain))
    if (re.match(r"^(?:و|ف)", w) and re.match(r"^(?:wi|wu|w|fa|fi)", plain) and len(w) > 3
            and w not in _T_VERB_LEX):
        nucl -= 1          # the clitic's vowel: وروحت wiruħt is the hollow ruħt (not فهمت)
    if _T_SHAPE.search(plain):
        return nucl >= 2 if third else nucl >= 1
    if not third and _T_LONG_SHAPE.search(plain) and nucl >= 2:
        return True          # لقيت laʔeːt -> laʔeːti, نسيت nisiːt -> nisiːti
    return False


# ── IPA rewrites (one word, before finish_word / stress) ────────────────────
_SYNCOPE = re.compile(r"([" + V + r"]ː?)([^" + V + r"ː])[iu]([^" + V + r"ː])it$")


def fem_k(ipa: str) -> str:
    """-ak -> -ik, -Vːk -> -Vːki, -akʃ -> -ikiːʃ (2fs object / possessive)."""
    if re.search(r"[aɑ]kʃ$", ipa):
        return ipa[:-3] + "ikiːʃ"
    if re.search(r"[" + V + r"]ːkʃ$", ipa):
        return ipa[:-1] + "iːʃ"
    if re.search(r"[" + V + r"]ːk$", ipa):
        return ipa + "i"
    if re.search(r"[aɑe]k$", ipa):
        return ipa[:-2] + "ik"
    if re.search(r"[^" + V + r"ː]k$", ipa):
        return ipa + "i"              # a vowel-less -k (espeak elided it)
    return ipa


def fem_t(ipa: str) -> str:
    """2ms perfect -t -> 2fs -ti (ʕamalt -> ʕamalti, maʕamaltʃ -> maʕamaltiːʃ)."""
    if ipa.endswith("tʃ"):
        return ipa[:-1] + "iːʃ"
    if ipa.endswith("tiʃ"):
        return ipa[:-1] + "ːʃ"
    if ipa.endswith("t"):
        return ipa + "i"
    return ipa


def third_f(ipa: str) -> str:
    """1s perfect -t -> 3fs -it, with Cairene syncope (fihimt -> fihmit)."""
    if not ipa.endswith("t"):
        return ipa
    w = ipa[:-1] + "it"
    return _SYNCOPE.sub(r"\1\2\3it", w)


def fem_inta(ipa: str) -> str:
    return re.sub(r"inta$", "inti", ipa)


# ── cue detection ───────────────────────────────────────────────────────────
_KASRA_SUFFIX = re.compile("[كت]ِ(?![ء-ي])")
_FATHA_SUFFIX = re.compile("[كت]َ(?![ء-ي])")
_FEM_KI = re.compile(r"^[\u0621-\u064A]{2,}[^ي]كي(?:ش)?$")
# ـكي that is not the 2fs pronoun: roots in كي (حكي بكي اشتكي), nisba adjectives
# and names in -سكي (تركي, ملكي, ليفاندوفسكي)
_KI_NOT = re.compile(r"(?:حكي|بكي|شكي|سكي|زكي|ذكي|مكي|تركي|ملكي|بنكي|فلكي|سلكي|حركي|شركي|"
                     r"تيكي|نيكي|ريكي|ميكي|دكي|ركي)(?:ش)?$")
# -يكي after a long ii: يخليكي, يديكي, عليكي, فيكي (not أمريكي, كلاسيكي)
_FEM_IKI = re.compile(r"(?:لي|دي|في|بي|علي|ولي)كي(?:ش)?$")
# يا + these is an exclamation, not an address (يا خسارة, يا فرحتي)
_EXCLAM = frozenset("""
جماعة جماعه حضرة رجالة خسارة خساره حلاوة حلاوه فرحة فرحتي خيبة خيبتي حسرة حسرتي مصيبة
مصيبتي نهار ليلة ليلتي داهية داهيه دهوتي ريت ريتني سلام ساتر رب ربي لهوي لهوتي
""".split())
_HARAKAT = re.compile("[ً-ْ]")


def _bare(w):
    return _HARAKAT.sub("", w)


def _voc_target(words, i):
    """The vocative target after يا at position i (يا + X, or ياX fused)."""
    w = words[i]
    if w == "يا" and i + 1 < len(words):
        return words[i + 1]
    if w.startswith("يا") and len(w) > 3:
        return w[2:]
    return None


def addressee_cues(words):
    """(feminine score, masculine score) for one sentence (bare words)."""
    fem = masc = 0
    for i, w in enumerate(words):
        if w in FEM_PRON:
            fem += 2
        elif w in SECOND_PRON and i + 1 < len(words):
            nxt = words[i + 1]
            nxt2 = words[i + 2] if i + 2 < len(words) else ""
            if FEM_ADJ_RE.match(nxt) and not nxt.startswith("ال") or \
                    nxt in ("مش", "لسه", "لسة", "كمان", "برضه") and FEM_ADJ_RE.match(nxt2):
                fem += 1
        if w in FEM_FORMS:
            fem += 1
        elif (_FEM_KI.match(w) and not _KI_NOT.search(w) or _FEM_IKI.search(w)) and not w.startswith("ال"):
            fem += 1
        t = _voc_target(words, i)
        if t:
            tb = re.sub(r"^ال", "", t)
            if t in FEMALE_NAMES or tb in FEM_VOCATIVE or t in FEM_VOCATIVE:
                fem += 2
            elif t in MALE_NAMES or tb in MASC_VOCATIVE or t in MASC_VOCATIVE:
                masc += 2
            elif re.search(r"[ة]$|تي$", t) and t not in _EXCLAM:
                fem += 1
    return fem, masc


def detect_addressee(text: str):
    """'f' when the sentence has a feminine-addressee cue that outweighs any
    masculine one, 'm' when it has a masculine cue, else None."""
    raw_fem = len(_KASRA_SUFFIX.findall(text))
    raw_masc = len(_FATHA_SUFFIX.findall(text))
    words = [_bare(w) for w in re.findall("[ء-يً-ْ]+", text)]
    fem, masc = addressee_cues(words)
    fem += 2 * raw_fem
    masc += 2 * raw_masc
    if fem and fem >= masc:
        return "f"
    if masc:
        return "m"
    return None


# ── application on analysed clauses ─────────────────────────────────────────


# names that are also common words (جميلة beautiful, أمل hope, نور light):
# not evidence of a subject or of a proper noun
NAME_WORDS = frozenset("""
جميلة جميله أمل امل نور ملك هدى هدي منى مني فرح رحمة سماح إيمان ايمان هبة هبه ندى ندي سحر
عزة أماني اماني وفاء صفاء هناء سناء ولاء دعاء شروق نعمة جهاد حلا لين علا علي على كريم سامي
عادل جمال كمال حازم سيف شريف أمين امين صابر سعيد رشا مها
""".split())
_NOT_SUBJECT = frozenset("""
الله لله والله بالله دلوقتي لوقتي ساعتها وقتها ساعتي ساعات أوقات اوقات
""".split())


def _is_fem_subject(w):
    if " " in w or w in _NOT_SUBJECT:
        return False
    if w in THIRD_F or w in FEM_NOUNS or (w in FEMALE_NAMES and w not in NAME_WORDS):
        return True
    if w.startswith("ال") and len(w) > 4 and (w.endswith("ة") or w.endswith("ه") and not w.endswith(("اه", "له"))):
        return True
    if re.search(r"(?:تي|تك|تنا)$", w) and len(w) >= 5:
        return True                             # عربيتي, صورتك, شركتنا
    return False


def _subject_before(words, i):
    """Nearest subject cue before position i: 'f3', 'f2', 'other' or None."""
    j, seen = i - 1, 0
    while j >= 0 and seen < 3:
        w = words[j]
        if w in _ADVERBS:
            j -= 1
            continue
        if w in FEM_PRON:
            return "f2"
        if w in SECOND_PRON or w in SECOND_CONJ:
            return "2"
        if w in FIRST_PERSON or w in THIRD_M_OR_OTHER:
            return "other"
        if _is_fem_subject(w):
            return "f3"
        if w in MALE_NAMES:
            return "other"
        seen += 1
        j -= 1
    return None


def apply(clauses, addressee):
    """Rewrite the IPA of the units in *clauses* in place.

    ``addressee``: 'f' or 'm' (the resolved sentence/document setting).
    Works on unit.ipa (one word for an Arabic unit) before finish_word.
    """
    for units in clauses:
        words = [_bare(u.text) for u in units]
        for i, u in enumerate(units):
            if u.fixed or len(u.ipa) != 1:
                continue
            w = words[i]
            raw = u.text
            ipa = u.ipa[0]
            kasra_k = raw.endswith("كِ") or raw.endswith("كِ")
            fatha_k = raw.endswith("كَ")
            # pronoun ـك
            if (addressee == "f" and not fatha_k or kasra_k) and is_k_suffix(w):
                u.ipa = [fem_k(ipa)]
                continue
            # إنت
            if addressee == "f" and w in SECOND_PRON:
                u.ipa = [fem_inta(ipa)]
                continue
            # perfect in ـت
            if w.endswith("ت"):
                kasra_t = raw.endswith("تِ")
                subj = _subject_before(words, i)
                if kasra_t or subj == "f2" or (addressee == "f" and subj == "2"):
                    if t_perfect(w, ipa):
                        u.ipa = [fem_t(ipa)]
                elif subj == "f3" and t_perfect(w, ipa, third=True):
                    u.ipa = [third_f(ipa)]
