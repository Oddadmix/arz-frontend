"""Text normalization for the Egyptian Arabic TTS front-end.

Two layers:

* :func:`analyse` -- what the pipeline uses: the text as a list of clauses,
  each a list of :class:`Unit`. A unit is either an Arabic word (or one of
  the voice's multi-word lexicon phrases) for espeak, or a word whose IPA is
  decided here (numbers, Latin, units), optionally with an Arabic proclitic
  glued in front (الـ WiFi, بـ20, ال3).
* :func:`normalize_text` -- the string view of the same thing (the display
  text): what is said, punctuation gone, numbers and Latin words as written.

Order of the text passes (each depends on the ones before it):

  1. unicode         presentation forms (NFKC: ﷺ, ﻻ), Persian/Urdu letters,
                     Eastern digits, ٪ ٫ ٬, zero-width and bidi controls,
                     dagger alef ٰ, alef wasla ٱ, non-breaking spaces
  2. non-Arabic scripts (CJK ...), citations [1], source tags (رويترز), quotes
  3. URLs / e-mails  spelled (dot, at)
  4. Latin units     10am, 5 PM, $100, 50 EGP, 100LE -> Arabic words
  5. tatweel         الـ بـ لـ ... fuse with the next word; others dropped
  6. Latin words     -> IPA slots (brand table, acronyms, fallback)
  7. numbers         phones/IDs/codes digit by digit, times (+ ص/م), dates,
                     fractions, thousands, decimals, %, degrees, ranges,
                     minus, units, ال+N, ب/ل/و+N, construct numerals, then
                     every other integer
  8. abbreviations   د. أ. م. أ.د. ش. ص.ب ق.م إلخ
  9. symbols         emoji and every other symbol out; & -> و; dashes are
                     clause breaks; a hyphen is a space
 10. elongation      تمااااام -> تمام, laughter (ههههه) dropped
 11. particles       lone ال joins its word; a bare ب/ل/و/ف/ك/ع before a word
                     is bi/li/wi/fa/ka/ʕa; any other lone letter is its name
 12. clauses         split at ، ؛ ؟ ? ! . … : ; , (pauses; sandhi stops there)
 13. variants        a spelling the voice misreads is read as its attested
                     variant: a dropped hamza (الا إلا, الارض الأرض, الان
                     الآن), a final ى for ي (ماشى ماشي); see tools/gen_variants.py

Numbers and Latin words become *slots*: one private-use character standing
for a pre-phonemized word list, so the Arabic regexes after that pass see a
single opaque token (and the construct rule can still see the noun after a
number).
"""

import re
import unicodedata
from dataclasses import dataclass, field

from . import latin as L
from . import numbers as N
from .variants import VARIANTS

# ── character classes ───────────────────────────────────────────────────────
AR = "\u0621-\u063A\u0641-\u064A\u067E\u0686\u0698\u06A4\u06AF"   # + پ چ ژ ڤ گ
HARAKAT = "\u064B-\u0652"
_LAT_SLOT0, _NUM_SLOT0, _SLOT_END = 0xE100, 0xE800, 0xF700
SLOT = "\uE100-\uF6FF"
NUM_SLOT = "\uE800-\uF6FF"
CLAUSE_PUNCT = "،؛؟?!.…:;,"
JOINER = "\u2063"        # Unit.text of a slot: never an Arabic letter


@dataclass
class Slot:
    ipa: list                  # IPA words
    display: str               # the surface, for the display text
    numeric: bool = False
    hand: bool = True          # hand-written IPA: no cluster repair


class _Slots:
    def __init__(self):
        self.items = []

    def add(self, ipa, display, numeric=False, hand=True, pad=True):
        idx = len(self.items)
        base = _NUM_SLOT0 if numeric else _LAT_SLOT0
        limit = _SLOT_END if numeric else _NUM_SLOT0
        if base + idx >= limit:
            raise ValueError("too many number/Latin tokens in one text")
        self.items.append(Slot(list(ipa), display, numeric, hand))
        ch = chr(base + idx)
        return f" {ch} " if pad else ch

    def get(self, ch):
        o = ord(ch)
        return self.items[o - (_NUM_SLOT0 if o >= _NUM_SLOT0 else _LAT_SLOT0)]


@dataclass
class Unit:
    """One word of a clause. ``text`` is the Arabic surface the rules look at;
    ``ipa`` is filled by the pipeline (espeak) unless ``fixed``."""
    text: str
    fixed: bool = False                    # IPA decided here (a slot)
    ipa: list = field(default_factory=list)
    prefix: str = ""                       # Arabic proclitic glued to a slot
    hand: bool = False                     # hand-written IPA: no cluster repair
    numeric: bool = False
    display: str = ""
    raw: str = ""                          # what espeak is given, then its output
    future: bool = False                   # the MSA future سـ: espeak reads the host
    li_host: str = ""                      # verb + لي read as host + -li (تقولي tiʔulli)
    noun_of: str = ""                      # read as the noun: espeak of ال + word, less ال
    loan: bool = False                     # an Arabic-script loan: its long vowels are lexical
    unstressed: set = field(default_factory=set)   # word indices left unstressed


# ── 1. unicode ──────────────────────────────────────────────────────────────
_PRESENTATION = re.compile("[\uFB50-\uFDFF\uFE70-\uFEFF]")
_FOLD = str.maketrans({
    "ک": "ك", "ی": "ي", "ۀ": "ة", "ە": "ه", "ھ": "ه", "ے": "ي", "ۃ": "ة",
    "ٹ": "ت", "ڈ": "د", "ڑ": "ر", "ں": "ن", "ٱ": "ا", "ڨ": "گ", "ٲ": "أ",
    "ٳ": "إ", "ٵ": "أ", "ٶ": "ؤ", "ٸ": "ئ", "ڭ": "گ", "ګ": "ك",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4", "٥": "5", "٦": "6",
    "٧": "7", "٨": "8", "٩": "9", "۰": "0", "۱": "1", "۲": "2", "۳": "3",
    "۴": "4", "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٪": "%", "٬": ",", "\u066B": "\uE0F0",     # ٫ is a decimal separator, kept explicit
    "½": " 1/2", "¼": " 1/4", "¾": " 3/4", "⅓": " 1/3", "⅔": " 2/3", "⅛": " 1/8", "⅕": " 1/5",
    "\u00A0": " ", "\u202F": " ", "\u2007": " ", "\u2009": " ", "\u200A": " ",
    "\u3000": " ", "\u205F": " ", "\t": " ", "\n": " ", "\r": " ",
    "\u200B": None, "\u200C": " ", "\u200D": None, "\u200E": None, "\u200F": None,
    "\u202A": None, "\u202B": None, "\u202C": None, "\u202D": None, "\u202E": None,
    "\u2066": None, "\u2067": None, "\u2068": None, "\u2069": None, "\uFEFF": None,
    "\u00AD": None, "\u061C": None, "\u0653": None, "\u0654": None, "\u0655": None,
    "\u0656": None, "\u0657": None, "\u0658": None, "\u065F": None,
})
_DECIMAL_MARK = "\uE0F0"
_DAGGER_YA = re.compile("ى[\u064B-\u0652]*\u0670")
_DAGGER = re.compile("[\u064B-\u0652]*\u0670")


def _unicode(text):
    text = _PRESENTATION.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)
    text = text.translate(_FOLD)
    text = _DAGGER_YA.sub("ى", text)        # عَلىٰ -> على
    text = _DAGGER.sub("ا", text)           # الرحمٰن -> الرحمان, هٰذا -> هاذا
    return text.replace("...", "…")


# ── 2. foreign scripts, citations, source tags ──────────────────────────────
_CITATION = re.compile(r"\[[^\]]*\]")
_SOURCE_TAGS = (
    r"رويترز|أ\s?ف\s?ب|ا\s?ف\s?ب|فرانس\s?برس|أسوشيتد\s?برس|"
    r"reuters|associated\s?press|ap|afp"
)
_SOURCE_TAG = re.compile(rf"\((?:{_SOURCE_TAGS})\.?\)", re.IGNORECASE)
_NON_ARABIC_SCRIPT = re.compile(
    "["
    "\u0370-\u03FF\u0400-\u052F\u0530-\u058F\u0590-\u05FF\u0900-\u0DFF"
    "\u0E00-\u0EFF\u0F00-\u0FFF\u1000-\u109F\u10A0-\u10FF\u1200-\u137F"
    "\u3040-\u30FF\u3100-\u312F\u3130-\u318F\u3400-\u4DBF\u4E00-\u9FFF"
    "\uAC00-\uD7AF\U00020000-\U0002CEAF\uFF00-\uFFEF"
    "]"
)
_QUOTES = re.compile("[\"\u201c\u201d\u201e\u00ab\u00bb\u2039\u203a`\u2018\u201a\u201b]")
_APOSTROPHE = re.compile(r"(?<![A-Za-z])['\u2019]|['\u2019](?![A-Za-z])")

# ── 3-6. Latin ──────────────────────────────────────────────────────────────
_EMAIL_URL = re.compile(
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|(?:https?://|www\.)[^\s\u0600-\u06FF]+", re.IGNORECASE)
_MERIDIEM_LATIN = re.compile(r"(?<![\d:])(\d{1,2})(:\d{2})?\s*(?:([aA])|([pP]))\.?\s?[mM]\.?(?![A-Za-z])")
# a bare hour before ص / م: 9 ص is nine in the morning (ص has no unit
# reading); 5 م is five pm only in a time context, else five metres
_BARE_AM = re.compile(rf"(?<![\d:.,])(\d{{1,2}})\s*(?:ص|صباحا|صباحاً|صباحًا)(?![{AR}{HARAKAT}])")
_BARE_PM = re.compile(rf"(?<![\d:.,])(\d{{1,2}})\s*(?:م|مساء|مساءً|مساءا)(?![{AR}{HARAKAT}])")
_TIME_CONTEXT = re.compile(r"\d\s*:\s*\d|ص(?![\u0621-\u064A])|الساعة|الساعه|صباح|مساء|بالليل|الصبح")
_CURRENCY_BEFORE = re.compile(
    r"(?<![A-Za-z])(US\$|\$|USD|€|EUR|£|EGP|L\.E\.?|LE|SAR|AED|KWD|QAR)\s*(?=\d)", re.IGNORECASE)
# Gulf currencies, written in Latin after or before the number
_CURRENCY_GULF = re.compile(r"(?<=[\d\uE0F0])\s*(SAR|AED|KWD|QAR)(?![A-Za-z])", re.IGNORECASE)
_GULF_WORD = {"sar": "ريال", "aed": "درهم", "kwd": "دينار", "qar": "ريال"}
_CURRENCY_AFTER = re.compile(
    r"(?<=[\d\uE0F0])\s*(?:(US\$|\$|USD|dollars?)|(€|EUR|euros?)|(£|EGP|L\.E\.?|LE)"
    rf"|(ج\s*\.\s*م\s*\.?|جم\s*\.|ج(?![{AR}{HARAKAT}])))(?![A-Za-z])", re.IGNORECASE)
_TATWEEL_PROCLITIC = re.compile(
    rf"(?<![{AR}])(وبال|وال|بال|فال|عال|كال|لل|ال|وب|ول|ب|ل|ك|و|ف)\u0640+\s*(?=[{AR}A-Za-z\d])")
_LATIN_TOKEN = re.compile(r"[A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*(?:['’&-][A-Za-z0-9]+)*&?")
# emoticons are faces, not letters: :D, xD, :P, ;), <3, ^_^, -_-, T_T
_EMOTICON = re.compile(
    r"(?<![A-Za-z0-9])(?:[:;=][-'^o]?[()DPpOo\]\[|*@$]+|[xX][Dd]+|</?3+|\^[_.-]?\^|"
    r"[-T>oO][_.][-T<oO]|:'\()(?![A-Za-z0-9])")
# a number with a Latin unit glued on (100MB, 5km, 500ml, 2.5kg): the number
# is read in Arabic, the unit by the brand table
_LATIN_UNIT = re.compile(
    r"(?<![A-Za-z])(\d+(?:[.,]\d+)?)\s*(km|kg|mg|cm|mm|ml|g|gb|GB|Gb|mb|MB|Mb|tb|TB|kb|KB|"
    r"mbps|Mbps|gbps|Gbps|ghz|GHz|mhz|MHz|mah|mAh|kwh|kWh|kw|kW)(?![A-Za-z])")
_DEGREE_LATIN = re.compile(r"°\s*[CcFf](?![A-Za-z])")
_KMH = re.compile(r"(?<=\d)\s*(?:km/h|kmh|kph|KM/H)(?![A-Za-z])")
# 10k متابع, 1.5k, 100K: thousands (4K, 8K, a resolution, stay spelled);
# 5M, 1.2M: millions (a lower-case m may be metres or minutes: left alone)
_KILO = re.compile(r"(?<![A-Za-z\d.,])(\d+(?:\.\d+)?)\s?([kKM])(?![A-Za-z])")
_TIMES_LATIN = re.compile(r"(?<=\d)\s*[xX×]\s*(?=\d)")
_VERSUS = re.compile(r"(?<![A-Za-z])(?:vs|VS|Vs|v\.s)\.?(?![A-Za-z])")
_LATIN_TITLE = re.compile(r"(?<![A-Za-z])(Dr|Mr|Mrs|Prof|Eng)\.")
_PHONE_ABBREV = re.compile(rf"(?<![{AR}])ت\s*[:/]\s*(?=[+\d])")
_LATIN_CUE = re.compile(
    r"(?<![A-Za-z])((?:OTP|PIN|CVV|[Cc]ode|CODE|ID)(?:\s+(?:بتاعي|بتاعك|بتاعه|بتاعها|بتاعنا|هو))?\s*[:#]?\s*)"
    r"(\d{3,})(?![\d]|[.,:/]\d)")
_LATIN_ORDINAL = re.compile(r"(?<![\w])(\d+)(?:st|nd|rd|th)(?![A-Za-z])", re.IGNORECASE)
_URL_PARTS = {"com": ["kom"], "net": ["net"], "org": ["ʔorɡ"], "eg": ["ʔiː", "dʒiː"],
              "gov": ["ɡof"], "edu": ["ʔedu"], "io": ["ʔaj", "ʔoː"], "http": [], "https": []}


def _url_ipa(s):
    out = []
    for part in re.split(r"([.@/:_-])", s):
        if not part or part in "/:_-":
            continue
        low = part.lower()
        if part == ".":
            out.append("dot")
        elif part == "@":
            out.append("ʔat")
        elif low == "www":
            out += ["dabliju"] * 3
        elif low in _URL_PARTS:
            out += _URL_PARTS[low]
        elif part.isdigit():
            out += N.digits(part)
        else:
            out += L.latin_to_ipa(part)
    return out


# ── 7. numbers ──────────────────────────────────────────────────────────────
_NO_CONSTRUCT = {
    "مقابل", "من", "في", "فى", "على", "علي", "عن", "مع", "إلى", "الى", "لحد", "لغاية",
    "أو", "او", "ولا", "يعني", "بس", "كمان", "برضه", "برضو", "كده", "كدا", "زي", "بعد",
    "قبل", "تحت", "فوق", "جوه", "بره", "برا", "لكن", "علشان", "عشان", "لما", "و", "ف",
    "إن", "ان", "اللي", "الي", "هو", "هي", "هما", "احنا", "إحنا", "أنا", "انا", "يا",
    "دول", "ده", "دي", "دا", "كان", "كانت", "يبقى", "هيبقى", "ل", "ب", "كل", "مش",
    "مليون", "مليار", "ألف", "الف", "آلاف", "الاف", "تقريبا",
    "تقريباً", "بالظبط", "بالضبط", "فقط", "حتى", "لو", "إلا", "الا", "وبس",
    "اللى", "ولكن", "بين", "عند", "عندي", "عنده", "حوالي", "حوالى", "بالمية", "فالمية",
    "بالمائة", "بالمئة", "يونيو", "يوليو", "مايو", "أبريل", "ابريل", "مارس",
    "فبراير", "يناير", "أغسطس", "اغسطس", "سبتمبر", "أكتوبر", "اكتوبر", "نوفمبر",
    "ديسمبر", "الصبح", "بالليل", "الضهر", "العصر", "المغرب", "صباحا", "صباحاً",
    "مساء", "مساءً", "نص", "ونص", "وربع", "وتلت", "ربع", "تلت", "ناقص", "زائد",
    "ميلادي", "هجري", "ودقيقة", "وثانية", "درجة", "درجه",
    "الفجر", "العشا", "العشاء", "الظهر", "المسا", "المساء", "بالنهار", "الصبحية", "ونص", "إلا", "الا",
}
# 3-10 before a unit (a currency, a measure) is the absolute numeral with the
# noun in the singular: خمسة جنيه, تلاتة كيلو, ستة متر, سبعة دولار (not
# the construct xamas ɡineːh of خمس كتب); hundreds keep theirs (mit ɡineːh)
UNIT_NOUNS = frozenset("""
جنيه جنية جنيهاً دولار يورو ريال درهم دينار قرش صاغ سنت كيلو كيلومتر كيلوجرام متر سنتي سنتيمتر
مللي ملي لتر جرام طن بوصة فدان ميجا جيجا تيرا وات فولت أمبير امبير حصان
""".split())
# a scale word after a round hundred: 100 مليون mit maljoːn
_SCALE_NOUNS = frozenset(("مليون", "مليار"))
# a/b after these is a day and a month (يوم 1/1 waːħid waːħid), not a fraction
_DATE_BEFORE = frozenset("""
يوم اليوم ويوم ليوم بيوم تاريخ بتاريخ التاريخ وتاريخ الموافق ميعاد الميعاد موعد الموعد
""".split())
# a-b in a clause about a match is a score (النتيجة 0-1, الماتش خلص 1-3), never a range
_SCORE_CONTEXT = re.compile(
    rf"(?<![{AR}])(?:ال|و|ف|ب)?(?:نتيجة|ماتش|مباراة|مباراه|ماتشات|شوط)(?![{AR}])"
    rf"|(?<![{AR}])(?:كسب|خسر|غلب|اتغلب|فاز|اتعادل|تعادل)[{AR}]*"
    rf"|(?<![{AR}])(?:هدف|أهداف|اهداف|جون|أجوان|اجوان|جول)(?![{AR}])")
# working hours: 9-5 is a range although it descends
_HOURS_CONTEXT = re.compile(rf"(?<![{AR}])(?:ال)?(?:مواعيد|ساعة|ساعه|ساعات)(?![{AR}])")
_HOUR_WORD = re.compile(r"(?:^|\s)(?:ال|و|ف|ب|لل|وال|بال)?(?:ساعة|ساعه)\s*$")
_DIGIT_CUES = (
    r"كود|الكود|بالكود|رمز|الرمز|كلمة السر|الباسورد|باسورد|الرقم السري|رقم سري|"
    r"تليفون|التليفون|تلفون|موبايل|الموبايل|موبايلي|رقمي|رقمه|رقمها|رقمك|اتصل|اتصلوا|"
    r"اتصلي|كلمنا|كلموا|الخط الساخن|خط ساخن|هوت لاين|الهوت لاين|واتساب|الواتساب|"
    r"فاكس|الفاكس|رقم الطلب|رقم الأوردر|رقم الاوردر|الرقم القومي|رقم قومي|"
    r"رقم البطاقة|رقم الحساب|رقم العضوية|رقم|الرقم|برقم|ورقم"
)
# the cue may name what the number is first: رقم الطلب, كود التفعيل, رمز
# التحقق, الرمز البريدي, رقم خدمة العملاء (a word and a definite word)
_CUE_NUMBER = re.compile(
    rf"((?<![{AR}])(?:{_DIGIT_CUES})(?:(?:\s+[{AR}]+)?\s+ال[{AR}]+)?"
    rf"(?:\s+(?:على|علي|هو|هيكون|بتاعي|بتاعك|بتاعه|بتاعها|بتاعنا|بتاعكم)){{0,2}}\s*[:：#]?\s*)"
    r"(\d[\d -]{2,}\d)(?![\d])")
# call / text / dial ... على N: a phone number, a hotline or a short code
_CALL_VERB = (r"اتصل|اتصلي|اتصلوا|اتصلت|كلم|كلمي|كلموا|كلمني|كلمنا|كلمونا|ابعت|ابعتي|ابعتوا|ابعتلي|"
              r"ابعتلنا|ابعتيلي|ابعتولنا|ابعث|اطلب|اطلبي|اطلبوا")
_CALL_ON = re.compile(
    rf"((?<![{AR}])(?:و|ف)?(?:{_CALL_VERB})(?![{AR}])(?:\s+[{AR}]+){{0,3}}"
    rf"\s+(?:على|علي|ع)\s*[:#]?\s*)(\d{{3,}})(?![\d]|[.,:/\uE0F0]\d)")
# a bare 19xxx is a hotline (19777, 19019) unless a noun follows or it is a
# round amount (19500 جنيه)
_HOTLINE = re.compile(r"(?<![\d.,:/\uE0F0+])(19\d{3})(?![\d]|[.,:/\uE0F0]\d)")
# a card number: 1234 5678 9012 3456 (not a run of years)
_CARD = re.compile(r"(?<![\d.,])(\d{4}(?:[ -]\d{4}){3})(?![\d])")
_PLUS_PHONE = re.compile(r"(?<![\d\w])\+\s?(\d[\d -]{6,}\d)(?![\d])")
# a phone number written in groups (0100 123 4567, 0100 1 2 3 4567,
# 0100.123.4567, 0 1 0 0 ...): a run of digit groups, one separator, that
# starts with 0 and holds a phone's worth of digits (7+)
_PHONE_RUN = re.compile(r"(?<![\d.,:/\-])(0\d{0,4}([ .\-])\d{1,8}(?:\2\d{1,8}){0,8})(?![\d]|[.,:/]\d)")
_GROUPED = re.compile(r"(?<![\d.,:/\-])(0\d{1,4}(?:[ -]\d{2,8}){1,4})(?![\d]|[.,:/]\d)")
_LEADING_ZERO = re.compile(r"(?<![\d.,:/\uE0F0])(0\d+)(?![\d]|[.,:/\uE0F0]\d)")
_LONG = re.compile(r"(?<![\d.,:/\uE0F0])(\d{7,})(?![\d]|[.,:/\uE0F0]\d)")
_MER_AM = r"ص|صباحا|صباحاً|صباحًا|الصبح"
_MER_PM = r"م|مساء|مساءً|مساءا|مساءًا|بالليل"
_TIME = re.compile(
    r"(?<![\d:.,])(\d{1,2})\s?:\s?(\d{2})(?::\d{2})?(?![\d:])"
    rf"(\s*(?:({_MER_AM})|({_MER_PM}))(?![{AR}{HARAKAT}]))?")
_HOUR_MERIDIEM = re.compile(
    rf"((?<![{AR}])(?:ال|و|ف|ب|لل)?(?:ساعة|ساعه)\s*)(\d{{1,2}})(?![\d:.,])"
    rf"(\s*(?:({_MER_AM})|({_MER_PM}))(?![{AR}{HARAKAT}]))?")
_SCORE = re.compile(r"(?<![\d:.,])(\d{1,3})\s?:\s?(\d{1,3})(?![\d:])")
_DATE = re.compile(r"(?<![\d/.\-])(\d{1,2})([/.\-])(\d{1,2})\2(\d{4}|\d{2})(?![\d/.\-])")
_DATE_ISO = re.compile(r"(?<![\d/.\-])(\d{4})([/\-])(\d{1,2})\2(\d{1,2})(?![\d/.\-])")
_MIXED_FRACTION = re.compile(r"(?<![\d/.,])(\d+)\s+(\d)/(\d{1,2})(?![\d/])")
_FRACTION = re.compile(r"(?<![\d/.,])(\d{1,4})\s?/\s?(\d{1,4})(?![\d/])")
_THOUSANDS_COMMA = re.compile(r"(?<![\d.,\uE0F0])(\d{1,3})((?:,\d{3})+)(?![\d]|[.,\uE0F0]\d)")
_THOUSANDS_DOT = re.compile(r"(?<![\d.,\uE0F0])(\d{1,3})((?:\.\d{3})+)(?![\d]|[.,\uE0F0]\d)")
_THOUSANDS_DECIMAL = re.compile(r"(?<![\d.,\uE0F0])(\d{1,3}(?:,\d{3})+)(\.\d+)(?![\d]|[.,\uE0F0]\d)")
# a price with piastres / cents: 12.40 جنيه -> اتناشر جنيه وأربعين قرش
_MONEY_DECIMAL = re.compile(
    rf"(?<![\d.,\uE0F0])(\d+)[.,\uE0F0](\d\d)\s*(جنيه|جنية|دولار|يورو)(?![{AR}{HARAKAT}])")
_SUBUNIT = {"جنيه": "قرش", "جنية": "قرش", "دولار": "سنت", "يورو": "سنت"}
_DECIMAL = re.compile(r"(?<![\d.,\uE0F0])(\d+)[.,\uE0F0](\d+)(?![\d]|[.,\uE0F0]\d)")
_SCALED_DECIMAL = re.compile(r"(?<![\d.,\uE0F0])(\d+)[.,\uE0F0](\d+)\s*(مليون|مليار|ألف|الف)(?![\u0621-\u064A])")
_RANGE = re.compile(r"(?<![\d.,:/\-–\uE0F0])(\d+)\s*[-–]\s*(\d+)(?![\d.,:/\-–\uE0F0])")
_NEGATIVE = re.compile(rf"(?<![\w\d{SLOT}])[-−]\s*(?=\d)")
_DEGREE = re.compile(rf"(\d+)\s*°\s*(?:[CcFf](?![A-Za-z])|[سم](?![{AR}]))?")
_OPERATOR = [
    (re.compile(r"(?<=\d)\s*\+\s*(?=\d)"), " زائد "),
    (re.compile(r"(?<=\d)\s*[×xX*]\s*(?=\d)"), " في "),
    (re.compile(r"(?<=\d)\s*÷\s*(?=\d)"), " على "),
    (re.compile(r"(?<=\d)\s*=\s*(?=\d)"), " يساوي "),
]
_NUM_END = rf"(?:(?<=\d)|(?<=[{NUM_SLOT}]))"
_UNITS = [
    (r"كم\s*/\s*(?:س|ساعة)", ["kiːlo", "fi", "ssaːʕa"]),
    (r"م\s*[²2]|متر مربع", ["mitr", "murabbaʕ"]),
    (r"كجم|كغ|كيلوجرام|كيلو جرام", ["kiːlo"]),
    (r"كم", ["kiːlo"]), (r"سم", ["santi"]), (r"مم|ملم", ["milli"]),
    (r"مل", ["milli"]), (r"جم|غم|غ", ["ɡraːm"]), (r"لتر", ["litr"]),
    (r"م", ["mitr"]),
]
_UNIT_RES = [(re.compile(_NUM_END + r"\s*(?:" + pat + rf")(?![{AR}{HARAKAT}])"), ipa)
             for pat, ipa in _UNITS]
# م / هـ after a year (2024م, 1445هـ, سنة 500 م); 120 م² is an area
_YEAR_SUFFIX = re.compile(
    rf"(?:(?<![\d.,])(1\d{{3}}|20\d\d)|(?<=(?:سنة|عام|سنه)\s)(\d{{1,4}}))\s*(م|هـ|ه)(?![{AR}{HARAKAT}²³23])")
_DEF_NUMBER = re.compile(rf"(?<![{AR}])(وبال|وال|بال|فال|لل|ال)\s*(\d+)(?![\d])")
_CLITIC_NUMBER = re.compile(rf"(?<![{AR}{HARAKAT}])([بلوفك])[{HARAKAT}]?\s*(\d+)(?![\d])")
_THOUSAND_WORD = re.compile(rf"(?<![\d.,])(\d+)\s+(?:آلاف|الاف|ألاف|ألف|الف)(?![{AR}])")
_INTEGER = re.compile(r"\d+")
_NEXT_WORD = re.compile(rf"\s+([{AR}]{{2,}})(?![{AR}{HARAKAT}\d{SLOT}])")
_PREV_WORD = re.compile(rf"([{AR}{HARAKAT}]+)\s*$")
_T_PLURAL = {"أيام": "tijjaːm", "ايام": "tijjaːm", "إيام": "tijjaːm"}
# و is wu- as the v4 voice says it (gen_rules CONJ_WAW: wulʔahli, wusahlan)
ARTICLE_IPA = {"ال": "ʔil", "بال": "bil", "لل": "lil", "وال": "wul", "فال": "fil",
               "وبال": "wubil", "عال": "ʕal", "كال": "kal"}
CLITIC_IPA = {"ب": "bi", "ل": "li", "و": "wu", "ف": "fa", "ك": "ka", "وب": "wubi",
              "ول": "wuli", "ع": "ʕa"}


def glue(prefix_ipa, words):
    """Glue a proclitic onto the first IPA word (the article assimilates to a
    sun consonant: ʔil + talaːta -> ʔittalaːta)."""
    if not words:
        return [prefix_ipa]
    if prefix_ipa in ARTICLE_IPA.values():
        return [N.with_article(words[0], prefix_ipa)] + words[1:]
    return [prefix_ipa + words[0]] + words[1:]


# a number after these names something (day 4, page 10): never a construct
_LABEL_BEFORE = frozenset("""
يوم اليوم ويوم ليلة رقم الرقم برقم ورقم صفحة الصفحة صفحه الدور دور الفصل فصل الحلقة حلقة
سنة السنة سنه الأوضة أوضة غرفة الغرفة شقة الشقة عمارة العمارة بوابة البوابة خط الخط
المادة مادة الخطوة خطوة نمرة النمرة كود الكود موديل الموديل اصدار إصدار نسخة النسخة
""".split())


def _construct_ok(word):
    return word not in _NO_CONSTRUCT


def _construct_before(n, noun):
    """The numeral's construct form before ``noun``, or None for the plain
    cardinal (a unit noun after 3-10, a word that takes no construct)."""
    if noun in _SCALE_NOUNS:
        return N.construct(n) if n % 100 == 0 and 100 <= n <= 900 else None
    if not _construct_ok(noun) or (noun in UNIT_NOUNS and n in N.CONSTRUCT):
        return None
    return N.construct(n)


def _date(m, num, iso=False):
    """Dates are read as the bare numbers, day month year."""
    if iso:
        y, mo, d = m.group(1), int(m.group(3)), int(m.group(4))
    else:
        d, mo, y = int(m.group(1)), int(m.group(3)), m.group(4)
    if not (1 <= d <= 31 and 1 <= mo <= 12):
        return m.group()
    return num(N.cardinal(d) + N.cardinal(mo) + N.cardinal(int(y)), m.group())


def _numbers(text, slots):
    S = slots.add

    def num(ipa, disp, pad=True):
        return S(ipa, disp, numeric=True, pad=pad)

    for pat, rep in _OPERATOR:
        text = pat.sub(rep, text)
    # dates first (2024-09-17 is not a grouped phone number)
    text = _DATE_ISO.sub(lambda m: _date(m, num, iso=True), text)
    text = _DATE.sub(lambda m: _date(m, num), text)
    # phone numbers, IDs and codes: digit by digit
    text = _PLUS_PHONE.sub(lambda m: num(["zaːjid"] + N.digits(m.group(1)), m.group()), text)

    def phone_run(m):
        digits = re.sub(r"\D", "", m.group(1))
        groups = m.group(1).split(m.group(2))
        if len(digits) < 7 or m.group(2) == "." and len(groups) < 3 \
                or groups[0] == "0" and any(len(g) > 1 for g in groups):
            return m.group()            # 0 100, 0.5, 0 3 5 ... 11 13: not a phone number
        return num(N.digits(digits), m.group(1))
    text = _PHONE_RUN.sub(phone_run, text)

    def cue_sub(m):
        need = 3 if ("كود" in m.group(1) or "رمز" in m.group(1)) else 4
        if len(re.sub(r"\D", "", m.group(2))) < need:
            return m.group()
        return m.group(1) + num(N.digits(m.group(2)), m.group(2))
    text = _CUE_NUMBER.sub(cue_sub, text)

    def call_on(m):
        nxt = _NEXT_WORD.match(m.string, m.end())
        if nxt and _construct_ok(nxt.group(1)):
            return m.group()            # ابعت على 3 أرقام: a count
        return m.group(1) + num(N.digits(m.group(2)), m.group(2))
    text = _CALL_ON.sub(call_on, text)
    text = _GROUPED.sub(lambda m: num(N.digits(m.group(1)), m.group(1)), text)

    def card(m):
        groups = re.split(r"[ -]", m.group(1))
        if len(set(groups)) == 1 or all(1900 <= int(g) <= 2099 for g in groups):
            return m.group()            # 2008 2008 2008, a list of years
        return num(N.digits(m.group(1)), m.group(1))
    text = _CARD.sub(card, text)

    def hotline(m):
        nxt = _NEXT_WORD.match(m.string, m.end())
        if m.group(1).endswith("00") or (nxt and _construct_ok(nxt.group(1))):
            return m.group()
        return num(N.digits(m.group(1)), m.group(1))
    text = _HOTLINE.sub(hotline, text)

    # clock times, with ص / م after them
    def meridiem(m, h):
        """ص / م are read as the part of the day; a written word stays."""
        mer = (m.group(3) or "").strip()
        if not mer:
            return [], ""
        if mer in ("ص", "م"):
            return N.meridiem(h, pm=mer == "م"), ""
        return [], " " + mer

    def time_sub(m):
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 24 or mi > 59:
            return num(N.cardinal(h) + N.cardinal(mi), m.group())
        ipa, word = meridiem(m, h)
        return num(N.clock(h, mi) + ipa, m.group()) + word
    text = _BARE_AM.sub(lambda m: f"{m.group(1)}:00 ص" if 1 <= int(m.group(1)) <= 12 else m.group(), text)
    if _TIME_CONTEXT.search(text):
        text = _BARE_PM.sub(lambda m: f"{m.group(1)}:00 م" if 1 <= int(m.group(1)) <= 12 else m.group(), text)
    text = _TIME.sub(time_sub, text)

    def hour_sub(m):
        h = int(m.group(2))
        if not 1 <= h <= 24:
            return m.group()
        ipa, word = meridiem(m, h)
        return m.group(1) + num([N.HOUR[h % 12 or 12]] + ipa, m.group(2)) + word
    text = _HOUR_MERIDIEM.sub(hour_sub, text)
    text = _SCORE.sub(lambda m: num(N.cardinal(int(m.group(1))) + N.cardinal(int(m.group(2))),
                                    m.group()), text)


    # fractions: 1/2 noss, 3/4 talat tirbaːʕ, 1 1/2 waːħid wi noss; a/b where
    # b <= 12 < a or a > b reads as a day/month
    text = _MIXED_FRACTION.sub(
        lambda m: num(N.cardinal(int(m.group(1))) + [N.WA] + N.fraction(int(m.group(2)), int(m.group(3))),
                      m.group()), text)

    def frac_sub(m):
        a, b = int(m.group(1)), int(m.group(2))
        prev = _PREV_WORD.search(m.string[:m.start()])
        if (prev and bare(prev.group(1)) in _DATE_BEFORE and 1 <= a <= 31 and 1 <= b <= 12) \
                or (a >= 1000 and b >= 1000):
            return num(N.cardinal(a) + N.cardinal(b), m.group())      # يوم 1/1, 2024/2025
        if (a, b) in N.FRACTIONS:
            return num(N.fraction(a, b), m.group())
        if b == 0 or (1 <= a <= 31 and 1 <= b <= 12 and a > b):
            return num(N.cardinal(a) + N.cardinal(b), m.group())
        return num(N.fraction(a, b), m.group())
    text = _FRACTION.sub(frac_sub, text)

    # thousands separators, then decimals
    # (a slot at once, or the digit-string rule below would read 1500000 as a
    # phone number)
    text = _THOUSANDS_DECIMAL.sub(lambda m: m.group(1).replace(",", "") + m.group(2), text)
    text = _THOUSANDS_COMMA.sub(
        lambda m: num(N.cardinal(int(m.group(1) + m.group(2).replace(",", ""))), m.group()), text)
    text = _THOUSANDS_DOT.sub(
        lambda m: num(N.cardinal(int(m.group(1) + m.group(2).replace(".", ""))), m.group()), text)
    # a decimal before مليون / مليار / ألف is a whole number of the next scale
    # down, read as one (1.5 مليون maljoːn wu noss -> 1,500,000 maljoːn wu
    # xumsumijja ʔalf; 2.25 مليار)
    def scaled(m):
        whole, frac, word = m.group(1), m.group(2), m.group(3)
        scale = 1_000_000 if word.startswith("مليون") or word.startswith("ملايين") else \
            1_000_000_000 if word.startswith("مليار") else 1000
        x = float(whole + "." + frac) * scale
        half = N.DECIMAL_FRACTION.get(frac)
        if half:            # 2.5 مليون maljoneːn wu noss, 1.5 ألف ʔalf wu noss
            head = N.cardinal(int(whole) * scale) if int(whole) else []
            return num(head + [N.WA] + half if head else half + N.cardinal(scale), m.group())
        n = round(x)
        if len(frac) > 3 or abs(x - n) > 1e-6 or scale > 1000 and n % 1000:
            return m.group()
        return num(N.cardinal(n), m.group())
    text = _SCALED_DECIMAL.sub(scaled, text)

    def money(m):
        whole, cents, cur = int(m.group(1)), m.group(2), m.group(3)
        if cents in N.DECIMAL_FRACTION or cents == "00":
            return m.group()            # 15.50 جنيه xamastaːʃar wu noss ɡineːh
        sub = num(N.cardinal(int(cents)), cents) + " " + _SUBUNIT[cur]
        if not whole:
            return sub                  # 0.99 دولار: tisʕa wu tisʕiːn sent
        return num(N.cardinal(whole), m.group(1)) + f" {cur} و" + sub
    text = _MONEY_DECIMAL.sub(money, text)
    text = _DECIMAL.sub(lambda m: num(N.decimal(m.group(1), m.group(2)), m.group()), text)

    # percent (written after or before the number), degrees
    text = re.sub(r"%\s*(\d+)", r"\1 %", text)
    text = re.sub(rf"{_NUM_END}\s*%", " في المية ", text)
    text = text.replace("%", " ")

    def degree_sub(m):
        n = int(m.group(1))
        c = N.construct(n) if 3 <= n <= 10 else None
        return num((c + ["darɡaːt"]) if c else (N.cardinal(n) + ["daraɡa"]), m.group())
    text = _DEGREE.sub(degree_sub, text)

    # ranges: an ascending pair is a range (15-20 -> 15 li-20); a descending
    # or equal one is a score (4-1), read as two numbers
    score = bool(_SCORE_CONTEXT.search(text))
    hours = bool(_HOURS_CONTEXT.search(text))

    def range_sub(m):
        a, b = int(m.group(1)), int(m.group(2))
        is_range = not score and a > 0 and (b > a or (hours and b < a <= 12))
        second = glue("li", N.cardinal(b)) if is_range else N.cardinal(b)
        return num(N.cardinal(a), m.group(1)) + num(second, m.group(2))
    text = _RANGE.sub(range_sub, text)
    text = _NEGATIVE.sub(" ناقص ", text)

    # leading zeros and long digit strings: digit by digit (phones, IDs)
    def long_sub(m):
        s = m.group(1)
        if re.fullmatch(r"[1-9]0+", s):
            return num(N.cardinal(int(s)), s)
        return num(N.digits(s), s)
    text = _LEADING_ZERO.sub(lambda m: num(N.digits(m.group(1)), m.group(1)), text)
    text = _LONG.sub(long_sub, text)

    # year suffix م / هـ, then units after a number
    text = _YEAR_SUFFIX.sub(lambda m: (m.group(1) or m.group(2))
                            + (" ميلادي" if m.group(3) == "م" else S(["hiɡri"], "هـ")), text)
    for pat, ipa in _UNIT_RES:
        text = pat.sub(lambda m, ipa=ipa: S(ipa, m.group().strip()), text)
    text = _THOUSAND_WORD.sub(
        lambda m: str(int(m.group(1)) * 1000) if int(m.group(1)) <= 999 else m.group(), text)

    # ال+N: definite construct (التلات أيام), ordinal after a definite noun
    # (الدور ال5 -> الخامس), else the definite cardinal (العشرين)
    def def_sub(m):
        art, n = ARTICLE_IPA[m.group(1)], int(m.group(2))
        nxt = _NEXT_WORD.match(m.string, m.end())
        prev = _PREV_WORD.search(m.string[:m.start()])
        if nxt and _construct_before(n, nxt.group(1)):
            words = _construct_before(n, nxt.group(1))
        elif 1 <= n <= 10 and prev and prev.group(1).startswith(("ال", "لل", "بال")):
            words = [N.ORDINALS[n]]
        else:
            words = N.cardinal(n)
        return num(glue(art, words), m.group())
    text = _DEF_NUMBER.sub(def_sub, text)

    # ب / ل / و / ف / ك + N (بـ20 -> biʕiʃriːn)
    def clitic_sub(m):
        n = int(m.group(2))
        nxt = _NEXT_WORD.match(m.string, m.end())
        words = None
        if nxt:
            words = _construct_before(n, nxt.group(1))
        return num(glue(CLITIC_IPA[m.group(1)], words or N.cardinal(n)), m.group())
    text = _CLITIC_NUMBER.sub(clitic_sub, text)

    # construct numerals before a counted noun; any other integer is a cardinal
    out, pos = [], 0
    for m in _INTEGER.finditer(text):
        if m.start() < pos:
            continue
        out.append(text[pos:m.start()])
        n = int(m.group())
        words = None
        hour = _HOUR_WORD.search(text[:m.start()])
        nxt = _NEXT_WORD.match(text, m.end())
        prev = _PREV_WORD.search(text[:m.start()])
        if hour and 1 <= n <= 24:
            words = [N.HOUR[n % 12 or 12]]
        elif prev and prev.group(1) in _LABEL_BEFORE:
            words = None                # يوم 4 هسافر, رقم 5, صفحة 10: a label, absolute
        elif nxt and _construct_before(n, nxt.group(1)):
            words = _construct_before(n, nxt.group(1))
            if words and nxt.group(1) in _T_PLURAL and n <= 10:
                out.append(num(words, m.group()))
                out.append(S([_T_PLURAL[nxt.group(1)]], nxt.group(1)))
                pos = nxt.end()
                continue
        out.append(num(words or N.cardinal(n), m.group()))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out).replace(_DECIMAL_MARK, " ")


# ── 8. abbreviations ────────────────────────────────────────────────────────
_TITLE = [
    (re.compile(rf"(?<![{AR}])أ\s*\.\s*د\s*\.?\s*(?=[{AR}])"), ("أستاذ دكتور", "أستاذة دكتورة")),
    (re.compile(rf"(?<![{AR}])د\s*[./]\s*(?=[{AR}])"), ("دكتور", "دكتورة")),
    (re.compile(rf"(?<![{AR}])[أا]\s*[./]\s*(?=[{AR}])"), ("أستاذ", "أستاذة")),
    (re.compile(rf"(?<![{AR}])م\s*[./]\s*(?=[{AR}])"), ("مهندس", "مهندسة")),
    (re.compile(rf"(?<![{AR}])ك\s*[./]\s*(?=[{AR}])"), ("كابتن", "كابتن")),
]
_ABBREV = [
    (re.compile(rf"(?<![{AR}])ق\s*\.\s*م\s*\.?(?![{AR}])"), " قبل الميلاد "),
    (re.compile(rf"(?<![{AR}])ص\s*\.\s*ب\s*\.?(?![{AR}])"), " صندوق بريد "),
    (re.compile(rf"(?<![{AR}])ج\s*\.\s*م\s*\.\s*ع\s*\.?(?![{AR}])"), " جمهورية مصر العربية "),
    (re.compile(rf"(?<![{AR}])[اإ]لخ\s*\.?(?![{AR}])"), " إلى آخره "),
    (re.compile(rf"(?<![{AR}])ش\s*\.\s*(?=[{AR}])"), "شارع "),
]


def _abbreviations(text):
    """Titles before a name (after the numbers: 5 م. is five metres)."""
    from .gender import FEMALE_NAMES
    for pat, (male, female) in _TITLE:
        def sub(m, male=male, female=female):
            nxt = re.match(rf"([{AR}]+)", m.string[m.end():])
            return (female if nxt and nxt.group(1) in FEMALE_NAMES else male) + " "
        text = pat.sub(sub, text)
    return text


def _fixed_abbreviations(text):
    """ص.ب, ق.م, ج.م.ع, إلخ (before the numbers: the ب of ص.ب 123 is no
    proclitic)."""
    for pat, rep in _ABBREV:
        text = pat.sub(rep, text)
    return text


# ── 9-11. symbols, elongation, particles ────────────────────────────────────
_AMP = re.compile(r"\s*&\s*")
_DASH = re.compile("\\s*[\u2010-\u2015\u2212]+\\s*|\\s+-+\\s+|^\\s*-+\\s*|\\s*-+\\s*$")
_KEEP = re.compile(rf"[^{AR}{HARAKAT}{SLOT}\s{re.escape(CLAUSE_PUNCT)}]+")
_KEEP_LATIN = re.compile(rf"[^{AR}{HARAKAT}{SLOT}A-Za-z'\s{re.escape(CLAUSE_PUNCT)}]+")
# laughter: ههههه / هاهاها is read as laughing (haha, hahaha); خخخخ and
# mixed runs are dropped
_LAUGH = re.compile(rf"(?<![{AR}])(?:ه{{3,}}|(?:ها){{2,}}ه?)(?![{AR}])")
_LAUGH_DROP = re.compile(rf"(?<![{AR}])(?:[هخ]{{4,}}|(?:هع){{2,}})(?![{AR}])")
_STRETCH_VOWEL = re.compile(r"([اويأإآى])\1{2,}")
_STRETCH_CONS = re.compile(rf"([{AR}])\1{{2,}}")
# a stretched letter is one letter: at the end (بجددد biɡadd, تماممم, نعممم)
# and inside the word (ممكككن, جمممميل); ل (اللللي -> اللي), ن (مجننني, a
# stem nn + ني), a word-initial run (مممكن -> ممكن) and the end after a
# single letter (هممم, أححح: an interjection) stay doubled
_STRETCH_MID = re.compile(rf"(?<=[{AR}])((?![لن])[{AR}])\1{{2,}}(?=[{AR}])")
_STRETCH_LAST = re.compile(rf"(?<=[{AR}][{AR}])([{AR}])\1{{2,}}(?![{AR}{HARAKAT}])")
_STRETCH_FINAL = re.compile(r"(?<=[\u0621-\u064A])اا+(?=\s|$)")   # لاا -> لا (not يي: رأيي, زيي)
_LONE_ARTICLE = re.compile(rf"(?<![{AR}{HARAKAT}])ال\s+(?=[{AR}])")
_LONE_ARTICLE_END = re.compile(rf"(?<![{AR}{HARAKAT}])ال(?![{AR}{HARAKAT}{SLOT}])")
_PARTICLE_SUKUN = re.compile(rf"(?<![{AR}])([بلفعوك])\u0652(?=\s)")
_BARE_PARTICLE = re.compile(rf"(?<![{AR}{HARAKAT}{SLOT}])([بلفعوك])\s+(?=[{AR}][{AR}{HARAKAT}]|[{SLOT}])")
_PARTICLE_MARK = {"ب": "\u0650", "ل": "\u0650", "و": "\u0650", "ف": "\u064e", "ع": "\u064e",
                  "ك": "\u064e"}
_LETTER_NAME = {
    "ا": "ألف", "أ": "ألف", "إ": "ألف", "آ": "ألف", "ى": "ألف",
    "ء": "همزة", "ؤ": "همزة", "ئ": "همزة",
    "ب": "باء", "ت": "تاء", "ة": "تاء", "ث": "ثاء", "ج": "جيم", "ح": "حاء",
    "خ": "خاء", "د": "دال", "ذ": "ذال", "ر": "راء", "ز": "زاي", "س": "سين",
    "ش": "شين", "ص": "صاد", "ض": "ضاد", "ط": "طاء", "ظ": "ظاء", "ع": "عين",
    "غ": "غين", "ف": "فاء", "ق": "قاف", "ك": "كاف", "ل": "لام", "م": "ميم",
    "ن": "نون", "ه": "هاء", "و": "واو", "ي": "ياء", "پ": "بيه", "چ": "تشيه",
    "ژ": "جيه", "ڤ": "فيه", "گ": "جيه",
}
_LONE_LETTER = re.compile(rf"(?<![{AR}{HARAKAT}{SLOT}])([{AR}])[{HARAKAT}]*(?![{AR}{HARAKAT}{SLOT}])")
_WS = re.compile(r"\s+")

# The arz voice's multi-word lexicon phrases are read as one unit; word by
# word espeak would say bism ʔallaːh instead of bismillaːh.
PHRASES = [
    ("إن", "شاء", "الله"), ("ان", "شاء", "الله"), ("ما", "شاء", "الله"),
    ("الحمد", "لله"), ("الله", "أكبر"), ("والله", "العظيم"), ("بسم", "الله"),
    ("كل", "سنة"), ("كتر", "خيرك"),
]
_PHRASE_FIRST = {}
for _p in PHRASES:
    _PHRASE_FIRST.setdefault(_p[0], []).append(_p)
_HARAKAT_RE = re.compile(f"[{HARAKAT}]")


def bare(w):
    """The word without its harakat."""
    return _HARAKAT_RE.sub("", w)


@dataclass
class Analysis:
    clauses: list            # list[list[Unit]]
    display: str
    stats: dict


def _empty_stats():
    return {"latin_dropped": 0, "script_stripped": 0, "latin_transliterated": 0,
            "symbols_stripped": 0}


def _prepare(text, latin="translit"):
    """Passes 1-11 on one text. Returns (string with slot chars, slots, stats)."""
    stats = _empty_stats()
    slots = _Slots()
    text = _unicode(text)
    foreign = _NON_ARABIC_SCRIPT.findall(text)
    if foreign:
        stats["script_stripped"] = len(foreign)
        text = _NON_ARABIC_SCRIPT.sub(" ", text)
    text = _CITATION.sub(" ", text)
    text = _SOURCE_TAG.sub(" ", text)
    text = _QUOTES.sub(" ", text)
    text = _APOSTROPHE.sub(" ", text)

    if latin == "translit":
        text = _EMAIL_URL.sub(lambda m: slots.add(_url_ipa(m.group()), m.group()), text)
        text = _EMOTICON.sub(" ", text)
        text = _DEGREE_LATIN.sub("°", text)
        text = _KMH.sub(" كم/س", text)
        text = _LATIN_CUE.sub(lambda m: m.group(1) + slots.add(N.digits(m.group(2)), m.group(2), numeric=True),
                              text)
        text = _TIMES_LATIN.sub(" في ", text)
        text = _VERSUS.sub(" ضد ", text)
        text = _LATIN_TITLE.sub(r"\1 ", text)

        def unit(m):
            n, u = m.group(1), m.group(2)
            if u == "g":            # 4g is the network, 500g grams
                return m.group() if n in ("2", "3", "4", "5") else f"{n} جم"
            return f"{n} {u}"
        text = _LATIN_UNIT.sub(unit, text)

        def kilo(m):
            n, k = m.group(1), m.group(2)
            if k == "K" and len(n) == 1:
                return m.group()        # 4K, 8K
            x = float(n) * (1_000_000 if k == "M" else 1000)
            return str(int(x)) if x == int(x) else m.group()
        text = _KILO.sub(kilo, text)
        text = _MERIDIEM_LATIN.sub(
            lambda m: f"{m.group(1)}{m.group(2) or ':00'} " + ("ص" if m.group(3) else "م"), text)
    text = _PHONE_ABBREV.sub("تليفون ", text)
    text = _CURRENCY_BEFORE.sub(lambda m: "{" + m.group(1) + "}", text)
    text = re.sub(r"\{([^}]*)\}\s*(\d[\d,.\uE0F0]*)", lambda m: f" {m.group(2)}{m.group(1)} ", text)

    def cur_after(m):
        word = "دولار" if m.group(1) else "يورو" if m.group(2) else "جنيه"
        return f" {word} "
    text = _CURRENCY_AFTER.sub(cur_after, text)
    text = _CURRENCY_GULF.sub(lambda m: f" {_GULF_WORD[m.group(1).lower()]} ", text)
    text = text.replace("$", " ").replace("€", " ").replace("£", " ")
    text = _LATIN_ORDINAL.sub(
        lambda m: slots.add([N.ORDINALS[int(m.group(1))]] if int(m.group(1)) in N.ORDINALS
                            else N.cardinal(int(m.group(1))), m.group(), numeric=True), text)
    text = _TATWEEL_PROCLITIC.sub(r"\1", text)
    text = text.replace("\u0640", "")

    if latin == "translit":
        def lat(m):
            tok = m.group()
            ipa = L.latin_to_ipa(tok)
            if not ipa:
                return " "
            stats["latin_transliterated"] += 1
            glued = m.start() > 0 and re.match(f"[{AR}{HARAKAT}]", m.string[m.start() - 1])
            return (slots.add(ipa, tok, pad=False) + " ") if glued else slots.add(ipa, tok)
        text = _LATIN_TOKEN.sub(lat, text)
    elif latin == "drop":
        text = _EMAIL_URL.sub(" ", text)
        found = re.findall(r"[A-Za-z]+", text)
        stats["latin_dropped"] = len(found)
        text = re.sub(r"[A-Za-z]+", " ", text)

    text = _fixed_abbreviations(text)
    text = _numbers(text, slots)
    text = _abbreviations(text)

    text = _AMP.sub(" و ", text)
    text = _DASH.sub(" , ", text)
    text = text.replace("-", " ")
    keep = _KEEP_LATIN if latin == "espeak" else _KEEP
    stats["symbols_stripped"] = len(keep.findall(text))
    text = keep.sub(" ", text)
    text = _LAUGH.sub(lambda m: " , " + slots.add(["hahaha"] if len(m.group()) >= 5 else ["haha"], m.group()) + " , ",
                      text)
    text = _LAUGH_DROP.sub(" ", text)
    text = _STRETCH_VOWEL.sub(r"\1", text)
    text = _STRETCH_LAST.sub(r"\1", text)
    text = _STRETCH_MID.sub(r"\1", text)
    text = _STRETCH_CONS.sub(r"\1\1", text)
    text = _STRETCH_FINAL.sub("ا", text)
    text = _LONE_ARTICLE.sub("ال", text)
    text = _LONE_ARTICLE_END.sub(" ", text)
    text = _PARTICLE_SUKUN.sub(r"\1", text)
    text = _BARE_PARTICLE.sub(lambda m: m.group(1) + _PARTICLE_MARK[m.group(1)] + " ", text)
    text = _LONE_LETTER.sub(
        lambda m: m.group() if (m.group(1) in _PARTICLE_MARK and _PARTICLE_MARK[m.group(1)] in m.group())
        else _LETTER_NAME.get(m.group(1), m.group(1)), text)
    return _WS.sub(" ", text).strip(), slots, stats


_CLAUSE_SPLIT = re.compile(f"[{re.escape(CLAUSE_PUNCT)}]+")
_SLOT_IN_WORD = re.compile(f"[{SLOT}]")
_NUM_SLOT_RE = re.compile(f"[{NUM_SLOT}]")


_LOAN_PREFIXES = ("وبال", "وال", "بال", "فال", "لل", "كال", "عال", "ال", "و", "ب", "ل", "ف")


def _loan(words, i):
    """An Arabic-script loanword at words[i] (one or two words, optionally
    with a proclitic): (words used, prefix, IPA words) or None."""
    first = bare(words[i])
    nxt = bare(words[i + 1]) if i + 1 < len(words) else None
    for prefix in ("",) + _LOAN_PREFIXES:
        if prefix and not first.startswith(prefix):
            continue
        stem = first[len(prefix):]
        if not stem:
            continue
        for n, key in ((2, f"{stem} {nxt}" if nxt else None), (1, stem)):
            if n == 1 and len(stem) <= 3 and prefix in ("ب", "ل", "ف"):
                continue                # بنت is bint, not bi + نت; بروج, بشير are words
            if key and key in L.ARABIC_LOANS:
                ipa = L.ARABIC_LOANS[key].split()
                if prefix:
                    p_ipa = ARTICLE_IPA.get(prefix) or CLITIC_IPA.get(prefix)
                    ipa = glue(p_ipa, ipa)
                return n, prefix, ipa
    return None


def _units(clause, slots):
    words = clause.split()
    for j in range(len(words) - 2, -1, -1):
        if (bare(words[j]) in CLITIC_IPA and _NUM_SLOT_RE.match(words[j + 1])
                and not re.match(f"[{AR}]", slots.get(words[j + 1][0]).display)):
            words[j:j + 2] = [bare(words[j]) + words[j + 1]]
    units, i = [], 0
    while i < len(words):
        w = words[i]
        m = _SLOT_IN_WORD.search(w)
        if m:
            s = slots.get(m.group())
            prefix = bare(w[:m.start()])
            ipa = list(s.ipa)
            if prefix in ARTICLE_IPA:
                ipa = glue(ARTICLE_IPA[prefix], ipa)
            elif prefix in CLITIC_IPA:
                ipa = glue(CLITIC_IPA[prefix], ipa)
            elif prefix:
                units.append(Unit(prefix, display=prefix))
                prefix = ""
            if ipa:
                units.append(Unit(prefix + JOINER, fixed=True, ipa=ipa, prefix=prefix,
                                  hand=s.hand, numeric=s.numeric,
                                  display=prefix + s.display))
            rest = w[m.end():]
            if rest:
                words.insert(i + 1, rest)
            i += 1
            continue
        b = bare(w)
        loan = _loan(words, i)
        if loan:
            n, prefix, ipa = loan
            txt = " ".join(words[i:i + n])
            units.append(Unit(prefix + JOINER, fixed=True, ipa=ipa, prefix=prefix, hand=True,
                              display=txt, loan=True))
            i += n
            continue
        for ph in _PHRASE_FIRST.get(b, ()):
            if tuple(bare(x) for x in words[i:i + len(ph)]) == ph:
                txt = " ".join(words[i:i + len(ph)])
                units.append(Unit(txt, display=txt))
                i += len(ph)
                break
        else:
            # a spelling variant the voice misreads (الا -> إلا, ماشى -> ماشي)
            units.append(Unit(VARIANTS.get(w, w), display=w))
            i += 1
    return units


def analyse(text: str, latin: str = "translit") -> Analysis:
    """Text -> clauses of units (see the module docstring)."""
    if not text or not text.strip():
        return Analysis([], "", _empty_stats())
    prepared, slots, stats = _prepare(text, latin)
    clauses = []
    for c in _CLAUSE_SPLIT.split(prepared):
        us = _units(c, slots)
        if us:
            clauses.append(us)
    display = " ".join(u.display for c in clauses for u in c)
    return Analysis(clauses, display, stats)


def latin_mode(keep_latin=None, latin=None):
    if latin:
        if latin not in ("translit", "drop", "espeak"):
            raise ValueError(f"latin must be translit, drop or espeak, not {latin!r}")
        return latin
    return {None: "translit", False: "drop", True: "espeak"}[keep_latin]


def normalize_text(text: str, keep_latin: bool = None, latin: str = None) -> tuple:
    """Normalize Egyptian Arabic text. Returns ``(text, stats)``.

    The text is what is said: punctuation gone, numbers and Latin words as
    written (their reading is decided by the pipeline). ``keep_latin`` is the
    old switch: False drops Latin runs, True keeps them for espeak's English
    voice (whose phonemes are outside the TTS inventory); the default (None)
    transliterates them. ``latin`` overrides it: ``"translit"``, ``"drop"``
    or ``"espeak"``.
    """
    a = analyse(text, latin_mode(keep_latin, latin))
    return a.display, a.stats
