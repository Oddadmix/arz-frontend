"""Addressee gender (2ms vs 2fs) and the person of a ت-final perfect, chosen
from context.

Egyptian spelling leaves several person/gender contrasts unwritten:

* the object/possessive pronoun ـك is -ak (2ms) or -ik (2fs): نفسك nafsak /
  nafsik, عليك ʕaleːk / ʕaleːki, قلتلك ʔultilak / ʔultilik;
* a perfect verb in ـت is 1s/2ms -t, 2fs -ti or 3fs -it: عملت ʕamalt /
  ʕamalti / ʕamalit, and with a clitic كتبتلي katabtili / katabitli;
* إنت is ʔinta or ʔinti.

espeak always reads the first (masculine / first person). This module decides
from the sentence which reading is meant (:func:`plan`); the pipeline then
takes that reading from the voice's own paradigm lexicon
(:mod:`arz_frontend.lexicon`: ambiguous.tsv lists every reading of a
spelling) and falls back to the shape rewrites below (:func:`fem_k`,
:func:`fem_t`, :func:`third_f`) for a spelling the lexicon does not know.

**Addressee** (``addressee="auto"``): feminine when the text cues it --
إنتي / انتي; يا + a female name or a feminine noun (يا مدام, يا حبيبتي,
يا مريم, ~500 names); a name opening the text before a comma (مريم، تعالي);
a feminine adjective or participle with no other subject (إنت تعبانة, شكلك
مرهقة, عاملة إيه؟); an explicitly 2fs form (عليكي, روحتي, خليكي, any 2fs
verb of the paradigm lexicon); a kasra on the suffix (ـكِ, ـتِ). The same
cues in the masculine count against it. Masculine is the default.

**Person of a ت-perfect** (1s/2ms default, else 3fs or 2fs), in order:
a written vowel on the ت (ـتِ 2fs, ـتْ 3fs, ـتَ/ـتُ 2ms/1s); the subject
before it (هي/أنا/إنتي, a feminine noun or name opening its clause,
مامتي, البنت اللي ...); a feminine animate subject or a name right after
it (اتصلت البنت, نجحت أختي); the next verb of the clause (قعدت تعيط is
3fs, قعدت أعيط 1s); the topic carried over from the previous verb or
pronoun of the sentence (مامتي راحت السوق واشترت خضار); a feminine
addressee after إنت or a vocative (2fs).
"""

import re

from .lexdata import K_STEM as _K_STEM_LEX, T_NOUN as _T_NOUN_LEX, T_VERB as _T_VERB_LEX

V = "aeiouɑ"


def _variants(words):
    """A name list with its common spellings: ة/ه, أ/إ/آ/ا, ى/ي."""
    out = set()
    for w in words.split():
        forms = {w}
        if w.endswith("ة"):
            forms.add(w[:-1] + "ه")
        if w.endswith("ى"):
            forms.add(w[:-1] + "ي")
        if w[0] in "أإآ":
            forms |= {"ا" + f[1:] for f in list(forms)}
        out |= forms
    return frozenset(out)


# ── cue lexicons ────────────────────────────────────────────────────────────
FEMALE_NAMES = _variants("""
فاطمة مريم سارة نور هدى منى سلمى ياسمين دينا رنا ريم هبة إيمان أميرة آية نادية سعاد ليلى مي
شيماء شيما أسماء ندى رحاب رضوى علا سمر نهى نهال نرمين نيرمين جميلة زينب خديجة عائشة عايشة
حنان سهام أمل رانيا داليا مروة نيرة هالة غادة عبير إسراء بسمة ملك جنى جنا حبيبة فرح
ريهام شيرين نسرين منة روان لمياء ماجدة نجلاء سوزان دعاء وفاء صفاء هناء سناء عزة نجوى سحر مها
رشا لبنى هند ولاء أماني سمية سماح نشوى رحمة تسنيم حلا لين ليان كنزي ساندي نانسي ماريا مارينا
كريستين مارتينا ميرنا مريهان شهد شروق رغدة إنجي رقية جهاد نعمة سوسن عفاف ثريا نوال كريمة
فريدة نيفين هايدي يارا جودي لارا تقى سلوى زهراء صابرين منار نادين شاهندة سهى سهير عزيزة
عواطف إلهام مديحة آمال أمينة أنيسة بثينة بهية تحية تهاني ثناء جيهان حسناء خلود دلال ديما
رباب رجاء رشيدة روضة ريتاج زكية زهرة سامية سعدية سميرة سهيلة شادية شريفة صباح صفية ضحى عبلة
علياء عليا فايزة فتحية فوزية كوثر لطيفة مايسة محاسن مرفت ميرفت منال منيرة نبيلة نجاة نعمات
نفيسة نهلة هويدا وداد وسام يسرا يسرية يمنى إيناس إنتصار اعتماد ابتسام إجلال أسمهان
آمنة أمنية أروى أريج أسيل آلاء بسنت بسملة تالا تاليا جنة جوري جويرية حنين دانة دانا
ديانا رزان رهف رودينا ريتال ريناد ريماس زينة سما سيلا عهد غزل فجر لجين لمار مايا ميرال ميار
نوران نورهان هنا جومانة جيلان رحيق شذى شيري ماهي ميادة هاجر ساندرا سالي سوزي كاميليا كارمن
لوسي ماري مادونا مارجريت ماجي ميرا ناهد نهاد هيام وئام يسرى فيروز فاتن فادية نبوية بوسي
توتا سوسو لولو ميمي فيفي نونا ديدي سهر شيرويت شاهيناز شهيرة ألفت إيفون
أنجيلا جاكلين جوليا جيسيكا دميانة ريتا سيلفيا فيرونيكا كاترين مريان مرثا مونيكا
ناردين هيلانة يوستينا كريستينا إيريني فيبي مارلين ميريت مرام
إيمي تيا جنات رنيم رندا سجى عالية غدير لما مودة ميسون
نجلا نسمة نهير نيللي هانيا فرحة وردة
أشجان أزهار إسعاد انشراح بدرية تغريد تفيدة جمالات حكمت حميدة خيرية دولت رئيفة زبيدة
زينات سكينة سنية شفيقة عدلات عطيات عنايات فهيمة قدرية كاملة مبروكة
محبوبة نعيمة هانم هنية وجيدة وحيدة
""")
MALE_NAMES = _variants("""
محمد أحمد محمود علي عمر حسن حسين مصطفى إبراهيم يوسف خالد طارق كريم عمرو مينا شادي هاني وليد
ياسر سامح سامي شريف أشرف عادل عماد جمال كمال مجدي حمدي أيمن إسلام زياد مروان يحيى آدم حازم
تامر هشام رامي باسم سيف عبدالله عبده عصام عاطف عزت فتحي فؤاد فريد فاروق ماجد ممدوح منير
مدحت نبيل نادر ناصر نشأت هيثم وائل وجدي ياسين يونس أنس أسامة بلال جورج حمادة حمزة خليل رضا
رمضان رأفت رفعت زكي سعيد سعد سمير سيد شوقي صبري صلاح طه ضياء عاصم عثمان عرفة عزيز علاء عمار
فادي فارس فايز فكري قاسم كرم لطفي ماهر مايكل متولي مراد مسعد معتز مكرم منصور مؤمن مهند ميدو
نبيه نجيب وحيد يسري بيشوي بولس بطرس جرجس كيرلس مارك بيتر جون ريمون شنودة إيهاب أكرم أمجد
أنور بهاء ثروت جلال حاتم حسام خيري رشاد رضوان سامر شعبان شكري صابر صفوت طلعت كامل لؤي مأمون
محسن مختار منتصر مهدي ناجي هادي وسيم إسماعيل عبدالرحمن عبدالعزيز عبدالحميد
عبدالفتاح عبدالرحيم عبدالمنعم عبدالحليم توفيق حلمي زكريا عيسى موسى هارون داود سليمان
نوح إدريس أدهم آسر تيم مالك ريان
""")
# names that are also common words (جميلة beautiful, أمل hope, هنا here, مالك
# what's-wrong-with-you): not evidence of a subject or of a proper noun
NAME_WORDS = frozenset("""
جميلة جميله أمل امل نور ملك هدى هدي منى مني فرح رحمة رحمه سماح إيمان ايمان هبة هبه ندى ندي
سحر عزة عزه أماني اماني وفاء صفاء هناء سناء ولاء دعاء شروق نعمة نعمه جهاد حلا لين علا علي على
كريم سامي عادل جمال كمال حازم سيف شريف أمين امين صابر سعيد رشا مها حياة شمس صباح ضحى فجر وردة
ورده زهرة زهره بسمة بسمه سلوى ثناء رجاء أمنية امنية هنا سما جنة جنه دانة عهد غزل سندس فرحة
فرحه حنين تقى ست هانم مي نهى نهي منة منه مالك هادي منير ناجي حافظ صادق ماهر رضا رمضان سيد
فارس سعد نبيل كامل عزيز وحيد كرم عبده لطيفة كاملة عالية لما مودة نسمة نسمه حكمت حميدة وحيدة
جنات وسام سهر غدير نجاة صفية عليا
""".split())
FEM_VOCATIVE = frozenset("""
مدام أستاذة استاذة استاذه أستاذه حبيبتي حبيبتى ماما مامي مامتي أمي امي أما اما طنط تيتة تيته
تيتا ستي ستو ست هانم آنسة انسة دكتورة دكتوره باشمهندسة مهندسة أختي اختي بنتي بنت بت عروسة
عروسه حلوة حلوه جميلة جميله شاطرة شاطره خالتي خالتو عمتي عمتو مراتي ستهم أميرة اميرة بنوتة
بنوته ستنا حاجة حاجه أبلة ابلة أبله ابله ميس مس مدموزيل نينة نينه جدتي حماتي بطلة بطله
زميلتي صاحبتي صديقتي جارتي حبيبة حبيبه شابة صبية مزة ولية وليه
أم ام مرات خالة خاله عمة عمه دادة داده سيدة سيده سيدتي ملكة ملكه قمر برنسيسة أميرتي
""".split())
MASC_VOCATIVE = frozenset("""
باشا أستاذ استاذ عم عمي ابني إبني بني حبيبي حبيبى معلم كابتن ريس باشمهندس دكتور راجل رجل
صاحبي صديقي جدع أخويا اخويا خويا أخي اخي عمو بابا أبويا ابويا بيه حج حاج شيخ برنس ابن خالو
جدو جدي ولد واد كبير أسطى اسطى اسطا أسطا سيدي بطل وحش زميلي جوزي سي
""".split())
# 2fs explicit forms: their presence makes the whole sentence feminine
FEM_FORMS = frozenset("""
عليكي ليكي بيكي فيكي معاكي عندكي منكي خليكي بحبكي عنكي إليكي اليكي حواليكي إزيكي
ازيكي شكلكي بتاعتكي بتاعكي روحتي رحتي كنتي قلتي عملتي شفتي شوفتي جيتي عرفتي فهمتي سمعتي
نسيتي خلصتي وصلتي نمتي أكلتي اكلتي شربتي بقيتي اتأخرتي اتعلمتي اتكلمتي لقيتي جبتي حبيتي
حسيتي قريتي كتبتي لبستي دخلتي خرجتي رجعتي نزلتي طلعتي قعدتي صحيتي ناديتي اخترتي
تعالي اسمعي شوفي استني اقعدي بصي خدي هاتي اشربي نامي قومي اتفضلي ادخلي اطلعي
انزلي اعملي متخافيش ماتخافيش متقلقيش ماتقلقيش متزعليش ماتزعليش اتكلمي ابعتي
عايزاكي عاوزاكي بتحبيني بتعملي هتعملي تعملي بتقولي هتقولي بتروحي هتروحي تروحي هتيجي
بتيجي تقدري هتقدري بتقدري تحبي بتحبي اكتبي اقري اقفلي افتحي ارجعي اصبري
استنيني سيبيني كلميني قوليلي ابعتيلي فاكراني متنسيش ماتنسيش
متتأخريش ماتتأخريش متعمليش ماتعمليش اتأكدي جربي حاولي ركزي اهدي روقي ارتاحي
""".split())
# feminine adjectives / participles that agree with an addressee
FEM_ADJ_RE = re.compile(
    r"^(?:و|ف|مش)?(?:"
    r"[^\s]{2,}انة|[^\s]{2,}انه"                     # تعبانة زعلانة جعانة
    r"|م[^\s]{2,}ة"                                  # مبسوطة متأكدة مستعدة محتاجة
    r"|[^\s]ا[^\s]{2}ة"                             # عارفة شايفة عاملة (not ـه: عايزه is ʕajzu too)
    r"|[^\s]{2,}ية|كويسة|كويسه|حلوة|حلوه|جميلة|جميله|شاطرة|شاطره|جاهزة|جاهزه"
    r"|سعيدة|سعيده|صغيرة|كبيرة|مرتاحة|فاضية|فاضيه|عايزة|عاوزة|ناوية"
    r")$")
MASC_ADJ = frozenset("""
تعبان زعلان جعان عطشان مبسوط عامل عايز عاوز فاكر شايف عارف رايح جاي قاعد نايم فاضي مشغول
كويس جاهز متأكد محتاج مستعد مرتاح صاحي واخد ناوي خايف قلقان مضايق مخنوق مرهق متضايق سهران
فرحان غضبان حزين سعيد متعب واقف ماشي راجع نازل طالع داخل خارج مستني مسافر متجوز عيان
""".split())
SECOND_PRON = frozenset("إنت انت أنت إنتى انتى وانت وإنت وأنت فانت فإنت".split())
# that-you / because-you: a 2nd-person subject for the verb after them
SECOND_CONJ = frozenset("إنك انك لإنك لانك لأنك عشانك علشانك كإنك كانك وإنك وانك".split())
FEM_PRON = frozenset("إنتي انتي أنتي إنتى انتى أنتى وانتي وإنتي وأنتي فانتي فإنتي إنتيه انتيه".split())
FIRST_PERSON = frozenset("أنا انا إني اني إنّي وأنا وانا فأنا لإني لاني لأني عشاني علشاني".split())
THIRD_F = frozenset("هي هيا هى وهي وهيا فهي إنها انها لإنها لانها لأنها عشانها علشانها وهى".split())
THIRD_M = frozenset("هو هوا وهو فهو إنه انه لإنه لانه لأنه عشانه".split())
PLURAL_PRON = frozenset("احنا إحنا واحنا وإحنا هما همه وهما إنتو انتو إنتم انتم وانتو".split())
# legacy name: a 3rd-person subject that is not 3fs
THIRD_M_OR_OTHER = THIRD_M | PLURAL_PRON
# feminine nouns that are subjects: kin, people, institutions (and a few
# without ة); a definite ة-noun is a subject only when it opens its clause
FEM_ANIMATE = frozenset("""
البنت بنت الست ست المرا المرأة الولية أمي امي ماما مامتي مراتي أختي اختي بنتي خالتي عمتي
تيتة تيته جدتي ستي حماتي صاحبتي جارتي جارتنا زميلتي مديرتي الدكتورة الممرضة المديرة الموظفة
البياعة الشغالة العروسة الطفلة البنوتة الأم الام الزوجة الأخت الاخت المذيعة الممثلة المطربة
الملكة الأميرة المدرّسة المعلمة الأستاذة الاستاذة الطالبة التلميذة الجارة الحماة الخالة
العمة الجدة طنط خالتو عمتو مامته مامتها مامتك مامتنا أمه امه أمها امها أمك امك
أخته اخته أختها اختها أختك اختك بنته بنتها بنتك بنتنا مراته مرات خالته عمته جدته ستها صاحبته
صاحبتها صاحبتك زميلته زميلتها الحكومة الوزارة الشركة الإدارة الادارة الشرطة النيابة المحكمة
الوكالة الهيئة اللجنة الجريدة القناة الصحيفة الدولة الرئاسة المنظمة الجمعية
الشبكة المؤسسة الوزيرة الرئيسة المحافظة الفنانة اللاعبة البطلة الكاتبة الصحفية الشاعرة الأسرة
العيلة العيله القطة القطه البقرة الفرخة الكلبة
المدام الهانم الأبلة الابلة الميس الدادة الحاجة الضيفة الزبونة العميلة المريضة المضيفة
السكرتيرة الراقصة المهندسة المحامية القاضية المدربة الجدة البطلة الطفلة الصغيرة واحدة
بنوتة بنوته عروسة الحكومه الشركه
""".split())
FEM_NOUNS = FEM_ANIMATE | frozenset("""
مصر الدنيا الشمس الأرض الارض النار الحرب الدار العين الإيد الايد الريح البلد الحياة الكهربا
الكهرباء السما الدنيا العصا الرجل
إنجلترا انجلترا فرنسا ألمانيا المانيا إيطاليا ايطاليا أمريكا امريكا روسيا تركيا إسبانيا اسبانيا
البرتغال هولندا بلجيكا اليونان كندا الهند إسرائيل اسرائيل سوريا ليبيا تونس قطر دبي أوروبا اوروبا
أفريقيا افريقيا آسيا اسيا القاهرة إسكندرية اسكندرية الإسكندرية الاسكندرية غزة طنطا بنها
""".split()) - {"الرجل"}
MASC_SUBJ = frozenset("""
الولد ولد الراجل أبويا ابويا بابا جوزي أخويا اخويا ابني إبني جدي عمي خالي صاحبي جاري زميلي
المدير الدكتور الأستاذ الاستاذ المدرس الظابط العسكري البواب السواق الموظف الوزير الرئيس
أبوه ابوه أبوها ابوها أبوك ابوك جوزها جوزك أخوه اخوه أخوها اخوها ابنه ابنها ابنك
""".split())
_ADVERBS = frozenset("""
كمان برضه برضو بس خلاص لسه لسة أصلا اصلا أصلاً اصلاً فعلا فعلاً قد يدوب امبارح إمبارح النهارده
النهاردة دلوقتي ساعتها وقتها بعدها قبلها فجأة فجأه أخيرا اخيرا أخيراً اخيراً بجد طبعا طبعاً
خالص تاني بسرعة بسرعه الصبح بالليل ليلتها يومها ما مش لا
""".split())
# words after which a noun opens a clause (so is a subject, not an object)
_CLAUSE_OPEN = frozenset("""
و ف لما لو إن ان إنّ أن لأن لان عشان علشان بس لكن لاكن بعدين وبعدين ولما ولو وإن وان
يعني حتى حتي كأن كإن ولكن أما اما بينما لحد لغاية لغايه ده دي
""".split())
_REL = frozenset("اللي اللى الي إللي".split())
_QUANT_PRON = frozenset("كلها كلهم كله كلنا الاتنين التلاتة".split())
# definite adverbials of time / place opening a clause (الصبح صحيت بدري)
_DEF_TIME = frozenset("""
النهارده النهاردة الصبح الضهر العصر المغرب الليلة الليله السنة السنه الأسبوع الاسبوع الشهر
الأول الاول التاني الآخر الاخر الحمد الآن الان البارح امبارح البارحة الأيام الايام الساعة
الساعه البيت الشغل المدرسة الجامعة الشارع الحمام المطبخ هنا اليوم الوقت المرة المره
""".split())
_ME = frozenset("بيا ليا عليا معايا فيا مني عندي وراي".split())
_GOD = frozenset("الله ربنا والله وربنا".split())
_DEMONSTRATIVE = frozenset("ده دي دا دول دى ديه دة".split())
# feminine heads of a construct whose partner may be masculine (مرات خالي)
_FEM_HEADS = frozenset("""
مرات بنت أم ام ست أخت اخت مامت خالة خالت عمة عمت جدة صاحبة صاحبت مرت حماة حمات طنط
""".split())
_QUESTION = frozenset("""
إيه ايه ليه فين إزاي ازاي امتى إمتى مين كام هل أيه اية
""".split())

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
نك ميكانيك ديسك شاك
""".split())
_K_ROOTS = ("ضحك", "مسك", "حرك", "شارك", "شترك", "بارك", "شك", "فك", "ترك", "درك",
            "ملك", "هلك", "سلك", "فبرك", "حك", "دك", "فرك", "عرك", "برك", "تحرك")
_K_PREFIXES = ("", "ي", "بي", "هي", "ت", "بت", "هت", "ن", "بن", "هن", "أ", "ا", "ب",
               "ه", "ما", "م", "ات", "يت", "بيت", "هيت", "تت", "بتت", "هتت", "نت",
               "بنت", "هنت", "أت", "مت", "ميت", "مات", "مبي", "متت")
_K_STEM_BASE = (_K_NOUNS | frozenset(p + r for r in _K_ROOTS for p in _K_PREFIXES)
                | frozenset("بك فك شك".split()))
# ت-final words that are not perfect verbs
_T_NOUN_BASE = frozenset("""
وقت بنت ست أخت اخت تحت سبت تخت بخت صمت كبت زفت نت انترنت إنترنت دلوقت لوقت زيت بيت
جت كنت الوقت عفريت كبريت توقيت صوت موت كويت الكويت بيروت تابوت ياقوت قوت سكوت
""".split()) - {"كنت"}

_K_NOT_STEM = frozenset("يقلللك أهلك اهلك".split())     # أهلك your family, not أهلك destroyed
_K_STEM = (_K_STEM_LEX | _K_STEM_BASE) - _K_NOT_STEM
_T_NOUN = _T_NOUN_LEX | _T_NOUN_BASE
_T_VERB = _T_VERB_LEX


def use_word_sets(k_stem=None, t_noun=None, t_verb=None):
    """Replace the lexicon-derived word sets (from the live tree's words.tsv)."""
    global _K_STEM, _T_NOUN, _T_VERB
    if k_stem is not None:
        _K_STEM = (frozenset(k_stem) | _K_STEM_BASE) - _K_NOT_STEM
    if t_noun is not None:
        _T_NOUN = frozenset(t_noun) | _T_NOUN_BASE
    if t_verb is not None:
        _T_VERB = frozenset(t_verb)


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
    m = _DEFINITE.match(w)
    if m and not w.startswith(("لك", "للك")) and len(w) - m.end() >= 2:
        return False                # (بالك, حالك: no stem after the "article")
    if w in _K_STEM or _strip_clitic(w) in _K_STEM:
        return False
    # بالبنك / لشباك: a proclitic on a stem-ك noun (not on a verb root: ولادك is
    # wi-laːd-ak, not و + ل + ادك)
    cand = re.sub(r"^(?:و|ف)?(?:ب|ل|ك)", "", w)
    if len(cand) >= 3 and cand != w and cand in (_K_NOUNS | _K_STEM_LEX):
        return False
    return len(w) >= 3


def k_gender_written(word: str, lex=None) -> bool:
    """True when a ك after a long vowel is written for the masculine: the
    long vowel is the host's own suffix, and the feminine object would be
    spelled ـكي -- a feminine participle + -aːk (عايزاك ʕajzaːk, 2fs
    عايزاكي) or a plural verb + -uːk (شافوك, بيحبوك; 2fs شافوكي). Those are
    never rewritten to -ki. A long vowel of the host itself (عليك, ليك, معاك,
    أبوك, يخليك, عصاك) is spelled ـك in both genders and stays a cue target."""
    from .lexicon import ADJF
    w = word[:-1] if word.endswith("كش") else word
    if w.endswith("اك") and len(w) > 4:
        stem = w[:-2]
        for host in (stem + "ة", stem + "ه"):
            if _lex_tag(lex, host) & ADJF or FEM_ADJ_RE.match(host) or host in _FEM_STATES:
                return True
    if w.endswith("وك") and len(w) > 4:
        host = w[:-1]
        if re.match(r"^(?:و|ف)?(?:ب|ه|ح|م|ما)?[يتن][\u0621-\u064A]{2,}و$", host):
            return True             # بيحبوك, هيشوفوك, تقولوك
        if verb_person(host + "ا", lex) == "pl" or _lex_tag(lex, host + "ا") & 1023:
            return True             # شافوك, قالوك (شافوا, قالوا)
        if lex is not None and lex.is_ambiguous(host + "ا"):
            return True
        if lex is not None and host[:-1] in lex.verbs:   # شاف -> شافوك is شافوا + ك
            return True
    return False


_T_SHAPE = re.compile(r"[" + V + r"][^" + V + r"ː]t$")
_T_LONG_SHAPE = re.compile(r"[ei]ːt$")


def t_perfect(word: str, ipa: str, third: bool = False) -> bool:
    """Shape rule: True when a ت-final word reads as a 1s/2ms perfect (-t)
    that has a 2fs (-ti) and a 3fs (-it) twin."""
    w = word
    if not w.endswith("ت") or _DEFINITE.match(w):
        return False
    if w in _T_NOUN or _strip_clitic(w) in _T_NOUN:
        return False
    plain = ipa.replace("ˈ", "").replace("ˌ", "")
    nucl = len(re.findall("[" + V + "]", plain))
    if (re.match(r"^(?:و|ف)", w) and re.match(r"^(?:wi|wu|wo|w|fa|fi)", plain) and len(w) > 3
            and w not in _T_VERB):
        nucl -= 1          # the clitic's vowel: وروحت wiruħt is the hollow ruħt (not فهمت)
    if _T_SHAPE.search(plain):
        return nucl >= 2 if third else nucl >= 1
    if not third and _T_LONG_SHAPE.search(plain) and nucl >= 2:
        return True          # لقيت laʔeːt -> laʔeːti, نسيت nisiːt -> nisiːti
    return False


# ── IPA rewrites (one word, before finish_word / stress) ────────────────────
_SYNCOPE = re.compile(r"([" + V + r"]ː?)([^" + V + r"ː])[iue]([^" + V + r"ː])it")


def fem_k(ipa: str, lowered: bool = False) -> str:
    """-ak -> -ik, -Vːk -> -Vːki, -akʃ -> -ikiːʃ (2fs object / possessive).
    After ħ / ʕ (and an emphatic: ``lowered``) the short i is e, as the
    voice writes it (روحكي ruːħek, وجعكي wiɡʕek)."""
    if re.search(r"[aɑ]kʃ$", ipa):
        return ipa[:-3] + "ikiːʃ"
    if re.search(r"[" + V + r"]ːkʃ$", ipa):
        return ipa[:-1] + "iːʃ"
    if re.search(r"[" + V + r"]ːk$", ipa):
        return ipa + "i"
    if re.search(r"[aɑe]k$", ipa):
        low = lowered or re.search(r"[ħʕ][aɑe]k$", ipa)
        return ipa[:-2] + ("ek" if low else "ik")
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


# 1s/2ms perfect + clitic (after its -t) -> 3fs -it + clitic
_CLITIC_3FS = {
    "u": "u", "aha": "ha", "uhum": "hum", "ini": "ni", "ina": "na", "ukum": "kum",
    "ak": "ak", "ik": "ik", "ili": "li", "ilu": "lu", "ilha": "laha", "ilak": "lak",
    "ilik": "lik", "ilna": "lina", "ilhum": "luhum", "ilkum": "lukum",
}
_CLITIC_SPELL = re.compile(r"ت(?:ه|ها|هم|ني|نا|كم|ك|لي|له|لها|لك|لنا|لهم|لكم)$")
_CLITIC_IPA = re.compile(r"^(.*[" + V + r"]ː?[^" + V + r"ː])t(" +
                         "|".join(sorted(_CLITIC_3FS, key=len, reverse=True)) + r")$")


def third_f(ipa: str) -> str:
    """1s perfect -t -> 3fs -it, with Cairene syncope (fihimt -> fihmit); with
    a clitic, katabtu -> katabitu, ʔaʕadtilha -> ʔaʕaditlaha."""
    if ipa.endswith("t"):
        w = ipa[:-1] + "it"
        w = _SYNCOPE.sub(r"\1\2\3it", w)
        return re.sub(r"([ħʕ])it$", r"\1et", w)
    m = _CLITIC_IPA.match(ipa)
    if m and len(re.findall("[" + V + "]", m.group(1))) >= 2:
        w = m.group(1) + "it" + _CLITIC_3FS[m.group(2)]
        return _SYNCOPE.sub(r"\1\2\3it", w)
    return ipa


def fem_inta(ipa: str) -> str:
    return re.sub(r"inta$", "inti", ipa)


# ── cue detection ───────────────────────────────────────────────────────────
_KASRA_SUFFIX = re.compile("[كت]ِ(?![ء-ي])")
_FATHA_SUFFIX = re.compile("[كت]َ(?![ء-ي])")
_FEM_KI = re.compile(r"^[ء-ي]{2,}[^ي]كي(?:ش)?$")
# ـكي that is not the 2fs pronoun: roots in كي (حكي بكي اشتكي), nisba adjectives
# and names in -سكي (تركي, ملكي, ليفاندوفسكي)
_KI_NOT = re.compile(r"(?:حكي|بكي|شكي|سكي|زكي|ذكي|مكي|تركي|ملكي|بنكي|فلكي|سلكي|حركي|شركي|"
                     r"تيكي|نيكي|ريكي|ميكي|دكي|ركي|شتكي|روكي|انكي|وكي|لكي|تكي)(?:ش)?$")
# -يكي after a long ii: يخليكي, يديكي, عليكي, فيكي (not أمريكي, كلاسيكي)
_FEM_IKI = re.compile(r"(?:لي|دي|في|بي|علي|ولي)كي(?:ش)?$")
# يا + these is an exclamation, not an address (يا خسارة, يا فرحتي)
_EXCLAM = frozenset("""
جماعة جماعه حضرة رجالة خسارة خساره حلاوة حلاوه فرحة فرحتي خيبة خيبتي حسرة حسرتي مصيبة
مصيبتي نهار ليلة ليلتي داهية داهيه دهوتي ريت ريتني سلام ساتر رب ربي لهوي لهوتي سلامة
سلامه بركة بركه شماتة
""".split())
_HARAKAT = re.compile("[ً-ْ]")
# a feminine adjective / participle is the addressee's when nothing else is its
# subject: it opens the text, or follows one of these
_ADDR_ADJ_BEFORE = frozenset("""
إنت انت أنت إنتي انتي مش لسه لسة كمان شكلك باينك بانك لو ولا يعني بقيتي بقيت كنتي
ليه إزاي ازاي أكيد اكيد بجد حضرتك مانتي مانت طب طيب إنتى انتى
""".split())


_PAUSE = "\u2016"


def _bare(w):
    return _HARAKAT.sub("", w)


def _voc_target(words, i):
    """The vocative target after يا at position i (يا + X, or ياX fused)."""
    w = words[i]
    if w == "يا" and i + 1 < len(words):
        return words[i + 1]
    if w.startswith("يا") and len(w) > 3 and (w[2:] in FEMALE_NAMES or w[2:] in MALE_NAMES
                                              or w[2:] in FEM_VOCATIVE or w[2:] in MASC_VOCATIVE):
        return w[2:]
    return None


def _lex_tag(lex, w):
    return lex.tag(w) if lex is not None else 0


def _is_fem_adj(w, lex=None):
    from .lexicon import ADJF
    if w.startswith("ال"):
        return False
    if _lex_tag(lex, w) & ADJF:
        return True
    return bool(FEM_ADJ_RE.match(w))


def _is_masc_adj(w, lex=None):
    from .lexicon import ADJM
    w0 = re.sub(r"^(?:و|ف|مش)", "", w) if len(w) > 4 else w
    if w in MASC_ADJ or w0 in MASC_ADJ:
        return True
    return bool(lex is not None and (w in lex.adjectives or w0 in lex.adjectives
                                     or _lex_tag(lex, w) & ADJM))


_EVALUATIVE = frozenset("""
كويس كويسة كويسه حلو حلوة حلوه جميل جميلة جميله كبير كبيرة كبيره صغير صغيرة صغيره مهم مهمة
جديد جديدة قديم قديمة عادي عادية طبيعي طبيعية واضح واضحة صعب صعبة سهل سهلة غالي غالية رخيص
رخيصة كتير كتيرة قليل قليلة بعيد بعيدة قريب قريبة طويل طويلة قصير قصيرة ممكن ممكنة لازم
""".split())
_STATE_RE = re.compile(r"^(?:[^\s]{2,}ان|[^\s]ا[^\s]{2}|م[^\s]{2,})[ةه]?$")


def _is_state(w, lex, g, loose=False):
    """An adjective / participle that says how a person is (تعبانة, عاملة,
    مبسوطة, فاكرة), not an evaluative one (كويسة, كبيرة, مهمة); a م-word
    only when the paradigm lexicon has it as an adjective (not مشكلة).
    ``loose``: after شكلك / لو / مش ..., any feminine adjective."""
    w0 = re.sub(r"^(?:و|ف)", "", w) if len(w) > 4 else w
    if g == "m":
        return w0 in MASC_ADJ and w0 not in _EVALUATIVE
    from .lexicon import ADJF
    tagged = bool(_lex_tag(lex, w0) & ADJF)
    if loose:
        return tagged or not w0.startswith("م") or w0 in _FEM_STATES
    if w0 in _EVALUATIVE or w in _EVALUATIVE:
        return False
    if w0.startswith("م"):
        return tagged or w0 in _FEM_STATES
    return bool(_STATE_RE.match(w0)) and (tagged or bool(FEM_ADJ_RE.match(w0)))


_FEM_STATES = frozenset("""
مبسوطة مبسوطه متأكدة متاكدة محتاجة مستعدة مشغولة مرتاحة مرهقة مضايقة متضايقة مخنوقة مستنية
مسافرة متجوزة مصدقة مصممة متعودة مستغربة متخيلة منتظرة مهتمة متوترة مكسوفة مقتنعة
""".split())
# participles that take a verb (عارفة أقول, عايزة أروح): before a 1s verb the
# participle is the speaker's
_COMPLEMENT_TAKERS = frozenset("""
عارف عايز عاوز محتاج قادر ناوي مستعد خايف فاكر حاسس حاسة مضطر متعود بحاول مستني
""".replace("حاسة", "").split())
_ADDR_STRONG = frozenset("شكلك باينك بانك لو حضرتك بقيتي كنتي مانتي إنتي انتي".split())


# spellings the paradigm tags call 2fs that are the same in the masculine
# (a defective imperative + clitic: خليني, وريني, خليه are xalliːni ... for
# both) or as often something else (عينيها her eyes, فرحتي my joy)
_NOT_2FS = frozenset("""
خليه خليها خليهم خليني خلينا وريني وريه وريها اديني اديه اديها ادينا عينيها عينيه جسدي مهدي
شوشي كنتاكي إيناكي فرحتي ورديه بوسي طعميه طعمية عاملي نقطي دوبي صبيه سودي عبري دربي مدي مديه
قللي فزي خمي حصلي حصلت كوني وسطينا عدي سيبي
""".split()) - {"سيبي"}


def dative_li_host(w, lex=None):
    """True when w is a verb in ـل + ي that also reads as the masculine +
    the 1s dative لي (تقولي tiʔulli, قولي ʔulli, بتشيلي): the host without
    the ي is a masculine imperfect or imperative."""
    from .lexicon import P23, IMPMS, P3MS, NOUN, NPOSS, ADJF, ADJM, ADJP
    if not w.endswith("لي") or w.endswith("يلي") or len(w) < 4:
        return False
    if lex is not None and (lex.tag(w) & (NOUN | NPOSS | ADJF | ADJM | ADJP) or w in lex.adjectives):
        return False                # بالي my mind, عالي high, مالي what's it to me
    host = w[:-1]
    if lex is not None and lex.tag(host) & (P23 | IMPMS | P3MS):
        return True
    return bool(re.match(r"^(?:و|ف)?(?:ب|ه|م|ما)?ت[\u0621-\u064A]{2,}ل$", host)) or host in ("قول", "شيل")


def _imp_fs_like(w, lex):
    """w is an ms imperative + the fs ـي (روحي, اسألي, قومي), whatever else
    the spelling may be (روحي my soul, اسألي ask-me)."""
    from .lexicon import IMPMS, NOUN, NPOSS, ADJF, ADJM, ADJP
    if w in FEM_FORMS:
        return True
    if lex is None or not w.endswith("ي") or len(w) < 3 or lex.tag(w) & (NOUN | NPOSS | ADJF | ADJM | ADJP):
        return False                # (عيني عيني: my eye)
    if lex.is_ambiguous(w) and (lex.default_kind(w) or ("",))[0] not in ("imp", "impf", "perf"):
        return False                # the voice's reading is a noun (عيني ʕeːni)
    h = w[:-1]
    return bool(lex.tag(h) & IMPMS) or lex.is_ambiguous(h) and any(
        f.tense == "imp" and f.person == "ms" and not f.clitics for _, fl in lex.form_rows(h) for f in fl)


def _is_2fs_form(w, lex=None):
    """How surely w is an explicitly 2fs word: 1 (a 2fs form of the paradigm
    lexicon, a ـكي pronoun, the listed forms), 0.5 (a 2fs verb + ي whose
    spelling is also the masculine + dative لي: تقولي tiʔuːli / tiʔulli,
    قولي, تشيلي), 0. A half cue never turns a sentence feminine on its own
    (the threshold is 1): it needs a second cue."""
    from .lexicon import P2FS, K2FS
    if w in FEM_FORMS:
        return 1
    if (_FEM_KI.match(w) and not _KI_NOT.search(w) or _FEM_IKI.search(w)) and not w.startswith("ال"):
        return 1
    if w in _NOT_2FS or (len(w) > 4 and w[0] in "وف" and w[1:] in _NOT_2FS):
        return 0
    # a 2fs negative (ما تقلقيش, متتأخريش): ـيش on a t-imperfect; ـليش is
    # also the masculine + لي (متقوليش matʔulliːʃ)
    if re.match("^(?:م|ما)?ت[\u0621-\u064A]{2,}يش$", w):
        return 0.5 if w.endswith("ليش") else 1
    # an ambiguous spelling counts when all its paradigm readings are 2fs
    # (the tag is AND-ed over them) -- unless the voice's own reading is
    # another word (روحي my soul, beside the shadow imperative ruːħi)
    if lex is None or w.startswith("ال") or lex.is_ambiguous(w) and lex.voice_is_other(w):
        return 0
    m = lex.tag(w)
    # ـكي: only that spelling is 2fs (ملاك, شفتك are read -ak as well)
    if m & K2FS and not w.endswith("ك") and not w.endswith("كش"):
        return 1
    if not m & P2FS:
        return 0
    # verb + لي merged with a final ـول / ـال / ـيل stem (تقولي = tiʔul-li)
    if w.endswith("لي") and not w.endswith("يلي"):
        return 0.5                      # تقولي, قولي, تشيلي: stem-ل + ي = stem + لي
    mm = re.match("^(.*[^ي])ي((?:ه|ها|هم|نا|ني|لي|له|لها|لنا|لهم|ش|نيش|ليش|هاش|هوش|هومش)?)$", w)
    if mm and len(mm.group(1)) >= 2:
        stem = mm.group(1)
        # the same word without the 2fs ي is another form (تعرفي / تعرف,
        # اعمليه / اعمله, ما تقلقيش / تقلق, متخافيش / تخاف)
        hosts = {stem + mm.group(2), stem, re.sub("^(?:م|ما)", "", stem)}
        if any(h and (lex.tag(h) or lex.is_ambiguous(h) or h in lex.verbs) for h in hosts):
            return 1
    return 1
    if lex is not None and not w.startswith("ال") and not lex.is_ambiguous(w):
        m = lex.tag(w)
        # ـكي: only that spelling is 2fs (ملاك, شفتك are read -ak as well)
        if m & K2FS and not w.endswith("ك") and not w.endswith("كش"):
            return True
        if m & P2FS:
            return True
    return False


# verbs of seeing / finding / leaving whose ـك object can carry a predicate
# (شافتك مرهقة, لقيتك تعبانة, سبتك نايمة)
_PRED_VERB = re.compile("^(?:و|ف)?(?:ما|م)?(?:ب|ه)?(?:شاف|شوف|شف|لقي|لاقي|لقا|لقت|ساب|سيب|سب|خلي|خلت|حس|سمع|"
                        "يشوف|تشوف|يلاقي|تلاقي|نشوف|أشوف|اشوف|ألاقي|الاقي)[\u0621-\u064A]*ك$")


def _is_verb_k(w, lex=None):
    """A verb of seeing / finding / leaving + the ـك object, whose predicate
    describes the addressee (not عربيتك جديدة: the adjective is the car's)."""
    return bool(_PRED_VERB.match(w))


def addressee_cues(words, lex=None, qmarks=None):
    """(feminine score, masculine score) for one text (bare words, a pause
    is ``_PAUSE``; ``qmarks``: {index of a pause: True when it is a ؟})."""
    qmarks = qmarks or {}
    fem = masc = 0
    n = len(words)
    # is word i in a question clause (a question word in it, or a ؟ after it)
    questions, k = [False] * n, 0
    while k < n:
        e = k
        while e < n and words[e] != _PAUSE:
            e += 1
        q = any(x in _QUESTION for x in words[k:e]) or qmarks.get(e, False)
        for m in range(k, e):
            questions[m] = q
        k = e + 1
    for i, w in enumerate(words):
        if w == _PAUSE:
            continue
        prev = words[i - 1] if i and words[i - 1] != _PAUSE else ""
        nxt = words[i + 1] if i + 1 < n and words[i + 1] != _PAUSE else ""
        nxt2 = words[i + 2] if i + 2 < n and nxt and words[i + 2] != _PAUSE else ""
        if w in FEM_PRON:
            fem += 2
        elif (w in SECOND_PRON or w in SECOND_CONJ) and nxt:
            # (إنك تعبانة / عشانك زعلانة: after that-you the predicate is the addressee's too)
            if nxt.startswith("ال") and re.search("[ةه]$", nxt) and len(nxt) > 4 and \
                    _is_fem_adj(nxt[2:], lex):
                fem += 2                    # إنت الوحيدة اللي ...
            elif _is_fem_adj(nxt, lex) or \
                    nxt in ("مش", "لسه", "لسة", "كمان", "برضه") and _is_fem_adj(nxt2, lex):
                fem += 2
            elif _is_masc_adj(nxt, lex) or \
                    nxt in ("مش", "لسه", "لسة", "كمان", "برضه") and _is_masc_adj(nxt2, lex):
                masc += 2
        f2 = _is_2fs_form(w, lex)
        if not prev and nxt and _imp_fs_like(w, lex) and _imp_fs_like(nxt, lex):
            fem += 1                    # روحي اسألي, قومي نامي: two fs imperatives in a row
        if f2:
            fem += f2
        elif prev in _ADDR_ADJ_BEFORE and prev not in SECOND_PRON and prev not in FEM_PRON \
                or not prev and nxt not in THIRD_F and nxt not in FIRST_PERSON and nxt not in THIRD_M:
            # عاملة إيه؟ / شكلك تعبانة / لو تعبانة: the addressee's adjective;
            # opening a clause only a state of a person (not كبيرة / مهمة ...).
            # A subjectless participle is the speaker's as often as the
            # addressee's (مش عارفة أقولك إيه): full weight in a question, after
            # شكلك / لو / حضرتك ..., before a 2nd-person verb; none before a 1s
            # verb; half otherwise.
            opening = not prev
            g = None
            if _is_fem_adj(w, lex) and w not in FEMALE_NAMES and _is_state(w, lex, "f", loose=not opening):
                g = "f"
            elif _is_masc_adj(w, lex) and (not opening or _is_state(w, lex, "m")):
                g = "m"
            if g:
                after = [verb_person(x, lex) for x in words[i + 1:i + 3] if x != _PAUSE]
                prev2 = words[i - 2] if i > 1 and prev else ""
                w0 = re.sub(r"^(?:و|ف|مش)", "", w)
                if "1s" in after[:1] and w0[:-1] in _COMPLEMENT_TAKERS:
                    wt = 0                  # مش عارفة أقولك إيه: the speaker
                elif questions[i] or prev in _ADDR_STRONG or prev2 in _ADDR_STRONG or \
                        any(a in ("2fs", "23") for a in after):
                    wt = 1
                else:
                    wt = 0.5
                if g == "f":
                    fem += wt
                else:
                    masc += wt
        # شافتك مرهقة / لقيتك تعبانة: a feminine predicate of the ـك object
        if prev and prev.endswith("ك") and is_k_suffix(prev) and _is_fem_adj(w, lex) \
                and w not in FEMALE_NAMES and not w.startswith("ال") and _is_verb_k(prev, lex):
            fem += 1                    # (not عربيتك جديدة: there the adjective is the car's)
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


_START_VOC = re.compile(r"^\s*([ء-ي]+)\s*[،,!]")
_END_VOC = re.compile(r"[،,]\s*([ء-ي]+)\s*[؟?!.]*\s*$")


def detect_addressee(text: str, lex=None):
    """'f' when the text has a feminine-addressee cue that outweighs any
    masculine one, 'm' when it has a masculine cue, else None."""
    raw_fem = len(_KASRA_SUFFIX.findall(text))
    raw_masc = len(_FATHA_SUFFIX.findall(text))
    toks = re.findall("[ء-يً-ْ]+|[،,.؟?!:;؛…]+", text)
    words = [_PAUSE if re.match("[،,.؟?!:;؛…]", w) else _bare(w) for w in toks]
    qmarks = {i: True for i, w in enumerate(toks) if "؟" in w or "?" in w}
    qmarks[len(toks)] = False
    fem, masc = addressee_cues(words, lex, qmarks)
    # a name opening or closing the text before / after a comma is a vocative
    bt = _bare(text)
    for m in (_START_VOC.match(bt), _END_VOC.search(bt)):
        if m:
            if m.group(1) in FEMALE_NAMES:
                fem += 2
            elif m.group(1) in MALE_NAMES:
                masc += 2
    fem += 2 * raw_fem
    masc += 2 * raw_masc
    if fem >= 1 and fem >= masc:
        return "f"
    if masc >= 1:
        return "m"
    return None


# ── person of a ت-perfect from context ──────────────────────────────────────
_NOT_SUBJECT = frozenset("""
الله لله والله بالله دلوقتي لوقتي ساعتها وقتها ساعتي ساعات أوقات اوقات الساعة الساعه
""".split())
_VERB_TAGS = 1 | 2 | 4 | 8 | 256 | 512 | 128     # lexicon P3FS P2FS P1S P3MS P23 PPL K2FS
# -ات plurals of people (they take a plural verb as often)
_HUMAN_AT = frozenset("البنات الستات السيدات الطالبات الأمهات الامهات الأخوات الاخوات الزميلات".split())
# intransitive verbs of change (no place object, unlike وصل / رجع / نزل): any
# definite non-human noun after them is the subject (زادت الأسعار, باظت الدنيا)
CHANGE_VERBS = frozenset("""
حصل خلص بدأ ابتدى زاد قل نقص غلي غلى اتغير اتحسن باظ ضاع وقع مات اتكسر انكسر اتقطع اتقفل
اتفتح اتلغى اتأجل اتأخر انتهى اتنشر اتسرق اتحرق ولع هدي برد سخن نشف اتملى فضي
انتشر تراجع ارتفع انخفض تزايد تحسن تدهور استمر توقف تأخر انهار اشتعل اندلع تصاعد تراكم
تضاعف تغير تطور تقدم تجدد تكرر عاد ظهر اختفى تأجل ألغي انطلق تواصل استقر هبط
""".split())
# news-register verbs whose subject follows them (أصدرت النقابة بيان, أعلنت
# الوزارة): any definite feminine noun or -ات plural right after is the subject
NEWS_VERBS = frozenset("""
أصدر اصدر أعلن اعلن أكد اكد قرر نفى كشف أشار اشار أوضح اوضح طالب رفض وافق نشر شهد سجل حقق
قدم أطلق اطلق استضاف نظم واصل أعربت أعرب اعرب أفاد افاد ذكر قال أضاف اضاف دعا حذر هدد
استقبل افتتح ناقش بحث تابع تلقى أجرى اجرى اتخذ أقر اقر صرح أبدى ابدى نجح فاز خسر
""".split())
_BROKEN_PL = re.compile(r"^(?:[أا][\u0621-\u064A]{2}ا[\u0621-\u064A]"     # أفعال: أسعار أخبار
                        r"|[\u0621-\u064A]{2}و[\u0621-\u064A]"            # فعول: هدوم فلوس دروس
                        r"|[\u0621-\u064A]وا[\u0621-\u064A]ي?[\u0621-\u064A]"  # فواعل: شوارع
                        r"|م[\u0621-\u064A]ا[\u0621-\u064A]ي?[\u0621-\u064A])$")  # مفاعل(يل): مشاكل مصاريف


def _fem_capable(w):
    """A noun (with or without ال) that can be the subject of a 3fs verb: a
    ة / -ات noun, a feminine noun, or a broken plural (non-human plurals take
    the 3fs: الأسعار زادت, الهدوم نشفت). A bare masculine singular (الشغل,
    الأكل) cannot: خلصت الشغل is "I finished the work"."""
    st = w[2:] if w.startswith("ال") else w
    if w in FEM_NOUNS or re.search("(?:[ةه]|ات)$", st):
        return True
    return bool(_BROKEN_PL.match(st)) and w not in _HUMAN_PL


_HUMAN_PL = frozenset("الناس الولاد العيال الرجالة الشباب الستات البنات الطلبة الأهالي الاهالي الجماعة".split())
# time / measure nouns: an adverbial after an intransitive verb (فضلت ساعة)
_TIME_NOUNS = frozenset("""
ساعة ساعه مدة مده فترة فتره سنة سنه مرة مره ليلة ليله شوية شويه دقيقة دقيقه لحظة لحظه
جمعة جمعه حبة حبه طول
""".split())
# verbs whose subject follows them as often as not and which take no object:
# a feminine noun after them is the subject (حصلت مشكلة, وصلت رسالة, خلصت الحفلة)
INTRANSITIVE = frozenset("""
حصل وصل جه جا فضل خلص بدأ ابتدى وقع ظهر اختفى ضاع باظ اتكسر انكسر اتقطع اتقفل اتفتح اتلغى
اتأجل اتأخر عدى فات قام مات اتولد غلي غلى نزل طلع رجع جرى اتغير اتحسن زاد قل نقص هدي ولع
اتحرق اتسرق انتهى اتنشر اتعمل اتباع اتصلح اتشال وقف اشتغل
""".split())
_POSS_FEM = re.compile(r"(?:تي|تك|تنا|ته|تها|تهم|تكم)$")


def _is_fem_subject(w, lex=None, strict=False, opening=False):
    """A feminine subject word: هي, a feminine noun, a female name; with
    ``strict`` only animate ones (a noun after the verb is usually its object
    unless it is a person or an institution)."""
    if " " in w or w in _NOT_SUBJECT:
        return False
    for w0 in ((w, w[1:]) if len(w) > 3 and w[0] in "وف" else (w,)):
        if w0 in THIRD_F or w0 in FEM_ANIMATE or (w0 in FEMALE_NAMES and w0 not in NAME_WORDS):
            return True
        if not strict and w0 in FEM_NOUNS:
            return True
    if strict:
        return False
    w0 = w[1:] if len(w) > 3 and w[0] in "وف" and not w.startswith(("فا", "وا")) else w
    if w0.startswith("ال") and len(w0) > 4 and (w0.endswith("ة") or w0.endswith("ه") and not w0.endswith(("اه", "له"))):
        return True
    if w0.startswith("ال") and len(w0) > 5 and w0.endswith("ات") and w0 not in _HUMAN_AT:
        return True                             # الامتحانات خلصت, الحاجات غليت (non-human plural)
    if opening and re.search("[ة]$", w0) and len(w0) > 3 and w0 not in _TIME_NOUNS \
            and w0 not in _ADVERBS and not _is_fem_adj(w0, lex) and not w0.endswith("ية") or \
            opening and w0 in ("حاجة", "حاجه"):
        return True                             # شركة أبل أعلنت, حاجة غريبة حصلت
    if _POSS_FEM.search(w0) and len(w0) >= 5 and lex is not None and not lex.is_ambiguous(w0) \
            and not lex.tag(w0) & _VERB_TAGS:
        return True                             # عربيتي, صورتك, شركتنا, مراته
    return False


def _is_masc_subject(w):
    for w0 in ((w, w[1:]) if len(w) > 3 and w[0] in "وف" else (w,)):
        if w0 in THIRD_M or w0 in MASC_SUBJ or (w0 in MALE_NAMES and w0 not in NAME_WORDS):
            return True
    return False


def pron_person(w):
    """The person a pronoun word stands for, or None."""
    if w in FEM_PRON:
        return "2fs"
    if w in SECOND_PRON or w in SECOND_CONJ:
        return "2"
    if w in FIRST_PERSON:
        return "1s"
    if w in THIRD_F:
        return "3fs"
    if w in THIRD_M:
        return "3ms"
    if w in PLURAL_PRON:
        return "pl"
    return None


_IMPF_3MS = re.compile(r"^(?:و|ف)?(?:(?:ب|ه|ح)ي[ء-ي]{2,}|(?:م|ما)(?:ب|ه)?ي[ء-ي]{2,}ش)$")
_IMPF_T = re.compile(r"^(?:و|ف)?(?:(?:ب|ه|ح)ت[ء-ي]{2,}|(?:م|ما)(?:ب|ه)?ت[ء-ي]{2,}ش)$")
_IMPF_1P = re.compile(r"^(?:و|ف)?(?:ب|ه|ح)ن[ء-ي]{2,}$")
_NOT_IMPF = frozenset("""
بيت بيتي بيتك بيته بيتنا بنت بنتي بنات بنك تحت تاني تالت تليفون تلاجة تمام تقريبا تقريباً
هيئة يعني يوم يومين يمكن يلا يا ميت مية ميه ميتين ماتش بتاع بتاعي بتاعك بتاعة بتاعت بتوع
بنزين هنا هناك هنود ترابيزة تذكرة تذاكر تمن تلات تلاتة تسعة تمانية تانية تانيين بيوت
بتاعه بتاعها بتاعنا بتاعهم بتاعتي بتاعتك بتاعته بتاعتها مية ميتين بيننا بينهم بينك بينه
فيهم فيها فيه فيك فيكي فينا فيكم ليهم ليها ليه ليك ليكي لينا ليكم عليهم عليها عليه عليك عليكي
علينا عليكم منهم منها منه منك منكم بيهم بيها بيه بيك بيكي بينا بيكم معاهم معاها معاه معاك معانا
عندهم عندها عنده عندك عندنا عنهم عنها عنه
""".split())


def verb_person(w, lex=None):
    """The person of a verb form that shows it unambiguously (paradigm tags,
    then the imperfect prefixes بيـ / بتـ / بنـ): '3fs' '2fs' '1s' '3ms'
    '23' (بتـ: 2ms or 3fs) 'pl' or None."""
    from .lexicon import P3FS, P2FS, P1S, P3MS, P23, PPL, NOUN, NPOSS, ADJF, ADJM, ADJP
    if w in _NOT_IMPF or w.startswith("ال") or len(w) < 3:
        return None
    if lex is not None and lex.is_ambiguous(w):
        return None
    m = _lex_tag(lex, w)
    persons = P3FS | P2FS | P1S | P3MS | P23 | PPL
    for bit, p in ((P3FS, "3fs"), (P2FS, "2fs"), (P1S, "1s"), (P3MS, "3ms"), (P23, "23"), (PPL, "pl")):
        if m & bit and not (m & persons & ~bit):
            return p
    if m & persons:
        return None
    if len(w) < 4 or m & (NOUN | NPOSS | ADJF | ADJM | ADJP):
        return None                 # بتاعتنا, بتاعتهم: the voice's noun, not a بتـ imperfect
    if _IMPF_3MS.match(w):
        return "pl" if w.endswith(("و", "وا")) else "3ms"
    if _IMPF_T.match(w) and not w.endswith("ة"):
        if w.endswith(("و", "وا")):
            return "pl"
        return "2fs" if w.endswith("ي") else "23"
    if _IMPF_1P.match(w):
        return "pl"
    return None


class Target:
    """What the context asks of one word: the subject person of a ت-perfect
    ('3fs' / '2fs' / None), ʔinti for إنت, and another lexeme of a homograph
    (``form``: 'imp' the imperative, '1s' the 1s imperfect)."""
    __slots__ = ("person", "inti", "form", "form1")

    def __init__(self):
        self.person = None
        self.inti = False
        self.form = None
        self.form1 = False          # the intransitive Form I lemma (الأكل خلص)


def is_t_target(w, ipa, lex=None):
    """True when the word is a 1s/2ms perfect that has 3fs / 2fs readings:
    in the voice's lexicon (also with a clitic), or by the ت shape rule.
    A spelling the paradigm lexicon has only as a noun (بتاعتك, بتاعته: the
    possessive bitaːʕa + clitic) is never one."""
    from .lexicon import NOUN, NPOSS
    if lex is not None and lex.tag(w) & (NOUN | NPOSS) and not lex.tag(w) & _VERB_TAGS \
            and not lex.is_ambiguous(w):
        return False
    if lex is not None:
        for cand in (w, w[1:] if w[:1] in "وف" and len(w) > 3 else None):
            if cand and lex.is_ambiguous(cand) and (lex.alternative(cand, "3fs")
                                                     or lex.alternative(cand, "2fs")):
                return True
    if w.endswith("ت"):
        return t_perfect(w, ipa) or t_perfect(w, ipa, third=True)
    if _CLITIC_SPELL.search(w) and not _DEFINITE.match(w):
        return bool(_CLITIC_IPA.match(ipa.replace("ˈ", "").replace("ˌ", "")))
    return False


def plan(seq, addressee, lex=None):
    """Decide the reading of every ambiguous word of one sentence.

    ``seq``: the sentence's words in order, as (bare text, raw text, IPA or
    None, clause index). ``addressee``: 'f' or 'm'. Returns a list of
    :class:`Target`, one per word.
    """
    words = [s[0] for s in seq]
    n = len(words)
    out = [Target() for _ in range(n)]
    clause_of = [s[3] for s in seq]
    topic = None              # person of the last subject seen in the sentence
    second_ctx = any(pron_person(w) in ("2", "2fs") for w in words)
    voc_ctx = any(w == "يا" for w in words)
    first_ctx = any(w in FIRST_PERSON for w in words)

    def same_clause(j, i):
        return 0 <= j < n and clause_of[j] == clause_of[i]

    def _mods(j, i):
        """How many modifiers stand between a noun at j and the verb at i
        (الأسعار كلها زادت, الشركات الكبيرة أعلنت): a definite adjective,
        كل+pronoun, a demonstrative."""
        k = j + 1
        while k < i and (words[k] in _QUANT_PRON or words[k] in _DEMONSTRATIVE
                         or words[k].startswith("ال") and _is_fem_adj(words[k][2:], lex)):
            k += 1
        return (i - j - 1) if k == i else -99

    def subject_before(i):
        """Person of the subject right before word i (pronoun / noun)."""
        j = i - 1
        steps = 0
        while same_clause(j, i) and steps < 4:
            w = words[j]
            p = pron_person(w)
            if p:
                return p
            if w in _ADVERBS or w in _REL:
                if w in _REL and same_clause(j - 1, i):
                    pw = words[j - 1]
                    if _is_fem_subject(pw, lex):
                        return "3fs"
                    if _is_masc_subject(pw):
                        return "3ms"
                    return None
                j -= 1
                steps += 1
                continue
            if w in _DEMONSTRATIVE:
                if same_clause(j - 1, i) and words[j - 1] not in _CLAUSE_OPEN:
                    j -= 1                # البنت دي اتعلمت: the noun before دي
                    steps += 1
                    continue
                # دي عملت كده: the demonstrative is the subject
                return "3fs" if w in ("دي", "دى", "ديه") else ("pl" if w == "دول" else "3ms")
            pw = words[j - 1] if same_clause(j - 1, i) else ""
            opens = not pw or pw in _CLAUSE_OPEN or pw in _ADVERBS or \
                (len(pw) > 3 and pw[0] in "وف" and pw[1:] in _ADVERBS)
            # the head of a construct decides (مرات خالي, بنت عمي, أم أحمد,
            # مدرسة ابني, شركة أبويا)
            if same_clause(j - 1, i) and (words[j - 1] in _FEM_HEADS or
                                          re.search("[ة]$", words[j - 1]) and not words[j - 1].startswith("ال")
                                          and len(words[j - 1]) > 3 and not _is_fem_adj(words[j - 1], lex)
                                          and words[j - 1] not in _TIME_NOUNS):
                return "3fs"
            if same_clause(j - 1, i) and w.startswith("ال") and words[j - 1] not in _HUMAN_PL \
                    and _BROKEN_PL.match(words[j - 1]) and j == i - 1 \
                    and (j - 1 == 0 or not same_clause(j - 2, i) or words[j - 2] in _CLAUSE_OPEN):
                return "3fs"            # أسعار الخضار ارتفعت: a non-human plural head
            if _is_fem_subject(w, lex, strict=not opens, opening=opens):
                return "3fs"
            if opens and j == i - 1 and w in FEMALE_NAMES and not w.startswith("ال") \
                    and w not in _CLAUSE_OPEN and w not in _NAME_FUNCTION:
                return "3fs"
            if _is_masc_subject(w):
                return "3ms"
            # الأسعار زادت, الأخبار انتشرت: a definite noun opening the clause
            # before a bare ت-perfect is its subject (a masculine one would take
            # the bare 3ms; a fronted object would leave a clitic on the verb)
            if opens and j == i - 1 - _mods(j, i) and w.startswith("ال") and len(w) > 4 and words[i].endswith("ت") \
                    and w not in _DEF_TIME and not _is_fem_adj(w[2:], lex) and w not in _HUMAN_PL:
                return "3fs"
            if verb_person(w, lex) or (seq[j][2] is not None and is_t_target(w, seq[j][2], lex)):
                return None           # another verb: its subject is not ours
            if w in _CLAUSE_OPEN:
                return None
            j -= 1
            steps += 1
        return None

    def relative_head(i):
        """N اللي ... V: the noun before the nearest اللي of the clause (up to
        8 words back, no pronoun or clause opener between) is V's subject --
        of a subject relative (البنت اللي اتصلت) or of the main verb after an
        object relative (البنت اللي شفتها امبارح اتصلت) -- unless V itself
        carries the resumptive pronoun (البنت اللي شفتها)."""
        j = i - 1
        while same_clause(j, i) and j >= i - 8:
            w = words[j]
            if pron_person(w) or w in _CLAUSE_OPEN:
                return None
            if w in _REL:
                if not same_clause(j - 1, i):
                    return None
                k = j - 1
                if words[k] in _DEMONSTRATIVE and same_clause(k - 1, i):
                    k -= 1
                if words[i].endswith("ها") and i == j + 1:
                    return None
                if _is_fem_subject(words[k], lex) or same_clause(k - 1, i) and words[k - 1] in _FEM_HEADS:
                    return "3fs"
                if words[k].startswith("ال") and _fem_capable(words[k]) and not _is_masc_subject(words[k]):
                    return "3fs"            # الفلوس اللي معايا خلصت (a non-human plural)
                if _is_masc_subject(words[k]):
                    return "3ms"
                return None
            j -= 1
        return None

    def lemma(w):
        if lex is None:
            return w[:-1] if w.endswith("ت") else None
        for c in (w, w[1:] if w[:1] in "وف" and len(w) > 3 else None):
            rows = lex.rows(c) if c else []
            for _, feats in rows:
                for x in feats.split(","):
                    x = x.strip()
                    if ":" in x and not x.startswith("voice:"):
                        return x.split(":", 1)[0].split("#", 1)[0]     # نشف#I -> نشف
        return w[:-1] if w.endswith("ت") else None

    def subject_after(i):
        j = i + 1
        steps = 0
        intrans = lemma(words[i]) in INTRANSITIVE or lemma(words[i]) in CHANGE_VERBS
        while same_clause(j, i) and steps < 3:
            w = words[j]
            p = pron_person(w)
            if p in ("3fs", "1s", "2fs"):
                return p
            if _is_fem_subject(w, lex, strict=True):
                return "3fs"
            if intrans and steps == 0 and not w.startswith(("بال", "لل", "وال")) and (
                    _is_fem_subject(w, lex) or re.search("[ة]$", w) and not _is_fem_adj(w, lex)
                    and w not in _ADVERBS and w not in _TIME_NOUNS and len(w) > 2
                    or w.startswith("ال") and w.endswith("ات")
                    # زادت الأسعار: a non-human plural after a verb of change
                    or lemma(words[i]) in CHANGE_VERBS and w.startswith("ال") and len(w) > 4
                    and not _is_masc_subject(w) and w not in _HUMAN_PL and _fem_capable(w)):
                return "3fs"              # حصلت مشكلة, وصلت الرسالة, خلصت الامتحانات
            if steps == 0 and lemma(words[i]) in NEWS_VERBS and w.startswith("ال") and len(w) > 4 and (
                    re.search("[ةه]$", w) or w.endswith("ات")) and not _is_fem_adj(w[2:], lex):
                return "3fs"              # أصدرت النقابة بيان, أعلنت الشركة
            # a construct subject: أطلقت إدارة الموقع, تراجعت مبيعات الشركة
            nx = words[j + 1] if same_clause(j + 1, i) else ""
            lm = lemma(words[i]) or ""
            if steps == 0 and lm in CHANGE_VERBS and lm[:1] in "اتإ" and not w.startswith("ال") \
                    and len(w) >= 3 and nx.startswith("ال") and w not in _TIME_NOUNS and w not in _ADVERBS \
                    and not _is_masc_subject(w) and not _is_fem_adj(w, lex) and not pron_person(w):
                return "3fs"
            if steps == 0 and (lemma(words[i]) in NEWS_VERBS or lemma(words[i]) in CHANGE_VERBS) \
                    and not w.startswith("ال") and (re.search("(?:[ةه]|ات)$", w) or _BROKEN_PL.match(w)) \
                    and len(w) > 3 \
                    and nx.startswith("ال") and not _is_fem_adj(w, lex) and w not in _TIME_NOUNS:
                return "3fs"
            if _is_masc_subject(w):
                return "3ms"
            if w in _ADVERBS:
                j += 1
                steps += 1
                continue
            return None
        return None

    def next_verb(i):
        """The person of the next verb that shows it: in the clause (قعدت
        تعيط), or a verb coordinated with و / ف later in the sentence that
        shares the subject (رجعت البيت وقالتلي ...)."""
        j = i + 1
        while j < n and j <= i + 10:
            w = words[j]
            if pron_person(w) or _is_fem_subject(w, lex, strict=True) or _is_masc_subject(w) \
                    or w in _CLAUSE_OPEN:
                return None
            p = verb_person(w, lex)
            if p and (same_clause(j, i) and j <= i + 4 or w[0] in "وف" and p in ("3fs", "1s", "2fs")):
                return p
            if p or seq[j][2] is not None and is_t_target(w, seq[j][2], lex):
                if not same_clause(j, i):
                    return None
            j += 1
        return None

    def _obj_1s(i):
        w = words[i]
        if re.search("تني(?:ش)?$", w) or re.search("تلي(?:ش)?$", w):
            return True
        j = i + 1
        return same_clause(j, i) and words[j] in _ME

    for i in range(n):
        w, raw, ipa, _ = seq[i]
        p = pron_person(w)
        if p:
            topic = ("2fs" if addressee == "f" else "2ms") if p == "2" else p
            continue
        if ipa is None:
            continue
        if (i == 0 or clause_of[i - 1] != clause_of[i] or words[i - 1] in _CLAUSE_OPEN) \
                and not is_t_target(w, ipa, lex) and not verb_person(w, lex):
            # a noun opening its clause is the topic of what follows
            # (مامتي، لما رجعت ... ; أحمد، لما رجع ...)
            if _is_fem_subject(w, lex):
                topic = "3fs"
                continue
            if _is_masc_subject(w):
                topic = "3ms"
                continue
        if not is_t_target(w, ipa, lex):
            vp = verb_person(w, lex)
            if i and words[i - 1] in _GOD:
                continue                  # مامتي، الله يخليها، عملتلنا: a blessing keeps the topic
            if vp in ("3fs", "2fs", "1s", "3ms", "pl"):
                topic = vp
            elif vp == "23" and topic not in ("3fs", "2ms", "2fs"):
                topic = ("2fs" if addressee == "f" else "2ms") if second_ctx else "3fs"
            continue
        # a ت-perfect (or ت + clitic): 1s/2ms unless the context says otherwise
        person = None
        if raw.endswith("تِ"):
            person = "2fs"
        elif raw.endswith("تْ"):
            person = "3fs"
        elif raw.endswith(("تَ", "تُ")):
            person = "1s"
        if person is None:
            sb = subject_before(i)
            if sb is None:
                sb = relative_head(i)
            if sb is not None:
                person = ("2fs" if addressee == "f" else "2ms") if sb == "2" else sb
        if person is None:
            person = subject_after(i)
        if person is None:
            nv = next_verb(i)
            if nv in ("1s", "3fs", "2fs"):
                person = nv
            elif nv == "23":
                if second_ctx:
                    person = "2fs" if addressee == "f" else "2ms"
                elif topic != "1s" and not first_ctx:
                    person = "3fs"
        if person is None and _obj_1s(i):
            # كلمتني / اتصلت بيا: a 1s object, so the subject is not 1s --
            # the addressee when the sentence speaks to someone, else she
            if second_ctx or voc_ctx or any(words[k] in _QUESTION for k in range(n) if same_clause(k, i)):
                person = "2fs" if addressee == "f" else "2ms"
            else:
                person = "3fs"
        if person is None and topic in ("3fs", "2fs", "1s", "2ms"):
            person = topic
        if person is None and addressee == "f" and (second_ctx or voc_ctx) and not first_ctx:
            person = "2fs"
        if person is None and not first_ctx and topic is None:
            # a feminine adjective / participle right after the verb, no other
            # subject in sight: رجعت تعبانة (3fs; a 1s speaker says أنا)
            j = i + 1
            while same_clause(j, i) and j <= i + 3:
                wj = words[j]
                if _is_fem_adj(wj, lex) and wj not in FEMALE_NAMES and \
                        not (words[j - 1].startswith("ال") or j > i + 1 and words[j - 1].endswith("ة")):
                    person = "3fs"
                    break
                if _is_masc_adj(wj, lex):
                    break
                j += 1
        topic = person or "1s"
        if person in ("3fs", "2fs"):
            out[i].person = person
    if addressee == "f":
        for i in range(n):
            if seq[i][2] is not None and words[i] in SECOND_PRON:
                out[i].inti = True
    if lex is not None:
        _homographs(seq, words, clause_of, out, lex, second_ctx or voc_ctx)
        _form_cues(seq, words, clause_of, out, lex)
    return out


# names that are also function words or common words of a clause opening
# (لما when, هنا here, مني from me, ست lady, سما sky ...): never a subject cue
_NAME_FUNCTION = frozenset("لما هنا على علي علا مني منى هدي هدى لين ست سما حياة عهد فجر صباح ضحى جنة جنه".split())

_POLITE = frozenset("سمحت سمحتي سمحتوا فضلك فضلكم فضلكو".split())
# intransitive lemmas: before a definite noun they are a perfect with
# its subject (مر الوقت), not an order
_INTRANS_LEMMAS = frozenset("مر فات عدى خلص وقع نزل طلع رجع قام نام مات جه جا".split())
# impersonal / intransitive perfects that open a clause with their subject
# after them: never an order (تم الدفع tamm, حصل خير, فات الوقت)
_IMPERSONAL = frozenset("تم وتم فتم حصل جه جا فات عدى بقى كان صار مر ومر".split())
# words after which a clause-initial verb is still an order (يلا اقفل, طب شد)
_IMP_OPENERS = frozenset("""
و ف يلا يللا ياللا يالا طب طيب بس خلاص وبعدين بعدين ثم معلش لو سمحت سمحتي فضلك فضلكم بقى
""".split())
# ... and words after it that make it one (شد الباب بسرعة, حطه هنا لو سمحت)
_IMP_AFTER = frozenset("""
بسرعة بسرعه حالا حالاً دلوقتي لو بقى يا هنا هناك كده كويس براحة براحه شوية شويه
""".split())
# before these a bare-alif verb is the 1s imperfect (لازم اكتب, عايز اشرب)
_ONE_S_BEFORE = frozenset("""
أنا انا لازم عايز عايزة عاوز عاوزة ممكن نفسي محتاج محتاجة عشان علشان لما حاول حاولت قادر
قادرة مضطر مضطرة خليني سيبني اقدر أقدر مقدرش هقدر بحب بحاول أحب احب كنت بقيت ورحت
""".split())


_NO_OBJECT_AFTER = frozenset("""
في فى من على علي عن مع ب خلاص خالص تماما تماماً بسرعة بسرعه أوي اوي كمان برضه لسه بقى بقا خلاص
امبارح النهارده النهاردة دلوقتي بدري متأخر بالليل الصبح عشان علشان لما لو و ف ومش ومن وفي
الحمد خلاص أخيرا اخيرا
""".split()) | {"الحمد لله"}


def _subject_like(w, lex):
    """A definite noun or a 3rd-person pronoun that can be the subject before
    an intransitive verb or a passive participle (الأكل خلص, الفيلم مترجم);
    not a person (البنت, الولد) for the passive."""
    if pron_person(w) in ("3ms", "3fs", "pl"):
        return "pron"
    if w.startswith("ال") and len(w) > 3 and w not in _DEF_TIME and w not in _HUMAN_PL:
        return "human" if (_is_fem_subject(w, lex, strict=True) or _is_masc_subject(w)) else "thing"
    return None


def _form_cues(seq, words, clause_of, out, lex):
    """Form I vs II and agent vs passive participle, from the class-labelled
    rows: an intransitive Form I when a subject stands before and no object
    follows (الأكل خلص xilis, الهدوم نشفت nišfit, خلي الفوطة تنشف tinʃaf); the
    passive participle after a non-human subject (الأكل مسخن misaxxan, الفيلم
    مترجم mitargam)."""
    n = len(words)
    for i in range(n):
        w = words[i]
        if seq[i][2] is None or not lex.is_ambiguous(w) or lex.voice_is_other(w) and w in lex.adjectives:
            continue                    # (الحل سهل: the voice's sahl is the adjective, not a verb)
        prev = words[i - 1] if i and clause_of[i - 1] == clause_of[i] else ""
        nxt = words[i + 1] if i + 1 < n and clause_of[i + 1] == clause_of[i] else ""
        rows = lex.form_rows(w)
        feats = [f for _, fl in rows for f in fl]
        has1 = any(f.lemma.endswith("#I") for f in feats)
        has2 = any(f.lemma.endswith("#II") for f in feats)
        subj = _subject_like(prev, lex)
        if subj and lex.voice_is_other(w) and not w.endswith(("ت", "و", "وا")) and w[:1] not in "تينأابه" \
                and (prev.endswith("ة") or prev.startswith("ال") and prev.endswith("ه")) and _fem_capable(prev):
            continue                    # الإجابة غلط: a bare 3ms cannot agree with a feminine subject
        if not subj and out[i].person == "3fs":
            j = i - 1
            while j >= 0 and j >= i - 6 and clause_of[j] == clause_of[i]:
                wj = words[j]
                if wj in _CLAUSE_OPEN or verb_person(wj, lex):
                    break
                subj = _subject_like(wj, lex)
                if subj:
                    break
                j -= 1
        if has1 and has2 and subj and subj != "human" and (not nxt or nxt in _NO_OBJECT_AFTER) \
                or has1 and has2 and subj and subj == "human" and subj == _subject_like(prev, lex) \
                and (not nxt or nxt in _NO_OBJECT_AFTER):
            out[i].form1 = True
            if not out[i].person and not out[i].form:
                out[i].form = "formI"
            continue
        part = [f for f in feats if f.tense in ("ap", "pp")]
        if len(part) >= 2 and subj == "thing" and not w.startswith("ال") and not out[i].form:
            out[i].form = "passive"


def _homographs(seq, words, clause_of, out, lex, addressed):
    """Imperative vs perfect / 1s imperfect, from the sentence: a verb
    opening its clause with no subject is an order when the sentence speaks
    to someone (يا ..., إنت, a ـك) or the clause says so (شد الباب بسرعة);
    a bare-alif imperative after لازم / عايز / أنا ... is the 1s imperfect
    (لازم اكتب ʔaktib)."""
    n = len(words)
    k_words = any(w.endswith(("ك", "كي")) and is_k_suffix(w) or w in _POLITE for w in words)
    for i in range(n):
        w = words[i]
        if seq[i][2] is None or not (lex.is_ambiguous(w) or w in lex.shadda_only) or out[i].person:
            continue
        if w in _IMP_OPENERS:
            continue                    # طب / طيب / خلاص open the order; they are not one
        kind = lex.default_kind(w)
        if kind is None:
            continue
        noun_read = kind == ("voice", "")
        if noun_read:
            # the voice says another word; the paradigm rows are verbs
            fr = next((fl for _, fl in lex.form_rows(w) if fl), None)
            if not fr:
                continue
            kind = (fr[0].tense, fr[0].person)
        prev = words[i - 1] if i and clause_of[i - 1] == clause_of[i] else ""
        nxt = words[i + 1] if i + 1 < n and clause_of[i + 1] == clause_of[i] else ""
        if kind[0] == "imp":
            if prev in _ONE_S_BEFORE or prev in FIRST_PERSON:
                out[i].form = "1s"
            continue
        # a lemma the voice reads as a noun (فكر fikr, صور suwar, درس dars):
        # the verb after a masculine subject (هو فكر, أحمد صور الفيديو)
        # a lemma the voice may read as a noun (فكر fikr, علم ʕilm; its verb rows
        # are the generator's shadow readings): after هو the verb, opening an
        # addressed clause the imperative. The pipeline applies "perf" only
        # when espeak's reading is none of the rows (it said the noun).
        if kind[0] == "perf" and kind[1] == "3ms" and pron_person(prev) == "3ms":
            out[i].form = "perf"
            continue
        if w in lex.shadda_only or noun_read:
            if (not prev or prev in _IMP_OPENERS) and (addressed or k_words) and nxt and not pron_person(nxt) \
                    and w not in _IMPERSONAL:
                out[i].form = "imp"             # فكر كويس يا ابني
            continue
        opening = not prev or prev in _IMP_OPENERS
        if not opening or pron_person(nxt) or nxt in _REL or w in _IMPERSONAL:
            continue
        # an order needs an addressee in the sentence (يا, إنت, a ـك); بسرعة /
        # لو سمحت alone do not make one (مر الوقت بسرعة is marr)
        if (addressed or k_words) and not (nxt.startswith("ال") and lex.default_kind(w) and
                                           w in _INTRANS_LEMMAS):
            out[i].form = "imp"


def apply(clauses, addressee, lex=None):
    """The shape rules only (no lexicon readings), on the units of
    ``clauses`` in place; the pipeline uses :func:`plan` + the lexicon."""
    seq, units = [], []
    for ci, cl in enumerate(clauses):
        for u in cl:
            ok = not u.fixed and len(u.ipa) == 1
            seq.append((_bare(u.text), u.text, u.ipa[0] if ok else None, ci))
            units.append(u)
    for u, t, (w, raw, ipa, _) in zip(units, plan(seq, addressee, lex), seq):
        if ipa is None:
            continue
        new = ipa
        if t.person == "3fs":
            new = third_f(new)
        elif t.person == "2fs" and w.endswith("ت"):
            new = fem_t(new)
        if t.inti:
            new = fem_inta(new)
        if (addressee == "f" and not raw.endswith("كَ") or raw.endswith("كِ")) and is_k_suffix(w):
            new = fem_k(new)
        u.ipa = [new]


# ── word senses from the sentence (one spelling, two common words) ─────────
_WATER_BEFORE = frozenset("""
كوباية كوبايه كباية كبايه ازازة إزازة قزازة زجاجة شوية شويه بق جردل حلة كاس اشرب اشربي اشربوا
شرب شربت بشرب هشرب نشرب تشرب بتشرب هتشرب سخن سخني غلي اغلي حط حطي ضيف ضيفي صب صبي قطرة نقطة
""".split())
_WATER_AFTER = frozenset("""
ساقعة ساقعه سخنة سخنه معدنية معدنيه نضيفة نضيفه فاترة فاتره باردة بارده مغلية مغليه ورد
الحنفية الحنفيه البحر
""".split())
_COUNTED = frozenset("""
جنيه جنية دولار ريال يورو سنة سنه مرة مره واحد واحدة كيلو متر لتر جرام شخص نفر يوم ألف الف
مليون طالب دقيقة دقيقه ساعة ساعه سؤال صفحة صفحه كتاب فرد عربية واحده
""".split())
_HEAT_CTX = frozenset("الجو الدنيا الطقس فيه من ده موت".split())
_HEAT_AFTER = frozenset("أوي اوي جدا جداً نار شديد النهارده النهاردة موت".split())
_PIGEON_CTX = frozenset("محشي محشى مشوي مشوى زغاليل زغلول جوز زوج برج طبق صينية فريك".split())
_EAT_AFTER = frozenset("يا بسرعة بسرعه كويس شوية شويه لقمة لقمه".split())


def word_senses(seq, lex=None):
    """{index: ipa} for the words whose common reading the sentence decides:
    مية water (majja) or hundred (mijja); حمام bathroom (ħammaːm, the
    voice's default is the pigeons ħamaːm); حر heat (ħarr) or free (ħurr);
    كل eat! (kul) or all (kull); برد it got cold (birid) or the cold
    (bard); يا حاجة (ħagga, the pilgrim woman, not ħaːga "thing")."""
    words = [x[0] for x in seq]
    out = {}
    n = len(words)
    for i, (w, raw, ipa, c) in enumerate(seq):
        if not ipa:
            continue
        prev = words[i - 1] if i and seq[i - 1][3] == c else ""
        nxt = words[i + 1] if i + 1 < n and seq[i + 1][3] == c else ""
        prev_num = i and seq[i - 1][2] is None and seq[i - 1][3] == c   # a number slot
        w0 = re.sub("^(?:و|ف|ب|ل)?(?:ال|لل)?", "", w)
        if w0 in ("مية", "ميه") and len(w) - len(w0) <= 3:
            hundred = prev_num or nxt in _COUNTED or re.match("^و", nxt) and nxt[1:] in _NUMBER_WORDS \
                or (w.startswith(("ال",)) and prev == "في" and i > 1 and seq[i - 2][2] is None)
            water = prev in _WATER_BEFORE or nxt in _WATER_AFTER or \
                (w != w0 and not hundred)        # المية, بالمية: the water, unless a percentage
            if hundred:
                out[i] = re.sub("m[ae]jja", "mijja", ipa)
            elif water:
                out[i] = re.sub("m[ie]jja", "majja", ipa)
        elif w0 in ("حمام",) or re.match("^حمام(?:ي|ك|ه|ها|هم|نا|كم)$", w0):
            if not (nxt in _PIGEON_CTX or prev in _PIGEON_CTX):
                out[i] = re.sub("ħ([aɑ])m([aɑ])", r"ħ\1mm\2", ipa, count=1) if "ħamm" not in ipa else ipa
        elif w0 in ("حر",):
            if w != w0 or prev in _HEAT_CTX or nxt in _HEAT_AFTER:
                out[i] = re.sub("ħ[uo]rr", "ħarr", ipa)
        elif w == "كل" and nxt in _EAT_AFTER and (not prev or prev in ("يلا", "طب", "و", "بس")):
            out[i] = re.sub("kull$", "kul", ipa)
        elif w == "برد" and (pron_person(prev) in ("3ms",) or prev.startswith("ال") and (i < 2 or seq[i - 2][3] != c)):
            out[i] = re.sub("bard$", "birid", ipa)
        elif w0 == "ضهر" and w != w0 and len(w) - len(w0) <= 3 and (
                prev in _NOON_BEFORE or prev_num or nxt in _NOON_AFTER or prev.startswith("الساع")
                or re.search("صل[يى]", prev)):
            # بعد الضهر / صلاة الضهر / 3 الضهر: noon ḍuhr, not the back ḍahr
            out[i] = re.sub(r"d([ɑa])hr", "dohr", ipa)     # (u next to the emphatic: o)
        elif w in ("حاجة", "حاجه") and prev == "يا":
            out[i] = re.sub("ħaːɡa$", "ħaɡɡa", ipa)
        elif w in ("بيه", "وبيه") and re.search("biːh$", ipa) and (prev in ("يا", "باشا") or
                                                                  prev in MALE_NAMES or prev.startswith("ال")):
            out[i] = re.sub("biːh$", "beːh", ipa)          # يا بيه, أحمد بيه: the title bey
        elif w == "معلم" and prev == "يا":
            out[i] = re.sub("m[ou]ʕallim$", "meʕallim", ipa)    # يا معلم: the master, not the teacher
        elif re.match("^[\u0621-\u064A]ا[\u0621-\u064A]{2}ه$", w) and re.search("[aɑ]$", ipa):
            # إنت اللي كاتبه؟ a participle + ه after a masculine subject is
            # + -u "it" (katbu), not the feminine participle katba
            k = i - 1
            while k >= 0 and seq[k][3] == c and words[k] in _REL | {"مش", "كنت", "لسه"}:
                k -= 1
            if k >= 0 and seq[k][3] == c and (words[k] in SECOND_PRON or words[k] in THIRD_M
                                               or _is_masc_subject(words[k])):
                out[i] = re.sub("[aɑ]$", "u", ipa)
    return out


_NOON_BEFORE = frozenset("""
بعد قبل صلاة صلاه لحد لغاية لغايه من وقت أذان اذان آذان النهارده النهاردة بكرة بكره امبارح إمبارح
الساعة الساعه واحدة واحده اتنين تلاتة تلاته أربعة اربعة خمسة اتناشر حداشر
""".split())
_NOON_AFTER = frozenset("والعصر والمغرب كده بالظبط".split())
_NUMBER_WORDS = frozenset("""
خمسين عشرين تلاتين أربعين اربعين ستين سبعين تمانين تسعين واحد اتنين تلاتة أربعة خمسة ستة سبعة
تمانية تسعة عشرة
""".split())
