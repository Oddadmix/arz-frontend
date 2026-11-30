"""Tests for the Egyptian Arabic TTS front-end.

Expected phoneme strings are grounded by running the pipeline against the
fork's built ``arz`` voice (the stable v3 build,
``ARZ_ESPEAK_ROOT=/opt/projects/math-gsk8/espeak-ng-v4/build``, v4 phonology:
wu-, e/o next to ħ/ʕ, emphasis spread, q in learned words) and checked
by hand against Cairene; they are regression pins, not guesses. Every
pipeline output is also checked against the strict TTS token set (the 25
consonants, 12 vowels and the stress marks of tiny_voca/text.py).

The corpus tests need the dataset manifest (``ARZ_MANIFEST``) or the
translation parquet (``ARZ_CORPUS_PARQUET``); they skip without them.
"""

import json
import os
import random
import unittest

from arz_frontend import (
    EXTRA_SYMBOLS,
    TTS_TOKENS,
    EgyptianG2P,
    clean_phonemes,
    normalize_text,
    text_to_phonemes,
    validate_tts_tokens,
    validate_vocab,
)
from arz_frontend import gender, latin, numbers as N
from arz_frontend.normalize import analyse
from arz_frontend.postprocess import (break_ccc, cairene_stress, finish_word, initial_glottal,
                                      one_long_vowel, prepare_word, proclitic_glottal,
                                      shorten_vcc)
from arz_frontend.vocab import tts_tokens

ESPEAK_ROOT = os.environ.get("ARZ_ESPEAK_ROOT", "/opt/projects/math-gsk8/espeak-ng-v4/build")
PARQUET = os.environ.get("ARZ_CORPUS_PARQUET", "/home/hatch/workspace/data/egyptian.parquet")
MANIFEST = os.environ.get("ARZ_MANIFEST", "/opt/projects/arz-data/manifest.jsonl")

_G2P = None


def g2p():
    global _G2P
    if _G2P is None:
        _G2P = EgyptianG2P(espeak_root=ESPEAK_ROOT)
    return _G2P


class PinCase(unittest.TestCase):
    """``check(table)`` runs text -> phonemes pins, each a subTest, and
    validates every output against the strict token set."""

    def check(self, table, **kw):
        g = kw.pop("g", None) or g2p()
        for text, want in table:
            with self.subTest(text=text):
                got = g(text, **kw)
                self.assertEqual(got, want)
                validate_tts_tokens(got, text)


# ── normalization (string view) ─────────────────────────────────────────────
class TestNormalize(unittest.TestCase):
    def test_citation_and_source_tag_stripped(self):
        text, _ = normalize_text("النص [1] (رويترز) تمام")
        self.assertEqual(text, "النص تمام")

    def test_latin_transliterated_by_default(self):
        # Changed from "dropped": Latin words are in the audio (round-trip
        # audit: 37/37 dropped); they are now transliterated, and the display
        # text keeps them.
        text, stats = normalize_text("I love مصر")
        self.assertEqual(text, "I love مصر")
        self.assertEqual(stats["latin_transliterated"], 2)
        self.assertEqual(stats["latin_dropped"], 0)

    def test_latin_dropped_on_request(self):
        text, stats = normalize_text("I love مصر", keep_latin=False)
        self.assertEqual(text, "مصر")
        self.assertEqual(stats["latin_dropped"], 2)
        text, _ = normalize_text("I love مصر", latin="drop")
        self.assertEqual(text, "مصر")

    def test_latin_kept_on_request(self):
        text, stats = normalize_text("I love مصر", keep_latin=True)
        self.assertEqual(text, "I love مصر")
        self.assertEqual(stats["latin_dropped"], 0)

    def test_punctuation_to_space(self):
        text, _ = normalize_text("إنت فين؟")
        self.assertEqual(text, "إنت فين")
        text, _ = normalize_text("أهلاً، وسهلاً؛ تمام…")
        self.assertNotRegex(text, r"[،؛؟…]")

    def test_tatweel_stripped(self):
        text, _ = normalize_text("كلمةـتطويل")
        self.assertNotIn("ـ", text)

    def test_alef_hamza_forms_preserved(self):
        # Deliberate: the voice handles every alef/hamza form; folding them
        # would change phonemization (آ -> ʔaː vs ا -> a).
        text, _ = normalize_text("أإآءؤئ")
        self.assertEqual(text, "أإآءؤئ")

    def test_percent_spelled_and_dollar_moved(self):
        # Changed: % is spelled out here (في المية, the elision rule then
        # applies to it like to any other word) and $ becomes دولار after
        # the number, so the construct numeral rule sees it (ميت دولار).
        text, _ = normalize_text("خصم 50% وسعر 100$")
        self.assertEqual(text, "خصم 50 في المية وسعر 100 دولار")

    def test_empty_and_punct_only(self):
        self.assertEqual(normalize_text("")[0], "")
        self.assertEqual(normalize_text("؟!،")[0], "")

    def test_cjk_stripped(self):
        # Audit row 21603: 散 (U+6563) made espeak voice-switch to Mandarin.
        text, stats = normalize_text("من散هم")
        self.assertEqual(text, "من هم")
        self.assertEqual(stats["script_stripped"], 1)

    def test_cyrillic_and_thai_stripped(self):
        text, stats = normalize_text("مصر москва กรุงเทพ")
        self.assertEqual(text, "مصر")
        self.assertGreater(stats["script_stripped"], 0)

    def test_salawat_ligature_expanded(self):
        # Changed: presentation forms go through NFKC, so ﷺ is its four
        # words (was: kept for the v3 lexicon row, which fused it into one
        # token).
        text, stats = normalize_text("قال ﷺ")
        self.assertEqual(text, "قال صلى الله عليه وسلم")
        self.assertEqual(stats["script_stripped"], 0)

    def test_presentation_forms_and_persian_letters(self):
        self.assertEqual(normalize_text("ﻻ")[0], "لا")
        self.assertEqual(normalize_text("کتاب")[0], "كتاب")
        self.assertEqual(normalize_text("ی")[0], "ياء")      # a lone letter is its name

    def test_dagger_alef_and_wasla(self):
        self.assertEqual(normalize_text("الرحمٰن")[0], "الرحمان")
        self.assertEqual(normalize_text("عَلىٰ")[0], "عَلى")
        self.assertEqual(normalize_text("ٱلله")[0], "الله")

    def test_zero_width_and_bidi(self):
        self.assertEqual(normalize_text("وقت‌العشا")[0], "وقت العشا")
        self.assertEqual(normalize_text("مر‍حبا‏")[0], "مرحبا")

    def test_elongation_and_laughter(self):
        self.assertEqual(normalize_text("تمااااام")[0], "تمام")
        self.assertEqual(normalize_text("حلوووووة")[0], "حلوة")
        self.assertEqual(normalize_text("لاااا")[0], "لا")
        self.assertEqual(normalize_text("خخخخخ حلو")[0], "حلو")
        # a genuine double letter stays
        self.assertEqual(normalize_text("رأيي")[0], "رأيي")

    def test_emoji_and_symbols_stripped(self):
        text, stats = normalize_text("🎉 مبروك 👍 ★ ♥ © ™")
        self.assertEqual(text, "مبروك")
        self.assertGreater(stats["symbols_stripped"], 0)

    def test_unknown_arabic_extension_letters_stripped(self):
        # espeak spells these as "letter" + hex (lˈetəsˈitːa...); they never
        # reach it
        self.assertEqual(normalize_text("ڜ ݐ ࢠ مصر")[0], "مصر")

    def test_clauses_split_at_punctuation_not_in_numbers(self):
        a = analyse("الساعة 5:05، وسعره 2.5")
        self.assertEqual(len(a.clauses), 2)


# ── strict TTS token set ────────────────────────────────────────────────────
class TestTtsTokens(unittest.TestCase):
    def test_inventory(self):
        cons = "b t d k ɡ q ʔ f v p s z ʃ ʒ x ɣ ħ ʕ h m n l r w j".split()
        vow = "a aː i iː u uː e eː o oː ɑ ɑː".split()
        self.assertEqual(TTS_TOKENS, frozenset(cons + vow + ["ˈ", "ˌ"]))

    def test_tokens(self):
        self.assertEqual(tts_tokens("ʔilbˈeːt fˈi"),
                         ["ʔ", "i", "l", "b", "ˈ", "eː", "t", "f", "ˈ", "i"])

    def test_rejects_outside_inventory(self):
        for bad in ("aɪ", "lˈʌv", "θ", "ŋ", "ə", "sˤ", "a.b", "dː", "ˈb", "a1", "x,", "g"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_tts_tokens(bad)

    def test_rejects_irregular_spacing(self):
        with self.assertRaises(ValueError):
            validate_tts_tokens("fi  lbeːt")

    def test_kokoro_vocab_still_available(self):
        validate_vocab("aɪ lˈʌv")          # Kokoro's 178 symbols: wider
        self.assertEqual(EXTRA_SYMBOLS, {"ʕ": 7, "ħ": 8})
        validate_vocab("ʕaħ")


# ── word-level post-processing (no espeak) ──────────────────────────────────
class TestPostprocess(unittest.TestCase):
    def test_prepare(self):
        cases = [
            ("ʔˈilbˈeːt", "ʔilbeːt"),          # stress dropped (re-placed later)
            ("sˤˈɑːdˤ", "sɑːd"),                # ˤ stripped, backing kept
            ("idːˈunja", "iddunja"),            # Cː -> CC
            ("xˈɑːsˤː", "xɑːss"),               # Cˤː -> CC
            ("ma.ʕa", "maʕa"),                  # syllable dot
            ("ettˈɑɑɡin", "ettɑːɡin"),          # ɑɑ -> ɑː
            ("ʔissɑfˈaːan", "ʔissɑfaːn"),       # aːa -> aː
            ("kiːˈiːza", "kjiːza"),             # glide
            ("wiˈaːh", "wiʔaːh"),               # proclitic keeps the host glottal
            ("ʕabdaːlllˈaːh", "ʕabdaːllaːh"),   # no triple consonant
            ("lˈetə", "leta"),                  # stray symbols mapped
            ("(en)aɪ", "aj"),
        ]
        for raw, want in cases:
            with self.subTest(raw=raw):
                self.assertEqual(prepare_word(raw), want)

    def test_one_long_vowel(self):
        self.assertEqual(one_long_vowel("maːfiːʃ"), "mafiːʃ")
        self.assertEqual(one_long_vowel("saːʕteːn"), "saʕteːn")
        self.assertEqual(one_long_vowel("miħtaːɡiːn"), "miħtaɡiːn")
        self.assertEqual(one_long_vowel("ʔilbeːt"), "ʔilbeːt")

    def test_shorten_vcc(self):
        self.assertEqual(shorten_vcc("bitaːʕhum"), "bitaʕhum")
        self.assertEqual(shorten_vcc("makaːnha"), "makanha")
        self.assertEqual(shorten_vcc("maːdda"), "madda")
        self.assertEqual(shorten_vcc("xɑːss"), "xɑːs")      # final geminate: degeminate
        self.assertEqual(shorten_vcc("ʃaːjif"), "ʃaːjif")

    def test_break_ccc_clitic_vowel(self):
        self.assertEqual(break_ccc("makatabthuːʃ"), "makatabtuhuːʃ")
        self.assertEqual(break_ccc("katabtha"), "katabtaha")

    def test_break_ccc(self):
        self.assertEqual(break_ccc("ʔultʃ"), "ʔultiʃ")
        self.assertEqual(break_ccc("nafskum"), "nafsukum")
        self.assertEqual(break_ccc("ʃaklhum"), "ʃakluhum")
        self.assertEqual(break_ccc("bintna"), "bintina")
        self.assertEqual(break_ccc("kullna"), "kullina")
        self.assertEqual(break_ccc("katabt"), "katabt")

    def test_initial_glottal_and_proclitic(self):
        self.assertEqual(initial_glottal("ana"), "ʔana")
        self.assertEqual(initial_glottal("ʔana"), "ʔana")
        self.assertEqual(initial_glottal("bint"), "bint")
        self.assertEqual(proclitic_glottal("biʔʔamrak"), "biʔamrak")
        self.assertEqual(proclitic_glottal("liʔʔisbanja"), "liʔisbanja")
        self.assertEqual(proclitic_glottal("niħaʔʔaʔ"), "niħaʔʔaʔ")     # real geminate

    def test_cairene_stress(self):
        cases = {
            "madrasa": "madrˈasa", "katabit": "kˈatabit", "katabitu": "katabˈitu",
            "ʕaɡabitak": "ʕaɡabˈitak", "ʔilbeːt": "ʔilbˈeːt", "ʕamalt": "ʕamˈalt",
            "ʕamalti": "ʕamˈalti", "ʃwajjit": "ʃwˈajjit", "fi": "fˈi",
            "baħibbik": "baħˈibbik", "ʔinʃaʔallaːh": "ʔinʃaʔallˈaːh", "lbeːt": "lbˈeːt",
        }
        for w, want in cases.items():
            with self.subTest(w=w):
                self.assertEqual(cairene_stress(w), want)

    def test_finish_word_loan_keeps_clusters(self):
        self.assertEqual(finish_word("instaɡraːm", repair_clusters=False), "ʔinstaɡraːm")
        self.assertEqual(finish_word("instaɡraːm"), "ʔinsitaɡraːm")


# ── numbers (module, no espeak) ─────────────────────────────────────────────
class TestNumberWords(unittest.TestCase):
    def test_cardinals_match_espeak_style(self):
        self.assertEqual(N.cardinal(21), ["waːħid", "wu", "ʕiʃriːn"])
        self.assertEqual(N.cardinal(125), ["mijja", "wu", "xamsa", "wu", "ʕiʃriːn"])
        self.assertEqual(N.cardinal(3000), ["talat", "talaːf"])
        self.assertEqual(N.cardinal(1500000), ["maljoːn", "wu", "xumsumiːt", "ʔalf"])
        self.assertEqual(N.cardinal(100000), ["mit", "ʔalf"])
        self.assertEqual(N.cardinal(150000), ["mijja", "wu", "xamsiːn", "ʔalf"])
        self.assertEqual(N.cardinal(2000), ["ʔalfeːn"])
        self.assertEqual(N.cardinal(0), ["sefr"])

    def test_construct(self):
        self.assertEqual(N.construct(3), ["talat"])
        self.assertEqual(N.construct(100), ["mit"])
        self.assertEqual(N.construct(300), ["tultumiːt"])
        self.assertIsNone(N.construct(21))
        self.assertIsNone(N.construct(2))

    def test_clock(self):
        self.assertEqual(N.clock(5, 5), ["xamsa", "wu", "xamsa"])
        self.assertEqual(N.clock(2, 30), ["itneːn", "wu", "noss"])
        self.assertEqual(N.clock(2, 45), ["talaːta", "ʔilla", "rubʕ"])
        self.assertEqual(N.clock(11, 40), ["itnaːʃar", "ʔilla", "tilt"])
        self.assertEqual(N.clock(13, 0), ["waħda"])
        self.assertEqual(N.clock(4, 7), ["ʔarbaʕa", "wu", "sabaʕ", "daʔaːjiʔ"])

    def test_decimal_and_fraction(self):
        self.assertEqual(N.decimal("2", "5"), ["itneːn", "wu", "noss"])
        self.assertEqual(N.decimal("0", "25"), ["rubʕ"])
        self.assertEqual(N.decimal("3", "14"), ["talaːta", "fɑːsel", "ʔarbaʕtaːʃar"])
        self.assertEqual(N.decimal("2", "05"), ["itneːn", "fɑːsel", "sefr", "xamsa"])
        self.assertEqual(N.fraction(3, 4), ["talat", "tirbaːʕ"])
        self.assertEqual(N.fraction(2, 7), ["itneːn", "ʕala", "sabʕa"])


# ── pipeline ────────────────────────────────────────────────────────────────
class TestPipeline(PinCase):
    def test_clean_sentence(self):
        self.assertEqual(g2p()("أهلاً وسهلاً بيكم"), "ʔˈahlan wusˈahlan bˈiːkum")

    def test_digits_expanded_no_digits_survive(self):
        # Changed: 3 before a counted noun is the construct talat (was talaːta)
        ph = g2p()("عندي 3 تفاحات")
        self.assertEqual(ph, "ʕˈandi tˈalat tifaħˈaːt")
        self.assertNotRegex(ph, r"[0-9٠-٩]")

    def test_latin_transliterated_default(self):
        # Changed: transliterated into Egyptian phones (was dropped)
        self.assertEqual(g2p()("I love مصر"), "ʔˈaj lˈaf mˈɑsr")

    def test_latin_dropped(self):
        g = EgyptianG2P(espeak_root=ESPEAK_ROOT, keep_latin=False)
        self.assertEqual(g("I love مصر"), "mˈɑsr")

    def test_latin_kept_legacy(self):
        # espeak's English phonemes, as before (outside the TTS set: strict off)
        g = EgyptianG2P(espeak_root=ESPEAK_ROOT, keep_latin=True)
        self.assertFalse(g.strict)
        self.assertEqual(g("I love مصر"), "ˈaɪ lˈʌv mˈɑsr")

    def test_arabic_punctuation_single_line(self):
        # Changed: a vowel-initial word now always carries its glottal onset
        ph = g2p()("إنت فين؟")
        self.assertEqual(ph, "ʔˈinta fˈeːn")
        self.assertNotIn("\n", ph)

    def test_hamza_forms(self):
        # (a final آ is the typed tanween since espeak 4607b397: شكرآ ʃukran)
        self.assertEqual(g2p()("آإأ"), "ʔˈaːʔaʔ")

    def test_empty(self):
        self.assertEqual(g2p()(""), "")
        self.assertEqual(g2p()("؟!،"), "")
        self.assertEqual(g2p()("😀🎉"), "")

    def test_citation_not_voiced(self):
        self.assertEqual(g2p()("النص [1] (رويترز) تمام"), "ʔinnˈoss tamˈaːm")

    def test_batch_alignment(self):
        texts = ["ازيك؟ عامل ايه؟", "أهلاً، وسهلاً؛ تمام.", "عندي 3 تفاحات", "", "WiFi"]
        pairs = g2p().process_batch(texts)
        self.assertEqual(len(pairs), 5)
        for (display, ph), raw in zip(pairs, texts):
            self.assertNotIn("\n", ph, f"newline leaked for {raw!r}")
            self.assertNotRegex(ph, r"[0-9٠-٩]")
            validate_tts_tokens(ph, raw)
        self.assertEqual([p for _, p in pairs][3:], ["", "wajfˈaːj"])

    def test_batch_equals_single(self):
        texts = ["في البيت", "يا مريم، نفسك في إيه؟", "الساعة 5:05", "هي عملت كده"]
        batch = [p for _, p in g2p().process_batch(texts)]
        self.assertEqual(batch, [g2p()(t) for t in texts])

    def test_process_returns_display_text(self):
        display, ph = g2p().process("I love مصر [1]")
        self.assertEqual(display, "I love مصر")
        self.assertEqual(ph, "ʔˈaj lˈaf mˈɑsr")

    def test_text_to_phonemes_convenience(self):
        self.assertEqual(text_to_phonemes("إنت فين؟", espeak_root=ESPEAK_ROOT), "ʔˈinta fˈeːn")

    def test_salawat_ligature_voiced(self):
        self.assertEqual(g2p()("ﷺ"), "sˈɑllɑ ʔallˈaːh ʕalˈeːh wusˈallam")

    def test_urdu_dal_mapped(self):
        self.assertEqual(g2p()("ڈال"), "dˈaːl")

    def test_leading_dash_via_stdin(self):
        self.assertEqual(g2p()("- قال أهلا"), "ʔˈaːl ʔˈahlan")

    def test_mandarin_row_no_foreign_phonemes(self):
        self.assertEqual(g2p()("من散هم"), "mˈin hˈumma")

    def test_lexicon_phrases_one_unit(self):
        self.check([
            ("إن شاء الله", "ʔinʃaʔallˈaːh"),
            ("الحمد لله", "ʔilħamdulillˈaːh"),
            ("بسم الله", "bismillˈaːh"),
        ])

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            EgyptianG2P(espeak_root=ESPEAK_ROOT, addressee="x")
        with self.assertRaises(ValueError):
            EgyptianG2P(espeak_root=ESPEAK_ROOT, elision="x")
        with self.assertRaises(ValueError):
            g2p().process("x", addressee="q")


class TestWordLevel(PinCase):
    """The ported arz_g2p.py word layer, end to end."""

    def test_long_vowels(self):
        self.check([
            ("مافيش", "mafˈiːʃ"), ("ساعتين", "saʕtˈeːn"), ("محتاجين", "meħtaɡˈiːn"),
            ("بتاعهم", "bitˈaʕhum"), ("مكانها", "makˈanha"),
        ])

    def test_ccc_repair(self):
        self.check([("قلتش", "ʔˈultiʃ"), ("نفسكم", "nafsˈukum"), ("شكلهم", "ʃaklˈuhum")])

    def test_initial_glottal_consistent(self):
        self.check([("أكتر", "ʔˈaktar"), ("أكبر", "ʔˈakbar"), ("أنا", "ʔˈana"), ("اللي", "ʔˈilli"),
                    ("الأول", "ʔilʔˈawwil"), ("للأسف", "lilʔˈasaf"), ("والأهلي", "wulʔˈahli")])

    def test_no_double_glottal_after_proclitic(self):
        for t in ("بأمرك", "لإسبانيا", "بإحساس"):
            with self.subTest(t=t):
                self.assertNotIn("ʔʔ", g2p()(t))

    def test_geminates_spelled_cc(self):
        for t in ("الدنيا", "خاصة", "مادة", "بحبك"):
            with self.subTest(t=t):
                self.assertNotRegex(g2p()(t), r"[^aeiouɑ]ː")

    def test_doubled_vowels_collapsed(self):
        for t in ("الطاجن", "الطايف", "خمس بيضات"):
            with self.subTest(t=t):
                self.assertNotRegex(g2p()(t), r"([aeiouɑ])ː?\1|ɑa|aɑ")

    def test_final_ya_after_emphatic(self):
        self.check([("فاضي", "fˈɑːdi"), ("راضي", "rˈɑːdi")])


# ── numbers end to end ──────────────────────────────────────────────────────
class TestNumbers(PinCase):
    def test_construct_numerals(self):
        self.check([
            ("3 سنين", "tˈalat sinˈiːn"),
            ("100 جنيه", "mˈit ɡinˈeːh"),
            ("300 جنيه", "tultumˈiːt ɡinˈeːh"),
            ("200 جنيه", "mitˈeːn ɡinˈeːh"),
            ("150 جنيه", "mˈijja wu xamsˈiːn ɡinˈeːh"),
            ("5 أيام", "xˈamas tijjˈaːm"),
            ("10 دقايق", "ʕˈaʃar daʔˈaːjiʔ"),
            ("3 آلاف جنيه", "tˈalat talˈaːf ɡinˈeːh"),
            ("3 مقابل 1", "talˈaːta muqˈaːbil wˈaːħid"),
            ("الساعة 3 الصبح", "ʔissˈaːʕa talˈaːta ssˈobħ"),
        ])

    def test_times(self):
        self.check([
            ("5:05", "xˈamsa wu xˈamsa"),
            ("2:30", "ʔitnˈeːn wu nˈoss"),
            ("2:15", "ʔitnˈeːn wu rˈubʕ"),
            ("2:45", "talˈaːta ʔˈilla rˈubʕ"),
            ("12:00", "ʔitnˈaːʃar"),
            ("الساعة 1", "ʔissˈaːʕa wˈaħda"),
            ("7:30 م", "sˈabʕa wu nˈoss billˈeːl"),
            ("7:30 ص", "sˈabʕa wu nˈoss ʔessˈobħ"),
            ("10am", "ʕˈaʃara ʔessˈobħ"),
            ("7:30 pm", "sˈabʕa wu nˈoss billˈeːl"),
            ("من 9 ص لـ 5 م", "mˈin tˈisʕa ʔessˈobħ lixˈamsa ʔilʕˈɑsr"),
        ])

    def test_score_is_not_a_time(self):
        self.check([("2:1", "ʔitnˈeːn wˈaːħid")])

    def test_decimals_and_separators(self):
        self.check([
            ("2.5", "ʔitnˈeːn wu nˈoss"),
            ("1٫5", "wˈaːħid wu nˈoss"),
            ("2,5", "ʔitnˈeːn wu nˈoss"),
            ("0.5", "nˈoss"),
            ("3.14", "talˈaːta fˈɑːsel ʔarbaʕtˈaːʃar"),
            ("1,500,000", "maljˈoːn wu xumsumˈiːt ʔˈalf"),
            ("1.500.000", "maljˈoːn wu xumsumˈiːt ʔˈalf"),
            ("1٬500", "ʔˈalf wu xumsumˈijja"),
        ])

    def test_percent(self):
        self.check([
            ("50%", "xamsˈiːn fˈi lmˈijja"),
            ("50٪", "xamsˈiːn fˈi lmˈijja"),
            ("٪50", "xamsˈiːn fˈi lmˈijja"),
            ("2.5%", "ʔitnˈeːn wu nˈoss fˈi lmˈijja"),
        ])

    def test_ranges_scores_dates_fractions(self):
        self.check([
            ("25-30", "xˈamsa wu ʕiʃrˈiːn litalatˈiːn"),
            ("4-1", "ʔarbˈaʕa wˈaːħid"),
            ("17/9/2024", "sabaʕtˈaːʃar tˈisʕa ʔalfˈeːn wu ʔarbˈaʕa wu ʕiʃrˈiːn"),
            ("2024-09-17", "sabaʕtˈaːʃar tˈisʕa ʔalfˈeːn wu ʔarbˈaʕa wu ʕiʃrˈiːn"),
            ("1/2", "nˈoss"), ("1/4", "rˈubʕ"), ("3/4", "tˈalat tirbˈaːʕ"),
            ("1 1/2", "wˈaːħid wu nˈoss"),
        ])

    def test_digit_by_digit(self):
        ph = "sˈefr wˈaːħid sˈefr sˈefr wˈaːħid ʔitnˈeːn talˈaːta ʔarbˈaʕa xˈamsa sˈitta sˈabʕa"
        self.check([
            ("01001234567", ph),
            ("0100 123 4567", ph),
            ("+20 100 123 4567", "zˈaːjid ʔitnˈeːn " + ph),
            ("اتصل على 19777", "ʔittˈɑsɑl ʕˈala wˈaːħid tˈisʕa sˈabʕa sˈabʕa sˈabʕa"),
            ("الكود 4821", "ʔilkˈoːd ʔarbˈaʕa tamˈanja ʔitnˈeːn wˈaːħid"),
        ])
        # a phone number in groups, whatever the grouping, the separator or
        # what is around it (after على, inside a sentence)
        for t in ("0100 1 2 3 4567", "01 00 12 34 567", "0100.123.4567", "0 1 0 0 1 2 3 4 5 6 7",
                  "010-0123-4567"):
            with self.subTest(t=t):
                self.assertEqual(g2p()(t), ph)
        self.assertEqual(g2p()("كلمني على 0100 123 4567 بكرة"),
                         "kallˈimni ʕˈala " + ph + " bˈukra")
        # not a phone number: prices, counts, years, a list from 0, a decimal
        self.check([
            ("0 100", "sˈefr mˈijja"),
            ("سعره 1 500 جنيه", "sˈeʕru wˈaːħid xumsumˈiːt ɡinˈeːh"),
            ("بـ 0 100 200 300 جنيه", "bisˈefr mˈijja mitˈeːn tultumˈiːt ɡinˈeːh"),
            ("النتيجة 0 0", "ʔinnatˈiːɡa sˈefr sˈefr"),
            ("0.5 كيلو", "nˈoss kˈiːlu"),
        ])
        self.assertNotIn("sˈefr wˈaːħid", g2p()("سنة 2024 و 2025"))
        # a 14-digit national ID
        self.assertEqual(len(g2p()("29801011234567").split()), 14)
        # a round number stays a quantity
        self.assertEqual(g2p()("1000000"), "maljˈoːn")

    def test_ordinals_and_definite_numbers(self):
        self.check([
            ("الدور ال5", "ʔiddˈoːr ʔilxˈaːmis"),
            ("ال3 أيام", "ʔittˈalat ʔajjˈaːm"),
            ("ال20", "ʔilʕiʃrˈiːn"),
            ("الـ 3", "ʔittalˈaːta"),
            ("1st", "ʔˈawwil"),
        ])

    def test_minus_and_degrees(self):
        self.check([
            ("الحرارة -3", "ʔilħarˈaːra nˈɑːʔes talˈaːta"),
            ("30°", "talatˈiːn dˈaraɡa"),
            ("5°", "xˈamas darɡˈaːt"),
        ])

    def test_clitic_numbers(self):
        self.check([("بـ20 جنيه", "biʕiʃrˈiːn ɡinˈeːh"), ("ب5", "bixˈamsa")])

    def test_no_digit_survives(self):
        for t in ("1", "٣", "12345", "3.5.6.7", "1/0", "99:99", "5:5:5", "0", "-0", "1e5", "٫٫"):
            with self.subTest(t=t):
                ph = g2p()(t)
                self.assertNotRegex(ph, r"[0-9٠-٩]")
                validate_tts_tokens(ph)


class TestAbbreviations(PinCase):
    def test_currency(self):
        self.check([
            ("100$", "mˈit dulˈɑːr"), ("$100", "mˈit dulˈɑːr"),
            ("50 EGP", "xamsˈiːn ɡinˈeːh"), ("70 LE", "sabʕˈiːn ɡinˈeːh"),
            ("20 ج.م", "ʕiʃrˈiːn ɡinˈeːh"), ("15 ج", "xamastˈaːʃar ɡinˈeːh"),
            ("10€", "ʕˈaʃara jˈuːru"),
        ])

    def test_units(self):
        self.check([
            ("5 كم", "xˈamsa kˈiːlo"), ("20 سم", "ʕiʃrˈiːn sˈanti"),
            ("3 كجم", "talˈaːta kˈiːlo"), ("60 كم/س", "sittˈiːn kˈiːlo fˈi ssˈaːʕa"),
            ("5 km", "xˈamsa kˈiːlo"),
        ])

    def test_titles(self):
        self.check([
            ("د. أحمد", "duktˈoːr ʔˈaħmad"),
            ("أ. منى", "ʔustˈaːza mˈuna"),
            ("م. محمد", "muhˈandis moħˈammad"),
        ])

    def test_tatweel_proclitics(self):
        self.check([
            ("الـ بيت", "ʔilbˈeːt"), ("بـ الفلوس", "bilfilˈuːs"), ("لـ محمد", "limoħˈammad"),
            ("الـ WiFi", "ʔilwajfˈaːj"),
        ])

    def test_lone_letter_is_its_name(self):
        self.check([("حرف ب", "ħˈarf bˈaːʔ")])


# ── Latin script ────────────────────────────────────────────────────────────
class TestLatin(PinCase):
    def test_brands(self):
        self.check([
            ("WhatsApp", "wˈatsab"), ("WiFi", "wajfˈaːj"), ("iPhone", "ʔajfˈoːn"),
            ("Vodafone", "fodafˈoːn"), ("Orange", "ʔorˈanʒ"), ("Etisalat", "ʔitisalˈaːt"),
            ("e&", "ʔˈiː ʔˈand"), ("Instagram", "ʔinstaɡrˈaːm"), ("Facebook", "fˈeːsbuk"),
            ("YouTube", "jutjˈuːb"), ("Google", "ɡˈuːɡil"), ("Uber", "ʔˈuːbar"),
            ("Netflix", "netflˈiks"), ("OK", "ʔˈokeː"),
        ])

    def test_acronyms_spelled(self):
        self.check([
            ("VIP", "fˈiː ʔˈaj bˈiː"), ("PDF", "bˈiː dˈiː ʔˈif"),
            ("CR7", "sˈiː ʔˈaːr sˈifin"), ("4G", "fˈoːr ʒˈiː"), ("ABC", "ʔˈeː bˈiː sˈiː"),
        ])

    def test_fallback_mapper(self):
        self.check([("meeting", "miːtˈinɡ"), ("weekend", "wiːkˈend"), ("the best", "zˈa bˈest")])

    def test_mixed_sentence(self):
        self.check([
            ("بعتلك على WhatsApp", "baʕattˈilak ʕˈala wˈatsab"),
            ("iPhone 15", "ʔajfˈoːn xamastˈaːʃar"),
            ("في الـ VIP", "fˈi lfˈiː ʔˈaj bˈiː"),
        ])

    def test_email_url(self):
        self.check([
            ("ahmed@gmail.com", "ʔˈaħmad ʔˈat ʒimˈeːl dˈot kˈom"),
            ("www.google.com", "dablˈiju dablˈiju dablˈiju dˈot ɡˈuːɡil dˈot kˈom"),
        ])

    def test_decimal_before_scale_word(self):
        self.check([("1.5 مليون", "maljˈoːn wu nˈoss"),
                    ("2.5 مليار", "maljarˈeːn wu nˈoss"),
                    ("1.5 ألف", "ʔˈalf wu nˈoss"),
                    ("1.2 مليون", "maljˈoːn wu mitˈeːn ʔˈalf")])

    def test_arabic_script_loans(self):
        self.check([
            ("كود", "kˈoːd"), ("الواي فاي", "ʔilwajfˈaːj"), ("اللابتوب", "ʔillˈabtob"),
            ("الباسورد", "ʔilbasswˈoːrd"), ("في الميتنج", "fˈi lmiːtˈinɡ"),
            ("واتساب", "wˈatsab"),
        ])

    def test_only_tts_tokens_for_random_latin(self):
        rnd = random.Random(7)
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'&-"
        words = ["".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 12))) for _ in range(300)]
        for (_, ph), w in zip(g2p().process_batch(words), words):
            with self.subTest(w=w):
                validate_tts_tokens(ph, w)

    def test_module_outputs_in_inventory(self):
        for key, ipa in latin.LOANS.items():
            with self.subTest(key=key):
                validate_tts_tokens(" ".join(cairene_stress(initial_glottal(w)) for w in ipa.split()))
        for key, ipa in latin.ARABIC_LOANS.items():
            with self.subTest(key=key):
                validate_tts_tokens(" ".join(cairene_stress(initial_glottal(w)) for w in ipa.split()))


# ── cross-word sandhi ───────────────────────────────────────────────────────
class TestSandhi(PinCase):
    def test_article_elision(self):
        self.check([
            ("في البيت", "fˈi lbˈeːt"),
            ("على الفاضي", "ʕˈala lfˈɑːdi"),
            ("في الشارع", "fˈi ʃʃˈaːreʕ"),
            ("على الأرض", "ʕˈala lʔˈɑrd"),
            ("ده اللي", "dˈa llˈi"),
        ])

    def test_elision_before_emphatic_sun_letter(self):
        # the article is ʔe- before ص ض ط ظ (v4): elided after a vowel all the same
        self.check([("في الصبح", "fˈi ssˈobħ"), ("على الضهر", "ʕˈala ddˈɑhr"), ("ده الصح", "dˈa ssˈɑħħ")])

    def test_no_elision_after_consonant_or_pause(self):
        self.check([
            ("حال الدنيا", "ħˈaːl iddˈunja"),
            ("في، البيت", "fˈi ʔilbˈeːt"),
            ("في إزاي", "fˈi ʔizzˈaːj"),       # not an article
        ])

    def test_elision_placement_previous(self):
        g = EgyptianG2P(espeak_root=ESPEAK_ROOT, elision="previous")
        self.check([("في البيت", "fˈil bˈeːt"), ("في الشارع", "fˈiʃ ʃˈaːreʕ")], g=g)
        g = EgyptianG2P(espeak_root=ESPEAK_ROOT, elision="off")
        self.check([("في البيت", "fˈi ʔilbˈeːt")], g=g)

    def test_construct_state(self):
        self.check([
            ("شوية ملح", "ʃwˈajjit mˈalħ"),
            ("خدمة العملاء", "xˈidmit ilʕomalˈaːʔ"),
            ("جامعة القاهرة", "ɡˈamʕet ilqaːhˈira"),   # -et after ʕ (v4: جامعتك ɡamʕetak)
            ("مدينة نصر", "madˈiːnit nˈɑsr"),
            ("كوباية الشاي", "kubbˈaːjit iʃʃˈaːj"),
            # round 2: kin / possessed partners, collocations, numbers, containers
            ("عربية بابا", "ʕarabˈijjit bˈaːba"),
            ("شقة أخويا", "ʃˈaʔʔit ʔaxˈuːja"),
            ("أوضة نوم", "ʔˈoːdet nˈoːm"),                 # -et after ض
            ("علبة مناديل", "ʕˈolbit manadˈiːl"),
            ("صفحة 5", "sˈɑfħet xˈamsa"),
        ])

    def test_construct_type_heads(self):
        self.check([("عندي حصة رسم", "ʕˈandi ħˈesset rˈasam"), ("حصة عربي", "ħˈesset ʕˈarabi"),
                    ("عندنا عزومة الخميس", "ʕandˈina ʕozˈuːma lxamˈiːs"),       # a day name: no -it
                    ("استنى شوية الأكل يخلص", "ʔistˈanna ʃwˈajja lʔˈakl jˈixlɑs")])   # adverbial شوية

    def test_construct_not_before_adjective(self):
        self.check([
            ("كمية كبيرة", "kammˈijja kibˈiːra"),
            ("عربية حمرا", "ʕarabˈijja ħˈamra"),
            ("مرة واحدة", "mˈarrɑ wˈaħda"),
            ("شوية كتير", "ʃwˈajja kitˈiːr"),
        ])

    def test_construct_state_negative(self):
        self.check([
            ("حاجة حلوة", "ħˈaːɡa ħˈelwa"),                  # adjective: no partner
            ("حاجة جميلة جدا", "ħˈaːɡa ɡamˈiːla ɡˈiddan"),   # a name-word, not a name
            ("الشركة الكبيرة", "ʔiʃʃˈirka lkibˈiːra"),        # definite head
            ("شوية، ملح", "ʃwˈajja mˈalħ"),                  # pause
            ("أهم حاجة البركة", "ʔahˈamm ħˈaːɡa lbˈaraka"),  # predicate after an elative
            ("على فكرة الموضوع", "ʕˈala fˈikra lmɑwdˈuːʕ"),  # idiom
            ("كل حاجة بالصوت", "kˈull ħˈaːɡa bessˈoːt"),     # a prepositional phrase
            ("كده الموضوع", "kˈida lmɑwdˈuːʕ"),              # adverb in ه
        ])

    def test_construct_off(self):
        g = EgyptianG2P(espeak_root=ESPEAK_ROOT, construct=False)
        self.check([("شوية ملح", "ʃwˈajja mˈalħ")], g=g)

    def test_epenthesis_flag(self):
        self.check([("كل حاجة", "kˈull ħˈaːɡa")])          # default off
        g = EgyptianG2P(espeak_root=ESPEAK_ROOT, epenthesis=True)
        self.check([("كل حاجة", "kˈulli ħˈaːɡa"), ("بنت حلوة", "bˈinti ħˈelwa"),
                    ("كل، حاجة", "kˈull ħˈaːɡa")], g=g)


# ── context gender ──────────────────────────────────────────────────────────
class TestGender(PinCase):
    def test_default_masculine(self):
        self.check([
            ("عندك حق", "ʕˈandak ħˈaʔʔ"),
            ("بحبك أوي", "baħˈebbak ʔˈawi"),
            ("إنت عملت إيه؟", "ʔˈinta ʕamˈalt ʔˈeːh"),
            ("يا أحمد، عندك حق", "jˈa ʔˈaħmad ʕˈandak ħˈaʔʔ"),
            ("إزيك يا باشا", "ʔizzˈajjak jˈa bˈaːʃa"),
        ])

    def test_feminine_pronoun_cue(self):
        self.check([
            ("إنتي عاملة إيه؟ أنا مستنيك", "ʔˈinti ʕˈamla ʔˈeːh ʔˈana mistannˈiːki"),
            ("إنتي روحت فين؟", "ʔˈinti rˈoħti fˈeːn"),
            ("انتي ما قلتليش ليه؟", "ʔˈinti mˈa ʔultilˈiːʃ lˈeːh"),
        ])

    def test_vocative_cue(self):
        self.check([
            ("يا مدام، عندك حق", "jˈa madˈaːm ʕˈandik ħˈaʔʔ"),
            ("يا أستاذة، ممكن أسألك؟", "jˈa ʔustˈaːza mˈumkin ʔasʔˈalik"),
            ("يا حبيبتي، ربنا يخليك", "jˈa ħabˈibti rabbˈina jixallˈiːki"),
            ("يا ماما، أنا بحبك", "jˈa mˈaːma ʔˈana baħˈebbik"),
            ("إزيك يا هبة", "ʔizzˈajjik jˈa hˈiba"),
            ("إنت عملت إيه يا منى؟", "ʔˈinti ʕamˈalti ʔˈeːh jˈa mˈuna"),
            ("شكرا ليك يا سارة", "ʃˈukran lˈiːki jˈa sˈaːra"),
        ])

    def test_agreement_cue(self):
        self.check([
            ("إنت تعبانة النهارده؟", "ʔˈinti taʕbˈaːna nnahˈarda"),
            ("انت كويسة؟ عندك حاجة؟", "ʔˈinti kuwajjˈisa ʕˈandik ħˈaːɡa"),
        ])

    def test_explicit_form_cue(self):
        self.check([
            ("ربنا يخليكي ويحفظك", "rabbˈina jixallˈiːki wujeħfˈɑzek"),
            ("خليكي معايا، عندك وقت؟", "xallˈiːki maʕˈaːja ʕˈandik wˈaʔt"),
        ])

    def test_given_kasra(self):
        self.check([
            ("بحبكِ", "baħˈebbik"),
            ("عليكِ", "ʕalˈeːki"),
            ("كتبتِ الجواب", "katˈabti lɡawˈaːb"),       # -ti is vowel-final: elision
            ("معاكِ ومعاك", "maʕˈaːki wumaʕˈaːki"),
            ("نفسكَ", "nˈafsak"),
        ])

    def test_negation_forms(self):
        self.check([("يا مدام، مبحبكش", "jˈa madˈaːm mabaħebbikˈiːʃ")])

    def test_first_person_verb_untouched(self):
        self.check([("أنا عملت كده عشانك يا مريم", "ʔˈana ʕamˈalt kˈida ʕaʃˈaːnik jˈa mˈarjam")])

    def test_stem_k_untouched(self):
        # ك of the stem never flips, even for a feminine addressee
        g = EgyptianG2P(espeak_root=ESPEAK_ROOT, addressee="f")
        for t in ("شباك", "السمك", "مبروك", "يضحك", "هناك", "مايك"):
            with self.subTest(t=t):
                self.assertEqual(g2p()(t), g(t))
        self.assertNotEqual(g2p()("اسمك"), g("اسمك"))      # اسمك IS the suffix: ʔismik

    def test_document_setting(self):
        g = EgyptianG2P(espeak_root=ESPEAK_ROOT, addressee="f")
        self.check([("عندك حق", "ʕˈandik ħˈaʔʔ"), ("عليك", "ʕalˈeːki"), ("إنت فين؟", "ʔˈinti fˈeːn")], g=g)
        g = EgyptianG2P(espeak_root=ESPEAK_ROOT, addressee="m")
        self.check([("يا مريم، نفسك في إيه؟", "jˈa mˈarjam nˈifsak fˈi ʔˈeːh")], g=g)
        # a per-call override
        self.assertEqual(g2p()("عندك حق", addressee="f"), "ʕˈandik ħˈaʔʔ")

    def test_third_feminine_perfect(self):
        self.check([
            ("هي عملت كده", "hˈijja ʕˈamalit kˈida"),
            ("البنت كتبت الجواب", "ʔilbˈint kˈatabit ilɡawˈaːb"),
            ("مراتي طبخت النهارده", "mirˈaːti tˈɑbɑxit innahˈarda"),
            ("هي فهمت", "hˈijja fˈihmit"),            # with syncope
            ("أنا كتبت الجواب", "ʔˈana katˈabt ilɡawˈaːb"),
            ("هي قلت", "hˈijja ʔˈult"),               # hollow: 3fs is قالت
            ("إنك اتجوزت", "ʔˈinnak ʔitɡawwˈizt"),
        ])

    def test_detect_addressee(self):
        self.assertEqual(gender.detect_addressee("إنتي فين"), "f")
        self.assertEqual(gender.detect_addressee("يا مدام"), "f")
        self.assertEqual(gender.detect_addressee("يا باشا"), "m")
        self.assertIsNone(gender.detect_addressee("عندك حق"))
        self.assertIsNone(gender.detect_addressee("هاحكي لكم"))          # حكي root
        self.assertIsNone(gender.detect_addressee("زي ليفاندوفسكي"))     # a name in -سكي
        self.assertIsNone(gender.detect_addressee("يا خسارة"))           # exclamation
        self.assertIsNone(gender.detect_addressee("اللي انت عايزه"))     # ʕajzu, not ʕajza

    def test_rewrites(self):
        self.assertEqual(gender.fem_k("nafsak"), "nafsik")
        self.assertEqual(gender.fem_k("ʕaleːk"), "ʕaleːki")
        self.assertEqual(gender.fem_k("mabaħbakʃ"), "mabaħbikiːʃ")
        self.assertEqual(gender.fem_t("ʕamalt"), "ʕamalti")
        self.assertEqual(gender.fem_t("maʕamaltʃ"), "maʕamaltiːʃ")
        self.assertEqual(gender.third_f("katabt"), "katabit")
        self.assertEqual(gender.third_f("fihimt"), "fihmit")
        self.assertEqual(gender.third_f("itʕallimt"), "itʕallimit")
        self.assertTrue(gender.is_k_suffix("قلتلك"))
        self.assertFalse(gender.is_k_suffix("بيضحك"))
        self.assertFalse(gender.is_k_suffix("البنك"))
        self.assertTrue(gender.is_k_suffix("وشك"))


class TestCleaner(unittest.TestCase):
    """The legacy one-shot cleaner (raw espeak line -> Kokoro tokens)."""

    def test_emphatic_marker_stripped_backed_vowel_kept(self):
        self.assertEqual(clean_phonemes("sˤˈaːr"), "sˈaːr")
        self.assertEqual(clean_phonemes("sˤˈoːm"), "sˈoːm")
        self.assertEqual(clean_phonemes("sˤˈuːrɑ"), "sˈuːrɑ")

    def test_language_markers_stripped(self):
        self.assertEqual(clean_phonemes("(en)aɪ lˈʌv(arz) mˈasr"), "aɪ lˈʌv mˈasr")

    def test_syllable_dots_stripped(self):
        self.assertEqual(clean_phonemes("a.b"), "ab")

    def test_digit_surviving_raises(self):
        with self.assertRaises(ValueError):
            clean_phonemes("ab1cd", source="test")
        with self.assertRaises(ValueError):
            clean_phonemes("ab٣cd", source="test")

    def test_unknown_symbol_raises(self):
        with self.assertRaises(ValueError) as cm:
            validate_vocab("a😀b", source="test input")
        self.assertIn("😀", str(cm.exception))


class TestRobustness(unittest.TestCase):
    def test_random_unicode_never_leaks(self):
        rnd = random.Random(11)
        pool = ("مصر في البيت 3 ٣ 5:05 2.5 % ٪ $ € £ ـ ً ٌ ٍ َ ُ ِ ّ ْ ٰ ٱ ﷺ ﻻ ک ی "
                "😀 🎉 👍 ★ ✓ • © ® ™ ° § ¶ ¤ ¢ → ← ↑ ∞ ≈ ≠ ± × ÷ ½ ¼ ⅓ ڜ ݐ ࢠ ۺ ؽ "
                "​ ‌ ‍ ‎ ‫ ﻿ WiFi iPhone ABC x7 "
                "- – — / \\ | @ # & * + = ^ ~ ` ' \" « » ( ) [ ] { } < > ، ؛ ؟ ? ! . … : ; ,").split(" ")
        texts = [" ".join(rnd.choice(pool) for _ in range(rnd.randint(1, 15))) for _ in range(400)]
        texts += ["".join(rnd.choice(pool) for _ in range(rnd.randint(1, 8))) for _ in range(200)]
        for (_, ph), t in zip(g2p().process_batch(texts), texts):
            with self.subTest(t=t):
                validate_tts_tokens(ph, t)
                self.assertNotRegex(ph, r"[0-9]")


@unittest.skipUnless(os.path.exists(MANIFEST), f"manifest not found at {MANIFEST}")
class TestManifest(unittest.TestCase):
    def test_sample_strict_and_no_unknown(self):
        texts = [json.loads(line)["text"] for line in open(MANIFEST, encoding="utf-8")]
        rows = random.Random(42).sample(texts, 400)
        g = EgyptianG2P(espeak_root=ESPEAK_ROOT)
        pairs = g.process_batch(rows)
        for (_, ph), raw in zip(pairs, rows):
            validate_tts_tokens(ph, raw)
        self.assertEqual(g.unknown_dropped, 0)


@unittest.skipUnless(os.path.exists(PARQUET), f"corpus parquet not found at {PARQUET}")
class TestCorpus(unittest.TestCase):
    def test_200_rows_zero_unknown_symbols(self):
        pd = pytest_import_pandas(self)
        df = pd.read_parquet(PARQUET)
        rows = df["Arabic"].dropna().sample(200, random_state=42).tolist()
        g2p_ = EgyptianG2P(espeak_root=ESPEAK_ROOT)
        pairs = g2p_.process_batch(rows)
        self.assertEqual(len(pairs), 200)
        for (display, ph), raw in zip(pairs, rows):
            validate_tts_tokens(ph, raw)
            self.assertNotRegex(ph, r"[0-9٠-٩]")
        print(f"\n[g2p summary] {g2p_.summary()}")


def pytest_import_pandas(testcase):
    try:
        import pandas

        return pandas
    except ImportError:
        testcase.skipTest("pandas not installed")


if __name__ == "__main__":
    unittest.main()


# ── context gender over a whole sentence (egy-v2 round 2) ──────────────────
DEV = os.path.join(os.path.dirname(__file__), "dev")


def _dev_rows(name):
    with open(os.path.join(DEV, name), encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip() and not line.startswith("#")]


class TestContext(PinCase):
    def target_ipa(self, sentence, word, **kw):
        """The IPA of ``word`` in ``sentence``, read as tiny_voca reads it:
        split at the pauses, the phrases sharing one context."""
        import re as _re
        phrases = [p.strip() for p in _re.split("[،,.؟?!:;؛…]+", sentence) if p.strip()]
        out = []
        for _, ph in g2p().process_phrases(phrases, text=sentence, **kw):
            out += ph.split()
        toks = _re.findall("[ء-يً-ْ]+", sentence)
        self.assertEqual(len(out), len(toks), (sentence, out))
        return out[toks.index(word)].replace("ˈ", "").replace("ˌ", "")

    def test_dev_set(self):
        # my own sentences (tests/dev/*.tsv); the expected forms
        # follow the voice's base readings, which move with the espeak tree,
        # so the gate is a rate, and every miss is printed
        rows = (_dev_rows("context_gender.tsv") + _dev_rows("context_gender2.tsv") + _dev_rows("third_fem.tsv")
                + _dev_rows("homographs.tsv"))
        got = [self.target_ipa(r[0], r[1]) for r in rows]
        bad = [(r[0], r[2], x) for r, x in zip(rows, got) if x != r[2]]
        for b in bad:
            print("  context miss:", *b)
        self.assertLessEqual(len(bad), len(rows) // 20, bad)

    def test_homograph_senses(self):
        # one spelling, two Cairene readings, the sentence decides
        # (tests/dev/homographs2.tsv: the expected reading is a substring of
        # the target's IPA, the article / proclitic aside); a rate, as above
        rows = _dev_rows("homographs2.tsv")
        got = [self.target_ipa(r[0], r[1]) for r in rows]
        bad = [(r[0], r[2], x) for r, x in zip(rows, got) if r[2] not in x]
        for b in bad:
            print("  homograph miss:", *b)
        self.assertLessEqual(len(bad), len(rows) // 20, bad)

    def test_homograph_spot_checks(self):
        self.assertEqual(self.target_ipa("أنا نفسي أسافر", "نفسي"), "nifsi")
        self.assertEqual(self.target_ipa("خلي بالك من نفسك", "نفسك"), "nafsak")
        self.assertEqual(self.target_ipa("يا عمر تعالى", "عمر"), "ʕomar")
        self.assertEqual(self.target_ipa("عمر ما حد قالي كده", "عمر"), "ʕomr")
        self.assertEqual(self.target_ipa("فيه تلات فرق في المجموعة", "فرق"), "firaʔ")
        self.assertEqual(self.target_ipa("فيه فرق كبير بينهم", "فرق"), "farʔ")
        self.assertEqual(self.target_ipa("فكّر شوية", "فكّر"), "fakkar")      # a written shadda decides

    def test_third_feminine_from_lexicon(self):
        # the voice's paradigm rows give the 3fs reading, clitics included
        self.assertEqual(self.target_ipa("هي كتبتلي رسالة", "كتبتلي"), "katabitli")
        self.assertEqual(self.target_ipa("البنت فهمت الدرس", "فهمت"), "fihmit")
        self.assertIn(self.target_ipa("هي مفهمتش حاجة", "مفهمتش"), ("mafhimitʃ", "mafihmitʃ"))   # the voice's 3fs neg

    def test_verb_subject_order_and_topic(self):
        self.assertEqual(self.target_ipa("اتصلت البنت بيا الصبح", "اتصلت"), "ʔittɑsɑlit")
        self.assertEqual(self.target_ipa("مامتي راحت السوق واشترت خضار", "واشترت"), "wiʃtarit")
        self.assertEqual(self.target_ipa("شربت القهوة وكتبت الجواب", "وكتبت"), "wukatabt")   # القهوة is the object
        self.assertEqual(self.target_ipa("قعدت أعيط طول الليل", "قعدت"), "ʔaʕadt")

    def test_phrases_share_context(self):
        self.assertEqual(self.target_ipa("يا سلمى، عملت إيه في الامتحان؟", "عملت"), "ʕamalti")
        self.assertEqual(self.target_ipa("مامتي، لما رجعت من الشغل، نامت", "رجعت"), "riɡʕet")
        self.assertEqual(self.target_ipa("يا مريم، نفسك في إيه؟", "نفسك"), "nifsik")   # نفسك في إيه: the wish, nifs-

    def test_long_vowel_k_written_masculine(self):
        # a feminine participle + -aːk and a plural verb + -uːk spell their 2fs
        # with ـكي: عايزاك / شافوك stay masculine even for a feminine addressee
        g = EgyptianG2P(espeak_root=ESPEAK_ROOT, addressee="f")
        for w in ("عايزاك", "شايفاك", "مستنياك", "شافوك", "بيحبوك"):
            with self.subTest(w=w):
                self.assertEqual(g(w), g2p()(w))
        # the host's own long vowel is spelled ـك in both genders
        for w, want in (("عليك", "ʕalˈeːki"), ("أبوك", "ʔabˈuːki"), ("معاك", "maʕˈaːki")):
            with self.subTest(w=w):
                self.assertEqual(g(w), want)

    def test_customer_service_masculine_default(self):
        # تقولي (verb + لي) is not a 2fs cue; يا فندم is neutral: the sentence
        # stays masculine, and تقولي is read as the masculine + dative tiʔulli
        t = "تمام يا فندم، أنا فاهم إن حضرتك عندك مشكلة … ممكن بعد إذنك تقولي رقم الحساب"
        self.assertEqual(self.target_ipa(t, "حضرتك"), "ħɑdritɑk")
        self.assertEqual(self.target_ipa(t, "عندك"), "ʕandak")
        self.assertEqual(self.target_ipa(t, "إذنك"), "ʔiznak")
        self.assertEqual(self.target_ipa(t, "تقولي"), "tiʔulli")

    def test_walla(self):
        self.assertEqual(self.target_ipa("عايز شاي ولا قهوة؟", "ولا"), "walla")
        self.assertEqual(self.target_ipa("لا ده ولا ده", "ولا"), "wala")
        self.assertEqual(self.target_ipa("مش عايز ولا حاجة", "ولا"), "wala")

    def test_imperative_homograph(self):
        self.assertEqual(self.target_ipa("شد الباب وراك", "شد"), "ʃidd")
        self.assertEqual(self.target_ipa("هو شد الباب", "شد"), "ʃadd")

    def test_malak(self):
        self.assertEqual(self.target_ipa("إنت تعبان؟ مالك", "مالك"), "maːlak")
        self.assertEqual(self.target_ipa("مالك يا نهى؟", "مالك"), "maːlik")

    def test_lexicon_spread(self):
        from arz_frontend.lexicon import spread
        self.assertEqual(spread("Xaba.t[tilha"), "Xa.ba.t[tilha.")
        self.assertEqual(spread("katabit"), "katabit")


class TestRound2Words(PinCase):
    def test_msa_future(self):
        g = g2p()
        self.assertTrue(g("سيتم").replace("ˈ", "").startswith("sajatimm"))
        self.assertEqual(g("ستتوقف").replace("ˈ", ""), "satatwaqqaf")
        # not the future: ستات, سيارة, ستاشر
        self.check([("ستات", "sittˈaːt"), ("ستاشر", "sittˈaːʃar")])
        self.assertTrue(g("سيارة").replace("ˈ", "").startswith("sajjaːr"))

    def test_suffix_vowel_cue_and_bare_word_for_espeak(self):
        g = g2p()
        self.assertEqual(g("كتبْتُ").replace("ˈ", ""), "katabt")        # damma: 1s (espeak alone: katbit)
        self.assertEqual(g("كَتَبْتِ").replace("ˈ", ""), "katabti")     # kasra: 2fs
        self.assertEqual(g("كتبتْ").replace("ˈ", ""), "katabit")        # sukun: 3fs

    def test_written_numerals(self):
        self.check([("تلاتة أيام", "tˈalat tijjˈaːm"), ("خمس شهور", "xˈamas tˈuʃhur"),
                    ("خمسمية جنيه", "xumsumˈijja ɡinˈeːh"), ("عشرة آلاف", "ʕˈaʃar talˈaːf")])

    def test_decimal_before_scale_word(self):
        self.check([("1.5 مليون", "maljˈoːn wu nˈoss"),
                    ("2.5 مليار", "maljarˈeːn wu nˈoss"),
                    ("1.5 ألف", "ʔˈalf wu nˈoss"),
                    ("1.2 مليون", "maljˈoːn wu mitˈeːn ʔˈalf")])

    def test_arabic_script_loans(self):
        self.check([("الكافيه", "ʔilkafˈeːh"), ("الفايل", "ʔilfˈajl"), ("كابتشينو", "kabutʃˈiːno")])


# ── text normalization: numbers, dates, phones (round 3) ────────────────────
class TestNumberReadings(PinCase):
    def test_unit_nouns_take_the_absolute_numeral(self):
        # خمسة جنيه, تلاتة كيلو: the construct (xamas) is for a plural noun
        self.check([
            ("5 جنيه", "xˈamsa ɡinˈeːh"), ("10 جنيه", "ʕˈaʃara ɡinˈeːh"),
            ("7 دولار", "sˈabʕa dulˈɑːr"), ("4 كيلو", "ʔarbˈaʕa kˈiːlu"),
            ("الـ 5 كيلو", "ʔilxˈamsa kˈiːlu"), ("بـ 3 جنيه", "bitalˈaːta ɡinˈeːh"),
            ("100 جنيه", "mˈit ɡinˈeːh"), ("5 كتب", "xˈamas kˈatab"),
        ])

    def test_hundreds_before_a_scale_word(self):
        self.check([
            ("100000", "mˈit ʔˈalf"), ("300000 جنيه", "tultumˈiːt ʔˈalf ɡinˈeːh"),
            ("100 مليون", "mˈit maljˈoːn"), ("5 ملايين", "xˈamas malajˈiːn"),
        ])

    def test_halves_of_a_scale_word(self):
        self.check([
            ("2.5 مليون", "maljonˈeːn wu nˈoss"), ("0.5 مليون", "nˈoss maljˈoːn"),
            ("1.25 مليون", "maljˈoːn wu rˈubʕ"),
        ])

    def test_prices_with_piastres_and_cents(self):
        self.check([
            ("12.40 جنيه", "ʔitnˈaːʃar ɡinˈeːh wuʔarbiʕˈiːn ʔˈirʃ"),
            ("9.99 دولار", "tˈisʕa dulˈɑːr wutˈisʕa wu tisʕˈiːn sˈint"),
            ("0.99 دولار", "tˈisʕa wu tisʕˈiːn sˈint"),
            ("15.50 جنيه", "xamastˈaːʃar wu nˈoss ɡinˈeːh"),
            ("3,750.25 جنيه", "tˈalat talˈaːf wu subʕumˈijja wu xamsˈiːn wu rˈubʕ ɡinˈeːh"),
        ])

    def test_proclitic_glued_to_a_number(self):
        self.check([("بـ 25,000 جنيه", "bixˈamsa wu ʕiʃrˈiːn ʔˈalf ɡinˈeːh")])

    def test_vulgar_fractions(self):
        self.check([("½ كيلو", "nˈoss kˈiːlu"), ("1½ لتر", "wˈaːħid wu nˈoss lˈitr")])

    def test_dates_scores_ranges_years(self):
        self.check([
            ("يوم 1/1", "jˈoːm wˈaːħid wˈaːħid"), ("يوم 5/6", "jˈoːm xˈamsa sˈitta"),
            ("2024/2025", "ʔalfˈeːn wu ʔarbˈaʕa wu ʕiʃrˈiːn ʔalfˈeːn wu xˈamsa wu ʕiʃrˈiːn"),
            ("النتيجة 0-1", "ʔinnatˈiːɡa sˈefr wˈaːħid"),
            ("الماتش خلص 1-3", "ʔilmˈatʃ xˈiles wˈaːħid talˈaːta"),
            ("مواعيد العمل 9-5", "mawaʕˈiːd ilʕˈamal tˈisʕa lixˈamsa"),
            ("25-30", "xˈamsa wu ʕiʃrˈiːn litalatˈiːn"),
            ("سنة 1445هـ", "sˈanit ʔˈalf wu rubʕumˈijja wu xˈamsa wu ʔarbiʕˈiːn hˈiɡri"),
            ("مساحة 120 م²", "masˈaːħa mˈijja wu ʕiʃrˈiːn mˈitr murˈabbaʕ"),
            ("سنة 500 م", "sˈanit xumsumˈijja milˈaːdi"),
        ])

    def test_hotlines_codes_and_phone_numbers(self):
        d = lambda s: " ".join(N.DIGITS[int(c)].replace("waːħid", "wˈaːħid") for c in s)
        self.check([
            ("اتصل بينا على 19777", "ʔittˈɑsɑl bˈiːna ʕˈala wˈaːħid tˈisʕa sˈabʕa sˈabʕa sˈabʕa"),
            ("19777", "wˈaːħid tˈisʕa sˈabʕa sˈabʕa sˈabʕa"),
            ("الخط الساخن 16789", "ʔilxˈɑtt issˈaːxin wˈaːħid sˈitta sˈabʕa tamˈanja tˈisʕa"),
            ("رقم خدمة العملاء 15999", "rˈaqam xˈidmit ilʕomalˈaːʔ wˈaːħid xˈamsa tˈisʕa tˈisʕa tˈisʕa"),
            ("كود التفعيل 4729", "kˈoːd ittafʕˈiːl ʔarbˈaʕa sˈabʕa ʔitnˈeːn tˈisʕa"),
            ("الرمز البريدي 11511", "ʔirrˈamz ilbarˈiːdi wˈaːħid wˈaːħid xˈamsa wˈaːħid wˈaːħid"),
            ("رقم الطلب #45821", "rˈaqam ettˈɑlɑb ʔarbˈaʕa xˈamsa tamˈanja ʔitnˈeːn wˈaːħid"),
            ("ابعت كلمة نعم على 5050", "ʔˈibʕat kˈilma nˈaʕam ʕˈala xˈamsa sˈefr xˈamsa sˈefr"),
            ("OTP 482913", "ʔˈoː tˈiː bˈiː ʔarbˈaʕa tamˈanja ʔitnˈeːn tˈisʕa wˈaːħid talˈaːta"),
            ("الـ PIN بتاعك 1234", "ʔˈilbin bitˈaːʕak wˈaːħid ʔitnˈeːn talˈaːta ʔarbˈaʕa"),
            ("ت: 01012345678", "tilifˈoːn sˈefr wˈaːħid sˈefr wˈaːħid ʔitnˈeːn talˈaːta ʔarbˈaʕa "
                               "xˈamsa sˈitta sˈabʕa tamˈanja"),
        ])
        self.assertEqual(len(g2p()("رقم البيت 02-23456789").split()), 12)
        self.assertEqual(len(g2p()("رقم الكارت 1234 5678 9012 3456").split()), 18)

    def test_quantities_stay_cardinals(self):
        self.check([
            ("19500 جنيه", "tisaʕtˈaːʃar ʔˈalf wu xumsumˈijja ɡinˈeːh"),
            ("ابعت على 3 أرقام", "ʔˈibʕat ʕˈala tˈalat ʔarʔˈaːm"),
            ("بنسخنه على 180 درجة", "binsaxxˈanu ʕˈala mˈijja wu tamanˈiːn dˈaraɡa"),
            ("2008 2008 2008 2008", "ʔalfˈeːn wu tamˈanja ʔalfˈeːn wu tamˈanja ʔalfˈeːn wu tamˈanja "
                                    "ʔalfˈeːn wu tamˈanja"),
        ])

    def test_fixed_abbreviations(self):
        self.check([
            ("ص.ب 123", "sondˈuːʔ barˈiːd mˈijja wu talˈaːta wu ʕiʃrˈiːn"),
            ("500 ق.م", "xumsumˈijja ʔˈabl ilmilˈaːd"),
            ("ج.م.ع", "ɡumhurˈijjit mˈɑsr ilʕarabˈijja"),
        ])


# ── Latin script and symbols (round 3) ──────────────────────────────────────
class TestLatinReadings(PinCase):
    def test_number_with_a_latin_unit(self):
        self.check([
            ("100MB", "mˈijja mˈiɡa"), ("5GB", "xˈamsa ɡˈiɡa"), ("500ml", "xumsumˈijja mˈilli"),
            ("500g", "xumsumˈijja ɡrˈaːm"), ("عندي 4g", "ʕˈandi fˈoːr ʒˈiː"),
            ("120km/h", "mˈijja wu ʕiʃrˈiːn kˈiːlo fˈi ssˈaːʕa"),
            ("25°C", "xˈamsa wu ʕiʃrˈiːn dˈaraɡa"),
        ])

    def test_thousands_millions_and_times(self):
        self.check([
            ("10k متابع", "ʕˈaʃar talˈaːf mutˈaːbeʕ"), ("100K", "mˈit ʔˈalf"),
            ("1.5K", "ʔˈalf wu xumsumˈijja"), ("5M", "xˈamas malajˈiːn"), ("4K", "fˈoːr kˈeː"),
            ("5 x 3", "xˈamsa fˈi talˈaːta"), ("3×4 متر", "talˈaːta fˈi ʔarbˈaʕa mˈitr"),
        ])

    def test_titles_versus_currencies(self):
        self.check([
            ("Dr. Ahmed", "duktˈoːr ʔˈaħmad"), ("Mr. Bean", "mˈistar bˈiːn"),
            ("الأهلي vs الزمالك", "ʔilʔˈahli dˈedd izzamˈaːlik"),
            ("SAR 500", "xumsumˈiːt rijˈaːl"), ("100 AED", "mˈit dˈirham"),
            ("COVID-19", "kˈoːfid tisaʕtˈaːʃar"),
        ])

    def test_stretched_latin_words(self):
        self.check([
            ("noooo", "nˈoː"), ("looool", "lˈol"), ("yesss", "jˈes"), ("gooood", "ɡˈud"),
            ("OKKK", "ʔˈokeː"), ("WWW", "dablˈiju dablˈiju dablˈiju"),
        ])

    def test_fallback_mapper(self):
        # a final c / g is hard (blog, music); a word with no vowel is in the table or spelled
        self.check([("blog", "blˈoɡ"), ("music", "mˈusik"), ("cute", "kjˈuːt"), ("Swvl", "swˈiːfil")])

    def test_emoticons_are_not_letters(self):
        self.check([
            ("هموت من الضحك :D", "hamˈuːt mˈin iddˈeħk"), ("بحبك <3", "baħˈebbak"),
            ("-_- ماشي", "mˈaːʃi"), ("ok :P", "ʔˈokeː"), ("xD", ""), ("T_T", ""),
        ])


# ── laughter and elongation (round 3) ───────────────────────────────────────
class TestLaughterAndElongation(PinCase):
    def test_laughter_is_read(self):
        self.check([
            ("هههههه", "hˈahaha"), ("ههه", "hˈaha"), ("هاها ماشي", "hˈaha mˈaːʃi"),
            ("والله ههههه", "wˈalla hˈahaha"), ("خخخخخ", ""),
            # its own clause: no construct state, no article elision across it
            ("واضح إنك تخنت شوية ههه", "wˈɑːdeħ ʔˈinnak tixˈint ʃwˈajja hˈaha"),
            ("ههه الواد ده", "hˈaha ʔilwˈaːd dˈa"),
        ])

    def test_stretched_letters(self):
        self.check([
            ("بجددددد", "biɡˈadd"), ("تماممممم", "tamˈaːm"), ("نعمممم", "nˈaʕam"),
            ("ممكككن", "mˈumkin"), ("جمممميل", "ɡamˈiːl"),
            # kept doubled: ل, ن (a stem nn + ني), a word-initial run, a two-letter interjection
            ("اللللي", "ʔˈilli"), ("مجننني", "miɡannˈinni"), ("مممممكن", "mˈumkin"), ("هممم", "hˈamm"),
        ])


# ── spelling variants (round 3) ─────────────────────────────────────────────
class TestSpellingVariants(PinCase):
    def test_hamza_less_function_words(self):
        # espeak reads ال + one letter as the letter's name (الى ʔilʔalif mɑʔsˤuːrɑ)
        self.check([
            ("روحت الى البيت", "rˈoħt ʔˈila lbˈeːt"), ("مفيش الا هو", "mafˈiːʃ ʔˈilla hˈuwwa"),
            ("الان خلاص", "ʔilʔˈaːn xɑlˈɑːs"), ("لانه تعبان", "laʔˈinnu taʕbˈaːn"),
            ("الارض", "ʔilʔˈɑrd"), ("اغنية", "ʔuɣnˈija"), ("الة", "ʔˈaːla"),
        ])

    def test_final_alef_maqsura_for_ya(self):
        self.check([("ماشى يا عم", "mˈaːʃi jˈa ʕˈamm"), ("عندى مشكلة", "ʕˈandi muʃkˈila")])

    def test_words_of_their_own_are_kept(self):
        # a name, a 2fs imperative, an imperative, the preposition beside the name
        self.check([("يا منى", "jˈa mˈuna"), ("تعالي هنا", "taʕˈaːli hˈina"),
                    ("اشرب الشاي", "ʔˈiʃrab iʃʃˈaːj"), ("علي جه", "ʕˈali ɡˈeh"),
                    ("على فكرة", "ʕˈala fˈikra")])

    def test_never_spelled_out(self):
        # an unknown ال + letter is re-read with the hamza it lost, not as a letter name
        for t in ("فالى", "بالة", "الالة", "والا"):
            with self.subTest(t=t):
                self.assertNotRegex(g2p()(t), "alif|mɑʔsˤ|mɑrbˈuːt")
