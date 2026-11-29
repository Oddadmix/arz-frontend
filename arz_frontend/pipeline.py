"""End-to-end pipeline: Egyptian Arabic text -> TTS phonemes.

No diacritizer: the ``arz`` voice predicts Egyptian vowels itself. The voice
was designed to feed a post-processing layer (tts7/arz_g2p.py); this is that
layer, ported and extended:

    raw text
      │  normalize.analyse   numbers, times, dates, Latin, abbreviations,
      │                      symbols, elongation, particles -> clauses of units
      ▼
    units ──► display text
      │  phonemize_words     espeak-ng -v arz, one record per word (cached)
      ▼
    raw IPA per word
      │  postprocess.prepare_word   markup, ˤ, Cː->CC, glide, ɑɑ
      │  gender.apply               -ak/-ik, -t/-ti/-it, ʔinta/ʔinti from context
      │  postprocess.finish_word    one long vowel, VːCC, CCC, initial ʔ, ʔʔ
      │  sandhi                     ة construct -it, article elision, (CC#C)
      │  postprocess.cairene_stress
      ▼
    phonemes  (strict: only TTS tokens -- validate_tts_tokens -- or an exception)
"""

import re
from functools import lru_cache

from . import gender, sandhi
from .clean import clean_phonemes
from .normalize import analyse, latin_mode, normalize_text
from .phonemize import phonemize_words, resolve_espeak, verify_arz_voice
from .postprocess import cairene_stress, finish_word, prepare_word, strip_markup
from .vocab import (EXTRA_SYMBOLS, KNOWN_VOCAB, TTS_CHARS, TTS_TOKENS,
                    validate_tts_tokens, validate_vocab)

__all__ = [
    "EgyptianG2P",
    "text_to_phonemes",
    "normalize_text",
    "clean_phonemes",
    "validate_vocab",
    "validate_tts_tokens",
    "EXTRA_SYMBOLS",
    "KNOWN_VOCAB",
    "TTS_TOKENS",
]

# a final haraka on the suffix ك / ت is a gender cue that espeak mangles
# (بحبكِ bˈaħbki, كتبتِ katbˈati): it is read by the gender pass and
# stripped from what espeak sees
_SUFFIX_HARAKA = re.compile("(?<=[كت])[َِ]$")
_ARTICLE_HAMZA = re.compile("^(?:و|ف|ب|ك)?(?:ال|لل)[أإآ]")
_ARTICLE_VOWEL = re.compile(r"^(ʔ?il|(?:wi|fi|fa|bi|ka|li)l)(?=[aeiouɑ])")
_FINAL_YA = re.compile("ي[\u064B-\u0652]*$")
# what the arz voice emits for Arabic letters (0 other symbols in 61k corpus
# phrases); anything else is a fallback reading
_ESPEAK_ARZ_CHARS = TTS_CHARS | {"ː", "ˤ", "."}
_LANG_MARK = re.compile(r"\((?:[a-z-]{2,8})\)")
_VERBATIM = "\uE0FD"        # legacy latin="espeak": an English word, kept as espeak wrote it


class EgyptianG2P:
    """Text -> IPA phonemes for Cairene Egyptian Arabic.

    Args:
        espeak_root: fork build directory; falls back to ``ARZ_ESPEAK_ROOT``,
            then the baked-in default. Verified to contain the ``arz`` voice.
        keep_latin: legacy switch. ``None`` (default) transliterates Latin
            words into Egyptian phones; ``False`` drops them; ``True`` leaves
            them to espeak's English voice (outside the TTS inventory, so it
            turns ``strict`` off).
        latin: ``"translit"`` / ``"drop"`` / ``"espeak"``; overrides keep_latin.
        addressee: ``"auto"`` (default: the sentence's cues, masculine when
            there is none), ``"m"`` or ``"f"`` (a document-level setting).
        elision: article elision after a vowel-final word: ``"host"``
            (default; the article consonant stays on its word, fi lbeːt),
            ``"previous"`` (fil beːt) or ``"off"``.
        construct: ة construct state -it before a definite noun / name.
        epenthesis: cross-word CC#C epenthesis (كل حاجة kulli ħaːɡa); off by
            default -- the speaker does it ~6% of the time.
        strict: raise unless the output is TTS tokens only (default: on,
            except with ``latin="espeak"``).
    """

    def __init__(self, espeak_root: str | None = None, keep_latin: bool | None = None, *,
                 latin: str | None = None, addressee: str = "auto", elision: str = "host",
                 construct: bool = True, epenthesis: bool = False, strict: bool | None = None):
        self.espeak_root, _ = resolve_espeak(espeak_root)
        verify_arz_voice(self.espeak_root)
        self.latin = latin_mode(keep_latin, latin)
        self.keep_latin = self.latin == "espeak"
        if addressee not in ("auto", "m", "f"):
            raise ValueError(f"addressee must be auto, m or f, not {addressee!r}")
        if elision not in ("host", "previous", "off"):
            raise ValueError(f"elision must be host, previous or off, not {elision!r}")
        self.addressee = addressee
        self.elision = elision
        self.construct = construct
        self.epenthesis = epenthesis
        self.strict = (self.latin != "espeak") if strict is None else strict
        self.latin_dropped = 0
        self.latin_transliterated = 0
        self.unknown_dropped = 0
        self._cache = {}

    # ── espeak, one record per word, cached ─────────────────────────────────
    def _raw(self, texts):
        if len(self._cache) > 1_000_000:
            self._cache.clear()
        todo = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if todo:
            for t, ph in zip(todo, phonemize_words(todo, espeak_root=self.espeak_root)):
                self._cache[t] = ph
        return [self._cache[t] for t in texts]

    def _words_of(self, raw):
        """One espeak line -> (prepared IPA words, indices espeak left unstressed)."""
        out, unstressed = [], set()
        for w in raw.split():
            if self.latin == "espeak" and _LANG_MARK.search(raw):
                # legacy code-switching: espeak's English phonemes verbatim
                out.append(_VERBATIM + _LANG_MARK.sub("", w).replace("ˤ", ""))
                continue
            p = prepare_word(w)
            if not p:
                continue
            if set(strip_markup(w)) - _ESPEAK_ARZ_CHARS or not set(p) <= TTS_CHARS:
                # espeak's fallback for an unknown character ("lˈetə" + its
                # hex code) or a voice switch: never let it through
                self.unknown_dropped += 1
                continue
            if not ("ˈ" in w or "ˌ" in w):
                # rare (the "wi" of espeak's number readings): stays unstressed
                unstressed.add(len(out))
            out.append(p)
        return out, unstressed

    def _finish(self, analysis, raw_text, addressee):
        clauses = analysis.clauses
        for units in clauses:
            for u in units:
                if u.fixed:
                    u.ipa = [prepare_word(w) for w in u.ipa if w]
                    u.unstressed = {i for i, w in enumerate(u.ipa) if u.numeric and w == "wi"}
                else:
                    u.ipa, u.unstressed = self._words_of(u.raw)
                # final ي is -i even after an emphatic, where espeak writes
                # its backed allophone e (فاضي fɑːde -> fɑːdi)
                if not u.fixed and len(u.ipa) == 1 and _FINAL_YA.search(u.text):
                    u.ipa[0] = re.sub(r"e$", "i", u.ipa[0])
                # the article before a hamza-initial host keeps the host's
                # glottal: الأول ʔilʔawwil (espeak: ilawwil)
                if not u.fixed and len(u.ipa) == 1 and _ARTICLE_HAMZA.match(u.text):
                    u.ipa[0] = _ARTICLE_VOWEL.sub(r"\1ʔ", u.ipa[0], count=1)
        addr = addressee or self.addressee
        if addr == "auto":
            addr = gender.detect_addressee(raw_text) or "m"
        gender.apply(clauses, addr)
        out = []
        for units in clauses:
            for u in units:
                u.ipa = [w if w.startswith(_VERBATIM) else finish_word(w, repair_clusters=not u.hand)
                         for w in u.ipa]
            units = [u for u in units if u.ipa]
            if self.construct:
                sandhi.construct_state(units)
            if self.elision != "off":
                sandhi.elide_article(units, self.elision)
            if self.epenthesis:
                sandhi.epenthesis(units)
            for u in units:
                for i, w in enumerate(u.ipa):
                    if not w:
                        continue
                    if w.startswith(_VERBATIM):
                        out.append(w[1:])
                    elif i in u.unstressed:
                        out.append(w)
                    else:
                        out.append(w if "ˈ" in w else cairene_stress(w))
        ph = " ".join(out)
        if self.strict:
            validate_tts_tokens(ph, raw_text)
        else:
            validate_vocab(ph, raw_text)
        return ph

    def process(self, raw_text: str, addressee: str | None = None) -> tuple:
        """Full pipeline for one text. Returns (display_text, phonemes)."""
        return self.process_batch([raw_text], addressee=addressee)[0]

    def process_batch(self, raw_texts: list, addressee: str | None = None) -> list:
        """Full pipeline for many texts (one batched espeak call for all the
        words not seen before). ``addressee`` overrides the instance setting
        for this call: ``"auto"``, ``"m"`` or ``"f"``."""
        if addressee not in (None, "auto", "m", "f"):
            raise ValueError(f"addressee must be auto, m or f, not {addressee!r}")
        raw_texts = list(raw_texts)
        analyses = [analyse(raw or "", self.latin) for raw in raw_texts]
        keys = []
        for a in analyses:
            self.latin_dropped += a.stats["latin_dropped"]
            self.latin_transliterated += a.stats["latin_transliterated"]
            for units in a.clauses:
                for u in units:
                    if not u.fixed:
                        u.raw = _SUFFIX_HARAKA.sub("", u.text)
                        keys.append(u.raw)
        raws = iter(self._raw(keys))
        for a in analyses:
            for units in a.clauses:
                for u in units:
                    if not u.fixed:
                        u.raw = next(raws)
        return [(a.display, self._finish(a, raw or "", addressee))
                for a, raw in zip(analyses, raw_texts)]

    def __call__(self, raw_text: str, addressee: str | None = None) -> str:
        """Convenience: return just the phonemes."""
        return self.process(raw_text, addressee=addressee)[1]

    def summary(self) -> str:
        return (
            f"Latin: {self.latin} (transliterated {self.latin_transliterated:,}, "
            f"dropped {self.latin_dropped:,}) | unknown espeak words dropped: "
            f"{self.unknown_dropped:,} | addressee: {self.addressee} | "
            f"diacritizer: off (arz voice predicts vowels) | espeak_root: {self.espeak_root}"
        )


@lru_cache(maxsize=4)
def _default_g2p(espeak_root, keep_latin):
    return EgyptianG2P(espeak_root=espeak_root, keep_latin=keep_latin)


def text_to_phonemes(text: str, keep_latin: bool | None = None, espeak_root: str | None = None) -> str:
    """Convenience: normalize -> phonemize -> post-process for one text."""
    return _default_g2p(espeak_root, keep_latin)(text)
