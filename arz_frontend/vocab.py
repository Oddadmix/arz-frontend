"""Vocabulary for the Egyptian Arabic TTS front-end.

The known symbol set is Kokoro's 178-token table as shipped in
``oddadmix/Nabra-82M-v0.1`` ``config.json`` (114 populated symbols; the rest
are unused gap indices), PLUS the two free slots Nabra claimed:

    EXTRA_SYMBOLS = {"\u0295": 7, "\u0127": 8}   # \u0295 (u+0295), \u0127 (u+0127)

``validate_vocab`` fails LOUD on any other symbol: a phoneme outside this set
has no embedding in the model, so silently passing it through would corrupt
training. The one deliberate exception is the pharyngealization mark ``\u02e4``,
which the cleaner strips before validation (see ``clean.py``).
"""

KOKORO_BASE_SYMBOLS = frozenset({
    ' ', '!', '"', '(', ')', ',', '.', ':',
    ';', '?', 'A', 'I', 'O', 'Q', 'S', 'T',
    'W', 'Y', 'a', 'b', 'c', 'd', 'e', 'f',
    'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o',
    'p', 'q', 'r', 's', 't', 'u', 'v', 'w',
    'x', 'y', 'z', 'æ', 'ç', 'ð', 'ø', 'ŋ',
    'œ', 'ɐ', 'ɑ', 'ɒ', 'ɔ', 'ɕ', 'ɖ', 'ə',
    'ɚ', 'ɛ', 'ɜ', 'ɟ', 'ɡ', 'ɣ', 'ɤ', 'ɥ',
    'ɨ', 'ɪ', 'ɯ', 'ɰ', 'ɲ', 'ɳ', 'ɴ', 'ɸ',
    'ɹ', 'ɻ', 'ɽ', 'ɾ', 'ʁ', 'ʂ', 'ʃ', 'ʈ',
    'ʊ', 'ʋ', 'ʌ', 'ʎ', 'ʒ', 'ʔ', 'ʝ', 'ʣ',
    'ʤ', 'ʥ', 'ʦ', 'ʧ', 'ʨ', 'ʰ', 'ʲ', 'ˈ',
    'ˌ', 'ː', '̃', 'β', 'θ', 'χ', 'ᵊ', 'ᵝ',
    'ᵻ', '—', '“', '”', '…', '→', '↓', '↗',
    '↘', 'ꭧ',
})

# ── Out-of-vocab phonemes KEPT via free Kokoro embedding slots ────────────────
# Indices 7 & 8 are confirmed free in Kokoro-82M config.json (Nabra's slots).
# The Egyptian model reuses them unchanged: zero new slots needed.
EXTRA_SYMBOLS = {
    "\u0295": 7,  # \u0295 voiced pharyngeal fricative (distinct from \u0621/\u0294)
    "\u0127": 8,  # \u0127 voiceless pharyngeal fricative (distinct from \u0647/h)
}

KNOWN_VOCAB = frozenset(KOKORO_BASE_SYMBOLS) | frozenset(EXTRA_SYMBOLS)


def validate_vocab(text: str, source: str = "") -> None:
    """Raise ValueError if any character of *text* is outside KNOWN_VOCAB.

    *source* is a short excerpt of the input text, included in the error to
    make the offending row findable in a 135k-row corpus.
    """
    bad = sorted(set(text) - KNOWN_VOCAB)
    if bad:
        excerpt = (source[:80] + "…") if len(source) > 80 else source
        raise ValueError(
            f"symbols outside Kokoro vocab {bad!r} in phonemes {text!r} "
            f"(from input {excerpt!r})"
        )


# ── Strict TTS token set (tiny_voca ``text.py``) ──────────────────────────────
# The Egyptian TTS has 25 consonants and 12 vowels (6 qualities x short/long),
# plus the stress marks, which ride on the next vowel as a feature. Kokoro's
# 178-symbol table above is far wider: an English ``ɪ ə ʊ ɹ ŋ θ`` passes
# ``validate_vocab`` but is ``<unk>`` to the TTS. ``validate_tts_tokens`` is
# the gate the pipeline enforces.
TTS_CONSONANTS = (
    "b", "t", "d", "k", "ɡ", "q", "ʔ", "f", "v", "p", "s", "z", "ʃ", "ʒ",
    "x", "ɣ", "ħ", "ʕ", "h", "m", "n", "l", "r", "w", "j",
)
TTS_VOWELS = ("a", "aː", "i", "iː", "u", "uː", "e", "eː", "o", "oː", "ɑ", "ɑː")
TTS_STRESS = ("ˈ", "ˌ")
TTS_TOKENS = frozenset(TTS_CONSONANTS + TTS_VOWELS + TTS_STRESS)
_TTS_VOWEL_CHARS = frozenset("aiueoɑ")
_TTS_CONSONANT_CHARS = frozenset(TTS_CONSONANTS)
TTS_CHARS = frozenset("".join(TTS_TOKENS)) | {" "}


def tts_tokens(ipa: str) -> list:
    """Split *ipa* into TTS tokens (``ː`` joins its vowel; space is a word
    boundary and is not returned). Raises ValueError on anything else.

    Only the canonical spelling is accepted: a long vowel is ``Vː`` and a
    geminate is ``CC`` (the front end never emits ``Cː``), and a stress mark
    must be followed by a vowel of the same word.
    """
    out = []
    for word in ipa.split(" "):
        if not word:
            continue
        i, n = 0, len(word)
        while i < n:
            ch = word[i]
            if ch in TTS_STRESS:
                if i + 1 >= n or word[i + 1] not in _TTS_VOWEL_CHARS:
                    raise ValueError(f"stress mark not before a vowel in {word!r}")
                out.append(ch)
                i += 1
            elif ch in _TTS_VOWEL_CHARS:
                if i + 1 < n and word[i + 1] == "ː":
                    out.append(ch + "ː")
                    i += 2
                else:
                    out.append(ch)
                    i += 1
            elif ch in _TTS_CONSONANT_CHARS:
                if i + 1 < n and word[i + 1] == "ː":
                    raise ValueError(f"length mark after a consonant in {word!r}")
                out.append(ch)
                i += 1
            else:
                raise ValueError(f"symbol {ch!r} is not a TTS token (in {word!r})")
    return out


def validate_tts_tokens(text: str, source: str = "") -> None:
    """Raise ValueError unless *text* is made only of TTS tokens and spaces."""
    try:
        tts_tokens(text)
    except ValueError as e:
        excerpt = (source[:80] + "…") if len(source) > 80 else source
        raise ValueError(f"{e} -- phonemes {text!r} (from input {excerpt!r})") from None
    if "  " in text or text != text.strip():
        raise ValueError(f"irregular spacing in phonemes {text!r}")
