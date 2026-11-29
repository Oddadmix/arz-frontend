"""Word-level IPA post-processing: espeak ``arz`` output -> Cairene surface form.

The espeak ``arz`` voice was designed to feed a post-processing layer
(``tts7/arz_g2p.py``; see ``tools-arz/README.md`` in the espeak fork: "syllable
dots, geminate Cː→CC, one long vowel per word, CCC repair, article elision,
initial ʔ, stress re-placement"). This module is the word-level half of that
layer, ported and extended; the cross-word half is :mod:`arz_frontend.sandhi`.

Every function takes and returns ONE word's IPA (no spaces). The order is
fixed by :func:`prepare_word` (before any rewrite that needs the text) and
:func:`finish_word` (after it); :func:`cairene_stress` runs last, on the final
string, because every earlier step can move syllables.

  prepare_word
    1. espeak markup out: ``(en)`` ``(arz)``, ``ˤ``, ``̪``, brackets, syllable
       dots, espeak's own ``ˈ ˌ`` (re-placed from scratch at the end)
    2. ``Cː -> CC``                     one spelling of a geminate
    3. stray non-Egyptian symbols mapped onto the TTS inventory (ə -> a ...)
    4. proclitic + vowel keeps a glottal  wiaːh -> wiʔaːh
    5. glide                            C i V -> C j V   (tilifizjunaːt)
    6. doubled vowels                   ɑɑ -> ɑː, aːa -> aː
  finish_word
    7. one long vowel per word          the last one stays (ħagaːt, ʕarfiːn)
    8. VːCC -> VCC                      bitaːʕhum -> bitaʕhum, maːdda -> madda;
                                        word-final VːCC (geminate) -> VːC
    9. CCC repair                       ʔultʃ -> ʔultiʃ, nafskum -> nafsukum
   10. initial ʔ                        every vowel-initial word: ˈana -> ʔana
   11. no ʔʔ after a proclitic          biʔʔamrak -> biʔamrak
  cairene_stress
   12. stress re-placed (Watson's Cairene rule, as espeak's stressRule 16)
"""

import re

V = "aeiouɑ"                      # vowel qualities of the TTS inventory
_VSET = frozenset(V)
_MARKS = frozenset("ˈˌːˤ")

# ── 1-3: markup and inventory ───────────────────────────────────────────────
_LANG_MARK = re.compile(r"\((?:en|arz|[a-z-]{2,8})\)")
_STRIP = str.maketrans({c: None for c in "ˤ̪()[]{}.ˈˌ˞̃ʰʲʷ"})
# Symbols the TTS has no token for, mapped onto its nearest phone. espeak's
# arz voice does not emit any of these for Arabic letters (0 in 61k cached
# phrases), but an English fallback or a letter-name would.
_STRAY = {
    "aɪ": "aj", "eɪ": "eː", "oʊ": "oː", "əʊ": "oː", "aʊ": "aw", "ɔɪ": "oj", "ɪə": "ija",
    "ə": "a", "ɐ": "a", "æ": "a", "ʌ": "a", "ɜ": "e", "ɛ": "e", "ɪ": "i",
    "ɨ": "i", "ʊ": "u", "ɔ": "o", "ɒ": "o", "ø": "e", "œ": "e", "y": "i",
    "ɚ": "ar", "ᵻ": "i", "ᵊ": "", "θ": "s", "ð": "z", "ŋ": "nɡ", "ɹ": "r",
    "ɾ": "r", "ɻ": "r", "ʁ": "ɣ", "χ": "x", "ɫ": "l", "ʤ": "dʒ", "ʧ": "tʃ",
    "ç": "ʃ", "c": "k", "g": "ɡ", "ɟ": "ɡ", "ʝ": "j", "ɲ": "nj", "ʎ": "lj",
    "ɕ": "ʃ", "ʂ": "ʃ", "ʐ": "ʒ", "ɖ": "d", "ʈ": "t", "β": "b", "ɸ": "f",
    "ʋ": "w", "ɥ": "w", "ɰ": "w", "ʦ": "ts", "ʣ": "dz", "ʨ": "tʃ", "ʥ": "dʒ",
    "ɯ": "u", "ɤ": "o", "ʡ": "ʔ", "ɦ": "h", "ɧ": "ʃ", "ɱ": "m", "ɴ": "n",
    "ɳ": "n", "ɽ": "r", "ʀ": "r", "ᵝ": "",
}
_STRAY_RE = re.compile("|".join(sorted(map(re.escape, _STRAY), key=len, reverse=True)))
_GEMINATE = re.compile(r"([^" + V + r"ː])ː")
_TRIPLE = re.compile(r"([^" + V + r"ː])\1\1+")

# ── 4-6 ─────────────────────────────────────────────────────────────────────
# a proclitic CV before a vowel-initial host: espeak sometimes drops the
# host's glottal (وآه wiaːh); the glide rule below would then make it wjaːh.
_PROCLITIC_HIATUS = re.compile(r"^([wblf]i|wu)(?=[" + V + r"])")
# An unstressed i between a consonant and another vowel is a glide in Cairene:
# تليفزيونات tilifizjunaːt, ثانية saːnja. espeak reads the و / ي of a loanword
# as a full vowel, leaving two vowels in a row -- a sequence the model has no
# example of. A word-initial i is left alone (the lookbehind needs a consonant).
_GLIDE = re.compile(r"(?<=[^" + V + r"ːj])iː?(?=[" + V + r"])")
_DOUBLE_VOWEL = re.compile(r"([" + V + r"])ː?\1ː?")
_BACK_PAIR = re.compile(r"(?:ɑː?aː?|aː?ɑː?)")

# ── 7-11 ────────────────────────────────────────────────────────────────────
_LONG = re.compile(r"([" + V + r"])ː")
_INITIAL_VOWEL = re.compile(r"^(?=[" + V + r"])")
_PROCLITIC_GLOTTAL = re.compile(r"^((?:li|wi|wu|bi|fi|ha|ʕa|ka)ʔ)ʔ")


def strip_markup(ph: str) -> str:
    """Step 1 on a whole espeak line (may contain spaces)."""
    return _LANG_MARK.sub("", ph).translate(_STRIP)


def prepare_word(w: str) -> str:
    """Steps 1-6: one espeak word -> a canonical, inventory-only word."""
    w = strip_markup(w)
    w = _GEMINATE.sub(r"\1\1", w)
    w = _STRAY_RE.sub(lambda m: _STRAY[m.group()], w)
    w = _GEMINATE.sub(r"\1\1", w)          # a mapped symbol may precede ː
    w = w.replace("ːː", "ː")
    w = _TRIPLE.sub(r"\1\1", w)            # عبدالله ʕabdaːlllaːh
    w = _PROCLITIC_HIATUS.sub(r"\1ʔ", w)
    w = _GLIDE.sub("j", w)
    w = _BACK_PAIR.sub("ɑː", w)
    w = _DOUBLE_VOWEL.sub(r"\1ː", w)
    return w


def one_long_vowel(w: str) -> str:
    """Step 7: keep only the last long vowel of a word; shorten the others.

    Cairene keeps one long vowel per word, the stressed one (حاجات ħagaːt,
    عارفين ʕarfiːn, مافيش mafiːʃ). espeak's rules do this inside a word, but a
    dictionary stem plus a stripped suffix (عارف + ين) is glued together after
    the rules ran, so the stem keeps its length.
    """
    longs = list(_LONG.finditer(w))
    if len(longs) < 2:
        return w
    out, last = [], 0
    for m in longs[:-1]:
        out.append(w[last:m.start(1) + 1])
        last = m.end()
    out.append(w[last:])
    return "".join(out)


def _is_cons(ch: str) -> bool:
    return ch not in _VSET and ch not in _MARKS


_DATIVE_AFTER = re.compile(r"^l(?:na|hum|ha|kum|ak|ik)$")


def shorten_vcc(w: str) -> str:
    """Step 8: a long vowel before two consonants shortens (بتاعهم bitaʕhum,
    مكانها makanha, مادة madda, ساعتين saʕteːn) -- not the mid eː / oː, which
    Cairene keeps in the closed syllable (كيسها keːsha, زوقها zoːʔha). Word-finally a long vowel
    before a geminate keeps its length and the geminate goes (خاص xɑːs)."""
    out = []
    i, n = 0, len(w)
    while i < n:
        ch = w[i]
        if ch in _VSET and i + 1 < n and w[i + 1] == "ː":
            rest = w[i + 2:]
            j = 0
            cons = []
            while j < len(rest) and _is_cons(rest[j]):
                cons.append(rest[j])
                j += 1
            if len(cons) >= 2:
                if j == len(rest) and len(cons) == 2 and cons[0] == cons[1]:
                    out.append(ch + "ː" + cons[0])
                    i = n
                    continue
                if ch in "eo" and cons[0] != cons[1] or _DATIVE_AFTER.match(rest):
                    out.append(ch + "ː")          # كيسها keːsha, زوقها zoːʔha: eː/oː stay;
                    i += 2                        # قالولنا ʔaluːlna: the stressed Vː + dative
                    continue
                out.append(ch)
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def break_ccc(w: str) -> str:
    """Step 9: no CCC inside a word. Cairene breaks a stem-final cluster
    before a consonant-initial suffix with an epenthetic vowel -- u before
    -hum/-kum (شكلهم ʃakluhum, نفسكم nafsukum), i otherwise (قلتش ʔultiʃ,
    ابننا ibnina). espeak's suffix strip glues stem and suffix together after
    the rules ran, so the cluster only exists here."""
    run = []
    for k, ch in enumerate(w):
        if ch in _MARKS:
            continue
        if ch in _VSET:
            run = []
            continue
        run.append(k)
        if len(run) == 3:
            rest = w[run[2]:]
            # the repair vowel before a clitic: u before -hu/-hum/-kum
            # (makatabtuhuːʃ, nafsukum), a before -ha (katabtaha), else i
            v = "u" if rest.startswith(("hu", "kum")) else "a" if rest.startswith("ha") else "i"
            return break_ccc(w[:run[2]] + v + w[run[2]:])
    return w


def initial_glottal(w: str) -> str:
    """Step 10: every vowel-initial word carries a glottal onset in Cairene,
    whether espeak wrote it (ʔizzaːj, ʔilbeːt) or not (ˈana, ilˈawwil). One
    convention for the model: write it (أكتر ʔaktar like أكبر ʔakbar)."""
    return _INITIAL_VOWEL.sub("ʔ", w)


def proclitic_glottal(w: str) -> str:
    """Step 11: ب/ل/و/ف before a hamza-initial host: the clitic keeps its
    glottal (biʔamrak) but espeak also writes the host's (biʔʔamrak)."""
    return _PROCLITIC_GLOTTAL.sub(r"\1", w)


def finish_word(w: str, repair_clusters: bool = True) -> str:
    """Steps 7-11. ``repair_clusters=False`` for hand-written IPA (loanwords),
    whose clusters are intended (ʔinstaɡraːm)."""
    w = one_long_vowel(w)
    w = shorten_vcc(w)
    if repair_clusters:
        w = break_ccc(w)
    w = initial_glottal(w)
    w = proclitic_glottal(w)
    return w


def shorten_unstressed(w: str) -> str:
    """A long vowel outside the stressed syllable is short in Cairene: on a
    stressed word (ˈ placed), shorten every other Vː (شافتها ʃaːfitha ->
    ʃafitha once the stress is on -fit-)."""
    out, stressed = [], False
    i = 0
    while i < len(w):
        ch = w[i]
        if ch == "ˈ":
            stressed = True
        elif ch in _VSET:
            if i + 1 < len(w) and w[i + 1] == "ː":
                out.append(ch + ("ː" if stressed else ""))
                stressed = False
                i += 2
                continue
            stressed = False
        out.append(ch)
        i += 1
    return "".join(out)


# ── 12: stress ──────────────────────────────────────────────────────────────
_SYL_VOWEL = re.compile(r"[" + V + r"]ː?")


def cairene_stress(word: str) -> str:
    """Place one primary stress by the Cairene rule (same as espeak's
    stressRule 16): a superheavy final syllable (CVːC, CVCC) takes it; else a
    heavy penult; else penult or antepenult, whichever has an even number of
    syllables between it and the closest preceding heavy syllable (madRAsa,
    KAtabit, kataBItu, ʕagaBItak). Existing marks are dropped first."""
    w = word.replace("ˈ", "").replace("ˌ", "")
    nuclei = list(_SYL_VOWEL.finditer(w))
    n = len(nuclei)
    if n == 0:
        return w

    def cons_after(i):
        end = nuclei[i + 1].start() if i + 1 < n else len(w)
        return sum(1 for ch in w[nuclei[i].end():end] if ch not in _MARKS)

    def weight(i):
        wt = 1 if nuclei[i].group().endswith("ː") else 0
        c = cons_after(i)
        if c >= 2 or (c == 1 and i == n - 1):
            wt += 1
        return wt

    last = n - 1
    if n == 1:
        k = 0
    elif (nuclei[last].group().endswith("ː") and cons_after(last) >= 1) or cons_after(last) >= 2:
        k = last
    elif weight(last - 1) >= 1:
        k = last - 1
    else:
        ref = -1
        for i in range(last - 2, -1, -1):
            if weight(i) >= 1:
                ref = i
                break
        k = last - 1 if (last - 1 - ref - 1) % 2 == 0 else last - 2
    pos = nuclei[k].start()
    return w[:pos] + "ˈ" + w[pos:]
