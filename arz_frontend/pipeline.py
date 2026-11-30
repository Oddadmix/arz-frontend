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

import difflib
import re
from functools import lru_cache

from . import gender, homographs, lexicon, sandhi
from .clean import clean_phonemes
from .normalize import analyse, latin_mode, normalize_text
from .phonemize import phonemize_words, resolve_espeak, verify_arz_voice
from .postprocess import cairene_stress, finish_word, prepare_word, shorten_unstressed, strip_markup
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
_SUFFIX_HARAKA = re.compile("(?<=[كت])[َُِْ]$")
# espeak's article rule reads ال + one letter as "the letter X" (الى
# ʔilʔalif mɑʔsˤuːrɑ, الا ʔilˈalif, الة ʔiltaːʔ mɑrbuːtˤɑ): a word is never
# spelled, it is re-read with the hamza / final ي it lost
_LETTER_NAME_IPA = re.compile(r"(?:^|ʔ|l)ˈ?alif$|mɑʔsˤˈuːrɑ|mamdˈuːda|mɑrbˈuːtˤ?ɑ")
_BARE_ALEF = re.compile("^((?:و|ف|ب|ك|ل)?(?:ال|لل)?)ا")


def _respellings(word):
    """Spellings to try for a word espeak spelled out, most likely first."""
    out = []
    m = _BARE_ALEF.match(word)
    if m:
        out += [word[:m.end() - 1] + h + word[m.end():] for h in "آإأ"]
    if word.endswith("ى"):
        out.append(word[:-1] + "ي")
    if word.endswith("ة"):
        out += [x[:-1] + "ه" for x in [word] + out]
    return out


_ARTICLE_HAMZA = re.compile("^(?:و|ف|ب|ك)?(?:ال|لل)[أإآ]")
_ARTICLE_VOWEL = re.compile(r"^(ʔ?[ie]l|(?:w[iuo]|fi|fa|bi|ka|li)l)(?=[aeiouɑ])")
# after these a perfect-looking word is a noun (فيه قطع, من غير شغل)
_NOUN_BEFORE = frozenset("فيه فى في من على علي عن بعد قبل بدون غير زي مفيش مافيش ولا أي اي".split())
# a pronoun clitic ending the word: the stem's long vowel loses the stress
_CLITIC_END = re.compile("(?:ها|هم|كم|نا|ني|لي|له|لها|لك|لكم|لهم|لنا|تك|تي|ته|ية|يه|يات|يين)$")
# words after which a perfect + object cannot stand, only a possessed noun
_POSS_BEFORE = frozenset("""
في فى من على علي عن مع زي زى بعد قبل غير بدون لحد جنب ورا قدام تحت فوق جوه بين
يا وفي ومن وعلى ومع وزي بخصوص حسب
""".split())
_POSS_AFTER = frozenset("ده دي دا دول دى فين".split())
_FINAL_YA = re.compile("ي[\u064B-\u0652]*$")
# what the arz voice emits for Arabic letters (0 other symbols in 61k corpus
# phrases); anything else is a fallback reading
_ESPEAK_ARZ_CHARS = TTS_CHARS | {"ː", "ˤ", "."}
_LANG_MARK = re.compile(r"\((?:[a-z-]{2,8})\)")
_VERBATIM = "\uE0FD"        # legacy latin="espeak": an English word, kept as espeak wrote it


# the MSA future سـ on an imperfect (سيتم, ستتوقف, سنعمل): espeak reads it as
# part of the stem (siːtam). It is sa- + the verb, read in the MSA register:
# the prefix vowel a (sajatimm, satatawaqqaf) and ق as q.
_FUTURE = re.compile("^س[يتنأ][\u0621-\u064A]{2,}$")
_MSA_HOSTS = frozenset("""
يتم تتم يكون تكون نكون أكون يقوم تقوم نقوم أقوم يصبح تصبح يعقد تعقد يبدأ تبدأ نبدأ يستمر
تستمر يصل تصل نصل يعلن تعلن نعلن يشارك تشارك يحصل تحصل يتوقف تتوقف يتمكن تتمكن نعمل يعمل
تعمل أعمل يرى ترى نرى أرى يعود تعود نعود أعود يتحدث تتحدث يتناول تتناول يتعين يجري تجري
يتابع تتابع نتابع يستقبل تستقبل يشهد تشهد يقدم تقدم نقدم يعرض تعرض يطلق تطلق يفتتح تفتتح
يواجه تواجه يلتقي تلتقي يزور تزور يبحث تبحث يناقش تناقش يتخذ تتخذ يتطلب يسمح تسمح يدخل تدخل
يرتفع ترتفع ينخفض تنخفض يتأثر تتأثر يحدد تحدد يضم تضم يغادر تغادر يصدر تصدر يتلقى تتلقى
""".split())


def _msa_future(w, lex):
    """True when w is the MSA future سـ + an imperfect (not ستات, سيارة)."""
    from .lexicon import P3MS, P23, P1S, PPL
    if not _FUTURE.match(w):
        return False
    host = w[1:]
    if host in _MSA_HOSTS:
        return True
    return lex is not None and bool(lex.tag(host) & (P3MS | P23 | P1S | PPL)) and not lex.tag(w) \
        and not lex.is_ambiguous(w)


def _future_ipa(text, host_ipa):
    """sa + the host in the MSA register (jitimm -> sajatimm)."""
    w = re.sub(r"^([jtn])[ie]", r"\1a", host_ipa, count=1)
    n_glottal = len(re.findall("ʔ+", w[1:]))
    if "ق" in text and not re.search("[أإآؤئء]", text[2:]) and text.count("ق") == n_glottal:
        w = w[:1] + w[1:].replace("ʔ", "q")
    return "sa" + w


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
        self.lex = lexicon.for_root(self.espeak_root)
        ws = lexicon.live_word_sets(self.espeak_root)
        if ws:
            gender.use_word_sets(*ws)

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

    def _prepare(self, analysis):
        """espeak output of every unit -> prepared IPA words (+ the word fixes)."""
        for units in analysis.clauses:
            for u in units:
                if u.fixed:
                    u.ipa = [prepare_word(w) for w in u.ipa if w]
                    u.unstressed = {i for i, w in enumerate(u.ipa) if u.numeric and w in ("wi", "wu")}
                else:
                    u.ipa, u.unstressed = self._words_of(u.raw)
                    if u.future and len(u.ipa) == 1:
                        u.ipa = [_future_ipa(gender._bare(u.text), u.ipa[0])]
                # final ي is -i even after an emphatic, where espeak writes
                # its backed allophone e (فاضي fɑːde -> fɑːdi)
                if not u.fixed and len(u.ipa) == 1 and _FINAL_YA.search(u.text):
                    u.ipa[0] = re.sub(r"e$", "i", u.ipa[0])
                # the article before a hamza-initial host keeps the host's
                # glottal: الأول ʔilʔawwil (espeak: ilawwil)
                if not u.fixed and len(u.ipa) == 1 and _ARTICLE_HAMZA.match(u.text):
                    u.ipa[0] = _ARTICLE_VOWEL.sub(r"\1ʔ", u.ipa[0], count=1)

    def _context(self, group, addressee):
        """Context gender over one sentence (a group of analyses): the plan,
        then the readings it asks for, from the voice's lexicon (one batched
        espeak call over the whole batch) or the shape rules."""
        lex = self.lex
        units, seq, ci = [], [], 0
        for a in group:
            for cl in a.clauses:
                for u in cl:
                    ok = not u.fixed and len(u.ipa) == 1
                    seq.append((gender._bare(u.text), u.text, u.ipa[0] if ok else None, ci))
                    units.append(u)
                ci += 1
        for senses in (gender.word_senses, homographs.senses):
            for k, new in senses(seq, lex).items():
                if new and new != seq[k][2]:
                    units[k].ipa = [new]
                    # a homograph read from its cues: no later form switch
                    units[k].sense = senses is homographs.senses
                    seq[k] = (seq[k][0], seq[k][1], new, seq[k][3])
        # مالك is maːlak "what's with you" (espeak: the name / owner maːlik),
        # except as the head of a construct (مالك الشقة)
        for k, (w, raw, ipa, c) in enumerate(seq):
            if ipa and w in ("مالك", "ومالك", "فمالك", "مالكش") and re.search(r"maːlik(ʃ?)$", ipa):
                nxt = seq[k + 1][0] if k + 1 < len(seq) and seq[k + 1][3] == c else ""
                if not nxt.startswith("ال"):
                    ipa = re.sub(r"maːlik(ʃ?)$", r"maːlak\1", ipa)
                    units[k].ipa = [ipa]
                    seq[k] = (w, raw, ipa, c)
        # verb + لي spelled like a 2fs (تقولي, قولي, تشيلي): in a sentence for a
        # masculine (or unmarked) addressee it is the masculine + dative 1s,
        # tiʔul-li (espeak reads the 2fs tiʔuːli). Single words keep espeak's.
        if addressee != "f" and len([x for x in seq if x[2]]) > 1:
            for k, (w, raw, ipa, c) in enumerate(seq):
                if ipa and gender.dative_li_host(w, lex) and re.search(r"[uiaɑ]ːli$", ipa):
                    units[k].li_host = w[:-1]
        # a perfect-looking word after فيه / a preposition is the noun (فيه قطع
        # في السلك ʔatʕ): its reading is the voice's for ال + the word, less
        # the article
        if lex is not None:
            for k, (w, raw, ipa, c) in enumerate(seq):
                if not ipa or k == 0 or seq[k - 1][3] != c or seq[k - 1][0] not in _NOUN_BEFORE \
                        or getattr(units[k], "sense", False):
                    continue
                kind = lex.default_kind(w) if lex.is_ambiguous(w) or w in lex.shadda_only else None
                if kind and kind[0] == "perf" and kind[1] == "3ms" and len(w) >= 3:
                    units[k].noun_of = "ال" + w
        targets = gender.plan(seq, addressee, lex)
        jobs = []
        # a possessed noun that the voice reads as a verb + object (صاحبتك
        # ṣaħbitak "your friend", not ṣaːħibtak "I befriended you"; هديتك,
        # لعبتك): after a preposition / يا, or before a demonstrative, فين or an
        # adjective, a verb cannot stand -- read the noun row
        if lex is not None:
            for k, (w, raw, ipa, c) in enumerate(seq):
                mn = ipa and self._possessed_noun(seq, k, addressee)
                if mn:
                    units[k].noun_poss = True
                    jobs.append({"u": units[k], "w": w, "t": gender.Target(), "k": False, "mn": mn,
                                 "host": None, "addr": addressee, "form": True, "cls": True,
                                 "k_done": True})
        for u, t, (w, raw, ipa, _) in zip(units, targets, seq):
            if ipa is None or getattr(u, "noun_poss", False):
                continue
            k_f = (addressee == "f" and not raw.endswith("كَ") and not gender.k_gender_written(w, lex)
                   or raw.endswith("كِ")) and gender.is_k_suffix(w)
            sense = getattr(u, "sense", False)     # (no form switch after a homograph cue)
            if t.form in ("formI", "passive") and lex is not None and not t.person and not sense:
                mn = lex.class_alternative(w, t.form)
                if mn:
                    jobs.append({"u": u, "w": w, "t": t, "k": k_f, "mn": mn, "host": None,
                                 "addr": addressee, "form": True, "k_done": False, "cls": True})
                    continue
            if t.form and t.form not in ("formI", "passive") and lex is not None and not t.person and not sense:
                persons = ("fs",) if addressee == "f" else ("ms",)
                if t.form == "perf":
                    rows = lex.form_rows(w)
                    mn = next((r for r, fl in rows if any(f.tense == "perf" and f.person == "3ms"
                                                          and not f.clitics for f in fl)), None)
                    tense = None
                else:
                    tense = "imp" if t.form == "imp" else "impf"
                    mn = lex.alternative_form(w, tense, persons if t.form == "imp" else ("1s",))
                    if mn is None and t.form == "imp" and w in lex.shadda_only:
                        mn = next((r for r, fl in lex.form_rows(w)
                                   if any(f.tense == "imp" and f.person in persons for f in fl)), None)
                if mn is None and t.form == "imp" and addressee == "f":
                    mn = lex.alternative_form(w, tense, ("ms",))
                    if mn is None and w in lex.shadda_only:
                        mn = next((r for r, fl in lex.form_rows(w)
                                   if any(f.tense == "imp" and f.person == "ms" for f in fl)), None)
                if mn:
                    jobs.append({"u": u, "w": w, "t": t, "k": k_f, "mn": mn, "host": None,
                                 "addr": addressee, "form": True,
                                 "k_done": bool(k_f and mn.endswith(("ki", "ik")))})
                    continue
            if t.person or k_f or t.inti:
                jobs.append({"u": u, "w": w, "t": t, "k": k_f, "mn": None, "host": None,
                             "addr": addressee})
        return jobs

    def _possessed_noun(self, seq, k, addressee):
        """The noun + possessive row of an ambiguous spelling whose voice
        reading is a perfect verb, when the context rules the verb out."""
        lex = self.lex
        w = seq[k][0]
        kind = lex.default_kind(w) if lex.is_ambiguous(w) else None
        if not kind or kind[0] != "perf" or kind[1] == "2fs":
            return None                 # (عرفتي حاجة: the 2fs verb, not "my knowledge")
        nouns = [(r, fl) for r, fl in lex.form_rows(w)
                 if any(f.tense == "noun" and any(c.startswith("poss.") for c in f.clitics) for f in fl)]
        if not nouns:
            return None
        c = seq[k][3]
        prev = seq[k - 1][0] if k and seq[k - 1][3] == c else ""
        nxt = seq[k + 1][0] if k + 1 < len(seq) and seq[k + 1][3] == c else ""
        # inside a relative clause (اللي عملته ده, اللي أنا ضفته) or after a
        # subject pronoun (إحنا فكرنا, إنتِ سرقتي) it is the verb
        back = [seq[j][0] for j in range(max(0, k - 3), k) if seq[j][3] == c]
        if gender.pron_person(prev) or any(x in gender._REL for x in back):
            return None
        if not (prev in _POSS_BEFORE or nxt in _POSS_AFTER
                or re.search("[ةه]$", nxt) and not nxt.startswith("ال") and sandhi._is_adjective(nxt, lex)
                and not gender.verb_person(nxt, lex) and not lex.tag(nxt) & (lexicon.NOUN | lexicon.NPOSS)
                and nxt not in sandhi.PARTNERS and nxt not in ("حاجة", "حاجه")):
            return None                 # (فكرتك حلوة, سمعته مميزة: a feminine predicate)
        if w.endswith(("ك", "كش")):
            want = "poss.2fs" if addressee == "f" else "poss.2ms"
            pick = [r for r, fl in nouns if any(want in f.clitics for f in fl)]
            return pick[0] if pick else None
        return nouns[0][0]

    def _resolve(self, jobs):
        """For each job asking for another person: the lexicon reading, of the
        lemma whose default reading is the one espeak actually said."""
        lex = self.lex
        if lex is None:
            return
        need = []
        for j in jobs:
            if not j["t"].person or j.get("form"):
                continue
            w = j["w"]
            cands = [(w, None)]
            if w[:1] in "وف" and len(w) > 3 and not lex.is_ambiguous(w):
                cands.append((w[1:], w[1:]))
            j["cands"] = cands
            j["known"] = any(lex.is_ambiguous(c) for c, _ in cands)
            for c, _ in cands:
                need += ["[[" + lexicon.spread(b) + "]]" for b in lex.bases(c)]
                if _:
                    need.append(c)
        for j in jobs:
            if j.get("form"):
                rows = lex.rows(j["w"])
                if rows:
                    j["first"] = "[[" + lexicon.spread(rows[0][0]) + "]]"
                    need += ["[[" + lexicon.spread(r) + "]]" for r, _ in rows]
                if j.get("mn"):
                    need.append("[[" + lexicon.spread(j["mn"]) + "]]")
        said = dict(zip(need, self._raw(need))) if need else {}

        def plain(x):
            return prepare_word(x.split()[0]) if x and x.split() else ""

        def close(a, b):
            return difflib.SequenceMatcher(None, a, b).ratio() >= 0.75

        for j in jobs:
            # a homograph job: only when the voice's default reading is the
            # lexicon's first row (not a reading of another spelling)
            if j.get("cls"):
                if plain(said.get("[[" + lexicon.spread(j["mn"]) + "]]", "")) == j["u"].ipa[0]:
                    j["mn"] = None              # espeak already says that reading
                continue
            if j.get("form"):
                rows = lex.rows(j["w"])
                # (the voice's own row, "voice:default" alone, is no paradigm form)
                near = [r for r, f in rows if f.strip() != "voice:default" and
                        close(plain(said.get("[[" + lexicon.spread(r) + "]]", "")), j["u"].ipa[0])]
                if j["t"].form == "perf":
                    # the noun -> verb switch only: espeak said none of the verb rows
                    if near:
                        j["mn"] = None
                elif j["w"] not in lex.shadda_only and near and rows[0][0] not in near and \
                        not (lex.voice_is_other(j["w"]) and rows[1:] and any(r in near for r, _ in rows[1:2])):
                    j["mn"] = None              # espeak said another row's word
                elif j["w"] not in lex.shadda_only and not near and \
                        not (j["t"].form == "imp" and re.search("ني$", j["w"])):
                    j["mn"] = None              # espeak said a noun: only a verb-only form (علمني) switches
        for j in jobs:
            if not j.get("cands"):
                continue
            t, k_f = j["t"], j["k"]
            for spelling, host in j["cands"]:
                if not lex.is_ambiguous(spelling):
                    continue
                default = j["u"].ipa[0]
                if host:
                    h = plain(said.get(host, ""))
                    if not (h and default.endswith(h) and len(default) > len(h)):
                        continue
                    default = h
                bs = lex.bases(spelling)
                if not bs:
                    continue
                # the reading espeak said, else the closest one (سلمت: espeak
                # sallamt, the rows silimt / sallimt); none close: the rows are
                # of another word (وصلت weselt vs the Form II وصّلت)
                base = max(bs, key=lambda b: difflib.SequenceMatcher(
                    None, plain(said.get("[[" + lexicon.spread(b) + "]]", "")), default).ratio())
                if not close(plain(said.get("[[" + lexicon.spread(base) + "]]", "")), default):
                    j["known"] = False
                    continue
                if t.form1:
                    # the intransitive Form I (الهدوم نشفت): its 1s row is the base
                    base = lex.class_base(spelling, "#I") or base
                mn = lex.alternative(spelling, t.person, "f" if k_f else None, base=base)
                if mn:
                    j["mn"], j["host"] = mn, host
                    j["k_done"] = k_f and lex.alternative(spelling, t.person, base=base) != mn
                    break

    def _nouns_of(self, groups):
        """Units marked noun_of: the voice's reading of ال + the word, without
        the article (ʔilʔatʕ -> ʔatʕ, ʔiddars -> dars)."""
        us = [u for g in groups for a in g for cl in a.clauses for u in cl if getattr(u, "noun_of", None)]
        if not us:
            return
        for u, r in zip(us, self._raw([u.noun_of for u in us])):
            h = prepare_word(r.split()[0]) if r and r.split() else ""
            m = re.match(r"^ʔ?[ie](?:l(?=ʔ|[^aeiouɑ])|([^aeiouɑː])(?=\1))", h)
            if m and len(h) > m.end() + 1:
                u.ipa = [h[m.end():]]       # ʔilʔatʕ -> ʔatʕ, ʔiʃʃuɣl -> ʃuɣl

    def _dative_li(self, groups):
        """Units marked li_host: espeak's reading of the host + li."""
        us = [u for g in groups for a in g for cl in a.clauses for u in cl if getattr(u, "li_host", None)]
        if not us:
            return
        raws = self._raw([u.li_host for u in us])
        for u, r in zip(us, raws):
            h = prepare_word(r.split()[0]) if r and r.split() else ""
            if h and re.search(r"l$", h):
                u.ipa = [h + "li"]          # tiʔuːl + li -> tiʔulli (VːCC shortens)

    def _apply_jobs(self, jobs):
        from .lexicon import spread
        keys = []
        for j in jobs:
            if j["mn"]:
                keys.append("[[" + spread(j["mn"]) + "]]")
                if j["host"]:
                    keys.append(j["host"])
        raws = dict(zip(keys, self._raw(keys))) if keys else {}
        for j in jobs:
            u, w, t = j["u"], j["w"], j["t"]
            ipa = u.ipa[0]
            done_k = False
            if j["mn"]:
                alt = prepare_word(raws["[[" + spread(j["mn"]) + "]]"].split()[0]) \
                    if raws.get("[[" + spread(j["mn"]) + "]]") else ""
                if alt and j["host"]:
                    host = prepare_word(raws.get(j["host"], "").split()[0]) if raws.get(j["host"]) else ""
                    full = ipa
                    if host and full.endswith(host) and len(full) > len(host):
                        alt = full[:-len(host)] + alt
                    else:
                        alt = ""
                if alt:
                    ipa = alt
                    done_k = j.get("k_done", False)
            elif t.person and not j.get("known"):
                # a spelling the lexicon does not list: the shape rules
                if t.person == "3fs" and (gender.t_perfect(w, ipa, third=True) or not w.endswith("ت")):
                    ipa = gender.third_f(ipa)
                elif t.person == "2fs" and w.endswith("ت") and gender.t_perfect(w, ipa):
                    ipa = gender.fem_t(ipa)
            if t.inti:
                ipa = gender.fem_inta(ipa)
            if j["k"] and not done_k:
                # an emphatic right before the ك lowers the i too (v4 spread)
                ipa = gender.fem_k(ipa, lowered=bool(re.search("[صضطظ]كش?$", w)))
            u.ipa = [ipa]

    def _finish(self, analysis, raw_text):
        clauses = analysis.clauses
        out = []
        for units in clauses:
            for u in units:
                u.ipa = [w if w.startswith(_VERBATIM) else
                         finish_word(w, repair_clusters=not u.hand, keep_vcc=getattr(u, "loan", False))
                         for w in u.ipa]
            units = [u for u in units if u.ipa]
            sandhi.numerals(units)
            sandhi.walla(units)
            if self.construct:
                sandhi.construct_state(units, self.lex)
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
                        st = w if "ˈ" in w else cairene_stress(w)
                        if not u.hand and _CLITIC_END.search(gender._bare(u.text)):
                            st = shorten_unstressed(st)     # شافتها, قابلتهم: the stem's Vː
                        out.append(st)
        ph = " ".join(out)
        if self.strict:
            validate_tts_tokens(ph, raw_text)
        else:
            validate_vocab(ph, raw_text)
        return ph

    def _run(self, groups, addressee, texts=None):
        """groups: list of lists of raw texts; the texts of one group share
        their context (one sentence split into phrases)."""
        if addressee not in (None, "auto", "m", "f"):
            raise ValueError(f"addressee must be auto, m or f, not {addressee!r}")
        groups = [[t or "" for t in g] for g in groups]
        analyses = [[analyse(t, self.latin) for t in g] for g in groups]
        keys = []
        for g in analyses:
            for a in g:
                self.latin_dropped += a.stats["latin_dropped"]
                self.latin_transliterated += a.stats["latin_transliterated"]
                for units in a.clauses:
                    for u in units:
                        if not u.fixed:
                            # a vowel on the suffix ك / ت is a gender / person cue
                            # (read by the context pass); espeak gets the word
                            # without its harakat (كتبْتُ would be katbit)
                            u.raw = gender._bare(u.text) if _SUFFIX_HARAKA.search(u.text) else u.text
                            u.future = _msa_future(gender._bare(u.raw), self.lex)
                            if u.future:
                                u.raw = u.raw[1:]          # espeak reads the host verb
                            keys.append(u.raw)
        raws = self._raw(keys)
        spelled = {k for k, r in zip(keys, raws) if len(k) > 1 and any(_LETTER_NAME_IPA.search(w) for w in r.split())}
        if spelled:
            fixed = {}
            for k in spelled:
                for alt in _respellings(k):
                    r = self._raw([alt])[0]
                    if not any(_LETTER_NAME_IPA.search(w) for w in r.split()):
                        fixed[k] = r
                        break
            raws = [fixed.get(k, r) for k, r in zip(keys, raws)]
        raws = iter(raws)
        for g in analyses:
            for a in g:
                for units in a.clauses:
                    for u in units:
                        if not u.fixed:
                            u.raw = next(raws)
                self._prepare(a)
        jobs = []
        for gi, (g, phrases) in enumerate(zip(analyses, groups)):
            addr = addressee or self.addressee
            if addr == "auto":
                full = texts[gi] if texts and texts[gi] else " ، ".join(phrases)
                addr = gender.detect_addressee(full, self.lex) or "m"
            jobs += self._context(g, addr)
        self._dative_li(analyses)
        self._nouns_of(analyses)
        self._resolve(jobs)
        self._apply_jobs(jobs)
        return [[(a.display, self._finish(a, t)) for a, t in zip(g, phrases)]
                for g, phrases in zip(analyses, groups)]

    def process(self, raw_text: str, addressee: str | None = None) -> tuple:
        """Full pipeline for one text. Returns (display_text, phonemes)."""
        return self.process_batch([raw_text], addressee=addressee)[0]

    def process_batch(self, raw_texts: list, addressee: str | None = None) -> list:
        """Full pipeline for many texts (one batched espeak call for all the
        words not seen before). Each text is its own context. ``addressee``
        overrides the instance setting for this call: ``"auto"``, ``"m"`` or
        ``"f"``."""
        return [r[0] for r in self._run([[t] for t in raw_texts], addressee)]

    def process_phrases(self, phrases: list, addressee: str | None = None, text: str | None = None) -> list:
        """The phrases of ONE sentence (split at its pauses by the caller):
        each is phonemized on its own (sandhi stops at the pause), but they
        share their context -- the addressee and the subject of a verb carry
        over (يا مريم، نفسك ... / مامتي، لما رجعت ...). Returns
        [(display_text, phonemes)] per phrase. ``text``: the sentence as
        written (its punctuation -- a ؟ -- weighs the addressee cues);
        default: the phrases joined with commas."""
        return self._run([list(phrases)], addressee, [text])[0] if phrases else []

    def process_sentences(self, groups: list, addressee: str | None = None, texts: list | None = None) -> list:
        """Many sentences at once, each a list of phrases (process_phrases
        over a batch, one espeak call); ``texts``: each sentence as written."""
        return self._run([list(g) for g in groups], addressee, texts)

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
