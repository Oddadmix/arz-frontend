"""What the espeak fork's paradigm lexicon knows about a spelling.

The ``arz`` voice of the fork carries a generated paradigm lexicon
(``tools-arz/paradigms.py``: every person, gender and clitic of ~2,600 verbs
and ~1,150 adjectives). Two of its products matter here:

* ``tools-arz/lexicon/ambiguous.tsv`` -- every spelling the generator can read
  more than one way, with each reading and its features (كتبت: katabt
  perf.1s, katabit perf.3fs, katabti perf.2fs). espeak says the first one;
  the context pass (:mod:`arz_frontend.gender`) may ask for another.
* the full paradigm (``paradigms.py --dump``): the features of every
  generated spelling (راحت perf.3fs, بتحبي impf.b.2fs, تعبانة adj.f) -- the
  agreement cues the context pass reads.

Both are read from the CURRENT tree next to the espeak build (``<root>/..``),
so the front end follows the voice it drives. The dump takes ~10 s to make;
it is cached under ``$XDG_CACHE_HOME/arz_frontend`` keyed by a hash of the
generator's inputs, and rebuilt when they change. Without a tree (or when the
generator fails mid-edit) the newest cached dump is used, else nothing: the
context pass then falls back to its shape rules. ``ARZ_LEXICON=off``
disables both sources (shape rules only).

A reading is written in espeak mnemonics. :func:`spread` applies the voice's
word-level emphasis spread (``ArzEmphasisSpread`` in translate.c), which
phoneme input ``[[...]]`` does not get, so ``espeak [[spread(r)]]`` gives the
same IPA as espeak reading the word itself (99.4% on 1,500 sampled spellings;
the rest are words the voice reads off its own rules, not the first row).
"""

import collections
import gzip
import hashlib
import os
import re
import subprocess
import sys
import threading

# ambiguous.tsv (since 7e23445f) lists the voice's own reading first, as the
# feature "voice:default" (alone when it is not a paradigm form: فكر fikr)
_VOICE = "voice:"
_PERF_ROW = re.compile(r":perf\.(?:1s|3fs|2fs|2ms)|:imp\.|:impf\.|#I|:ap\.|:pp\.")
_SHADDA = re.compile("[\u064B-\u0652]")
_TOK = re.compile(r"s\[|t\[|z\[|dH|gH|a\.|i\.|u\.|.")
_EMPH = frozenset(("s[", "t[", "z[", "dH"))
_SKIP = frozenset((":", "'", "|", ","))
_GEN_INPUTS = ("lexicon/verbs.tsv", "lexicon/adjectives.tsv", "lexicon/nouns.tsv",
               "lexicon/words.tsv", "paradigms.py", "gen_rules.py")


def spread(mnem: str) -> str:
    """The voice's emphasis spread on one reading: a word with s[ dH t[ z[
    backs every a, and a short i/u next to the emphatic."""
    t = _TOK.findall(mnem)
    if not _EMPH.intersection(t):
        return mnem
    out = list(t)
    for k, x in enumerate(t):
        if x == "a":
            out[k] = "a."
        elif x in ("i", "u"):
            n = k + 1
            while n < len(t) and t[n] in _SKIP:
                n += 1
            p = k - 1
            while p >= 0 and t[p] in _SKIP:
                p -= 1
            if (n < len(t) and t[n] in _EMPH) or (p >= 0 and t[p] in _EMPH):
                out[k] = x + "."
    return "".join(out)


class Feature:
    """One parsed feature: ``كتب:perf.3fs+obj.3ms`` -> lemma كتب, tense perf,
    person 3fs, clitics (obj.3ms,), wa False."""
    __slots__ = ("lemma", "tense", "person", "clitics", "wa", "neg", "raw")

    def __init__(self, raw):
        self.raw = raw
        lemma, _, form = raw.partition(":")
        self.lemma = lemma
        parts = form.split("+")
        self.wa = parts[0] == "wa"
        if self.wa:
            parts = parts[1:]
        head = parts[0] if parts else ""
        self.clitics = tuple(p for p in parts[1:] if p != "neg")
        self.neg = "neg" in parts[1:]
        bits = head.split(".")
        self.tense = bits[0]
        self.person = bits[-1] if len(bits) > 1 else ""
        if self.tense in ("adj", "ap", "pp"):
            self.person = re.sub(r"\(.*\)$", "", self.person)    # f(ه) -> f

    def with_person(self, person=None, addressee=None):
        """The feature string with the subject person / the 2nd-person clitic changed."""
        lemma, _, form = self.raw.partition(":")
        parts = form.split("+")
        out = []
        for i, p in enumerate(parts):
            if person and p.startswith(("perf.",)) and p.endswith((".1s", ".3fs", ".2fs", ".2ms")):
                p = p.rsplit(".", 1)[0] + "." + person
            elif addressee and re.match(r"^(obj|dat|poss)\.2(ms|fs)$", p):
                p = p[:-2] + ("fs" if addressee == "f" else "ms")
            out.append(p)
        return lemma + ":" + "+".join(out)


def _tree_of(espeak_root):
    if not espeak_root:
        return None
    for cand in (os.path.join(espeak_root, "..", "tools-arz"), os.path.join(espeak_root, "tools-arz")):
        if os.path.isfile(os.path.join(cand, "lexicon", "ambiguous.tsv")):
            return os.path.realpath(cand)
    return None


def _cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "arz_frontend")


# bump when _tags changes: the cached dump is keyed on it too
_TAGS_VERSION = "tags-9"
# run in the tree's tools-arz: every candidate of every generated spelling
_ALL_CANDIDATES = """
import sys
sys.path.insert(0, sys.argv[1])
import paradigms
_, info, _ = paradigms.generate()
import re
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for s, cs in info.items():
        feats = [c[2] + ":" + c[1] for c in cs if not c[1].startswith("wa+")]
        if feats:
            f.write(s + "\\t" + "|".join(feats) + "\\n")
    # spellings the generator writes only with a shadda (شدّ, فكّر, صوّر):
    # their readings, under the bare spelling the front end looks up
    for s, cs in info.items():
        b = re.sub("[\\u064B-\\u0652]", "", s)
        if b != s and b not in info:
            for c in cs:
                if not c[1].startswith("wa+"):
                    f.write("\\x01" + b + "\\t" + c[0].split()[0] + "\\t" + c[2] + ":" + c[1] + "\\n")
"""
# person / agreement tags of a spelling (a bitmask, true in EVERY reading)
P3FS, P2FS, P1S, P3MS, ADJF, ADJM, ADJP, K2FS, P23, PPL, NPOSS, NOUN, IMPMS = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096


def _tags(feat):
    """Feature string -> tag bitmask. 3ms and 2ms/3fs are kept for the bare
    forms only (the topic cues), 1s imperfects bare or with a 2nd-person
    clitic; plurals are left to the shape rules (-u)."""
    f = Feature(feat)
    m = 0
    bare = not f.clitics
    if f.tense == "perf":
        m |= {"3fs": P3FS, "2fs": P2FS, "1s": P1S}.get(f.person, 0)
        if bare and f.person == "3ms":
            m |= P3MS
    elif f.tense in ("impf", "imp"):
        m |= {"2fs": P2FS, "fs": P2FS}.get(f.person, 0)
        if f.person == "1s" and (bare or any(c.endswith((".2ms", ".2fs")) for c in f.clitics)):
            m |= P1S            # أكتب, أقولك (the speaker before a participle: مش عارفة أقولك)
        if f.tense == "imp" and f.person == "ms":
            m |= IMPMS
        if bare:
            m |= {"3ms": P3MS, "2ms/3fs": P23}.get(f.person, 0)

    elif f.tense in ("adj", "ap", "pp"):
        m |= {"f": ADJF, "m": ADJM, "p": ADJP}.get(f.person, 0)
    elif f.tense == "noun":
        m |= NPOSS if any(c.startswith("poss.") for c in f.clitics) else NOUN
    if any(c.endswith(".2fs") for c in f.clitics):
        m |= K2FS
    return m


class Lexicon:
    """ambiguous readings + paradigm tags of one espeak tree."""

    def __init__(self, tools_dir=None):
        self.tools = tools_dir
        self.readings = {}          # spelling -> "mnemonic\tfeat,feat\n..." (see rows())
        self.ambiguous = frozenset()
        self.shadda_only = set()        # bare keys whose readings are all shadda spellings
        self.tags = {}              # spelling -> bitmask true in all its readings
        self.adjectives = frozenset()   # masculine adjective / participle lemmas
        self.verbs = frozenset()        # verb lemmas (3ms perfect spellings, verbs.tsv)
        self.source = "none"
        if tools_dir and os.environ.get("ARZ_LEXICON", "").lower() not in ("off", "0", "no"):
            self._load_ambiguous(os.path.join(tools_dir, "lexicon", "ambiguous.tsv"))
            try:
                with open(os.path.join(tools_dir, "lexicon", "verbs.tsv"), encoding="utf-8") as f:
                    self.verbs = frozenset(l.split("\t", 1)[0].strip() for l in f
                                           if "\t" in l and not l.startswith("#"))
            except OSError:
                pass
            self._load_dump()

    # ── ambiguous.tsv ───────────────────────────────────────────────────────
    def _load_ambiguous(self, path):
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("#") or line.startswith("spelling\t"):
                        continue
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3 or not parts[1].split():
                        continue
                    row = parts[1].split()[0] + "\t" + parts[2]
                    # the text pass strips harakat (shadda too): شدّ is looked up as شد
                    for key in dict.fromkeys((parts[0], _SHADDA.sub("", parts[0]))):
                        old = self.readings.get(key)
                        if old is None:
                            self.readings[key] = row
                        elif row not in old.split("\n"):
                            self.readings[key] = old + "\n" + row
        except OSError:
            self.readings = {}
        # keep the rows only where a perfect has another person (the readings
        # the context pass asks for); the rest is only "ambiguous"
        self.ambiguous = frozenset(self.readings)
        self._all_rows = None
        self.readings = {k: v for k, v in self.readings.items() if _PERF_ROW.search(v)}

    # ── paradigms.py --dump, cached ─────────────────────────────────────────
    def _dump_key(self):
        h = hashlib.sha256(_TAGS_VERSION.encode())
        for rel in _GEN_INPUTS:
            p = os.path.join(self.tools, rel)
            try:
                with open(p, "rb") as f:
                    h.update(rel.encode() + b"\0" + f.read())
            except OSError:
                h.update(rel.encode() + b"\0missing")
        return h.hexdigest()[:16]

    def _load_dump(self):
        cdir = _cache_dir()
        prefix = f"{_TAGS_VERSION}-"
        path = os.path.join(cdir, f"{prefix}{self._dump_key()}.tsv.gz")
        if not os.path.exists(path):
            self._make_dump(path)
        if os.path.exists(path):
            self.source = "tree"
        else:
            try:
                # a dump of the same tag version only (the bits differ between versions)
                olds = sorted((os.path.join(cdir, n) for n in os.listdir(cdir)
                               if n.startswith(prefix) and n.endswith(".tsv.gz")),
                              key=os.path.getmtime, reverse=True)
            except OSError:
                olds = []
            if not olds:
                return
            path = olds[0]
            self.source = "stale-cache"
        tags, adjs, shadda_rows = {}, [], {}
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("\x01"):
                        sp, r, feat = line[1:].rstrip("\n").split("\t")
                        shadda_rows.setdefault(sp, []).append(r + "\t" + feat)
                        continue
                    s, _, m = line.rstrip("\n").partition("\t")
                    if s == "\x00adj":
                        adjs = m.split()
                    elif m:
                        tags[s] = int(m)
        except (OSError, EOFError, ValueError):
            return
        self.tags = tags
        self.adjectives = frozenset(adjs)
        # the shadda-only lemma spellings: readings of the bare key (فكر fakkar)
        for sp, rows in shadda_rows.items():
            if sp not in self.readings and len({r.split("\t")[0] for r in rows}) >= 1:
                self.readings[sp] = "\n".join(dict.fromkeys(rows))
                self.shadda_only.add(sp)
        # (not marked ambiguous: the cue rules treat them as before)

    def _make_dump(self, path):
        """Run the tree's generator once; keep the tags that matter (3fs, 2fs,
        1s, 3ms persons, adjective genders, a 2fs clitic), AND-ed over the
        readings of an ambiguous spelling."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        raw = tmp + ".raw"
        try:
            tags, adjs, shadda = {}, set(), []
            try:
                # every candidate of every spelling (generate()'s info), so that
                # a spelling the generator makes for two genders (خليني: imp.ms
                # and imp.fs + ni) is a cue for neither
                subprocess.run([sys.executable, "-c", _ALL_CANDIDATES, self.tools, raw],
                               cwd=os.path.dirname(self.tools), capture_output=True, timeout=300, check=True)
                with open(raw, encoding="utf-8") as fin:
                    for line in fin:
                        if line.startswith("\x01"):
                            shadda.append(line[1:].rstrip("\n"))
                            continue
                        sp, _, feats = line.rstrip("\n").partition("\t")
                        m = -1
                        for x in feats.split("|"):
                            m &= _tags(x)
                        if m > 0:
                            tags[sp] = m
            except (OSError, subprocess.SubprocessError):
                # an older generator: its --dump (the first candidate only)
                subprocess.run([sys.executable, os.path.join(self.tools, "paradigms.py"), "--dump", raw],
                               cwd=os.path.dirname(self.tools), capture_output=True, timeout=300, check=True)
                with open(raw, encoding="utf-8") as fin:
                    for line in fin:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) < 3 or ":" not in parts[2] or ":wa+" in parts[2]:
                            continue
                        m = _tags(parts[2])
                        if m:
                            tags[parts[0]] = m
            # the masculine of every adjective / participle row (the lemma itself)
            with open(os.path.join(self.tools, "lexicon", "adjectives.tsv"), encoding="utf-8") as fa:
                for line in fa:
                    if line.startswith("#") or "\t" not in line:
                        continue
                    adjs.add(line.split("\t", 1)[0].strip())
            for s, rows in self._ambiguous_rows():
                m = -1
                for _, feats in rows:
                    for x in feats.split(","):
                        if ":" in x and not x.strip().startswith(_VOICE):
                            m &= _tags(x.strip())
                if m > 0:
                    tags[s] = m
                else:
                    tags.pop(s, None)
            with gzip.open(tmp, "wt", encoding="utf-8") as fout:
                fout.write("\x00adj\t" + " ".join(sorted(adjs)) + "\n")
                for line in shadda:
                    fout.write("\x01" + line + "\n")
                for s in sorted(tags):
                    fout.write(f"{s}\t{tags[s]}\n")
            os.replace(tmp, path)
            # keep the six newest dumps (the tree moves; old keys never come back)
            d = os.path.dirname(path)
            olds = sorted((os.path.join(d, n) for n in os.listdir(d)
                           if n.startswith("tags") and n.endswith(".tsv.gz")),
                          key=os.path.getmtime, reverse=True)
            for p in olds[6:]:
                os.remove(p)
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            for p in (tmp, raw):
                try:
                    os.remove(p)
                except OSError:
                    pass

    # ── queries ─────────────────────────────────────────────────────────────
    def tag(self, spelling):
        """Tag bitmask of a spelling (0 when unknown); a و/ف-prefixed spelling
        falls back to its host."""
        m = self.tags.get(spelling, 0)
        if not m and spelling[:1] in ("و", "ف") and len(spelling) > 3:
            m = self.tags.get(spelling[1:], 0)
        return m

    def rows(self, spelling):
        """[(mnemonic, "feat,feat"), ...] of an ambiguous spelling, the voice's first."""
        r = self.readings.get(spelling)
        return [tuple(x.split("\t", 1)) for x in r.split("\n")] if r else []

    def is_ambiguous(self, spelling):
        return spelling in self.ambiguous

    def _ambiguous_rows(self):
        """(spelling, rows) of every ambiguous spelling, re-read from the file
        (only while a dump is made)."""
        out = collections.defaultdict(list)
        with open(os.path.join(self.tools, "lexicon", "ambiguous.tsv"), encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if line.startswith("#") or len(parts) < 3 or not parts[1].split() or parts[0] == "spelling":
                    continue
                out[parts[0]].append((parts[1].split()[0], parts[2]))
        return out.items()

    def form_rows(self, spelling):
        """[(mnemonic, [Feature, ...])] of an ambiguous spelling."""
        return [(r, [Feature(x.strip()) for x in f.split(",") if ":" in x and not x.strip().startswith(_VOICE)])
                for r, f in self.rows(spelling)]

    def default_kind(self, spelling):
        """(tense, person) of the voice's first reading; ("voice", "") when that
        reading is no paradigm form (the voice says another word: فكر fikr);
        None when unknown."""
        rs = self.form_rows(spelling)
        if not rs:
            return None
        if not rs[0][1]:
            return ("voice", "") if "voice:default" in self.rows(spelling)[0][1] else None
        f = rs[0][1][0]
        return f.tense, f.person

    def voice_is_other(self, spelling):
        """True when the voice's own reading of an ambiguous spelling is not
        one of its paradigm forms (فكر: the noun fikr, beside the verb rows)."""
        return self.default_kind(spelling) == ("voice", "")

    def alternative_form(self, spelling, tense, persons, base=None):
        """The mnemonic of a reading with tense ``tense`` (imp / impf / perf)
        and a person in ``persons``, with the same clitics as the default (or
        ``base``) reading; None when there is none, or when the default
        already is one."""
        rs = self.form_rows(spelling)
        if not rs:
            return None
        row = next((r for r in rs if r[0] == base), rs[0]) if base else rs[0]
        if not row[1]:
            # the voice's own reading is no paradigm form (شد ʃad:, فكر fikr):
            # the clitics of the first paradigm row
            first = next((r for r in rs if r[1]), None)
            if first is None:
                return None
            d = first[1][0]
        else:
            d = row[1][0]
            if any(f.tense == tense and f.person in persons for f in row[1]):
                return None
        for r, fl in rs:
            for f in fl:
                if f.tense == tense and f.person in persons and _same_clitics(f, d) and r != row[0]:
                    return r
        return None

    def class_alternative(self, spelling, kind):
        """'formI': the reading of the Form I (#I) lemma with the tense and
        person of the voice's / the Form II reading; 'passive': the passive
        participle (a pp.* row)."""
        rs = self.form_rows(spelling)
        if not rs:
            return None
        if kind == "formI":
            ref = next((fl[0] for r, fl in rs if fl and not fl[0].lemma.endswith("#I")), None)
            for r, fl in rs:
                for f in fl:
                    if f.lemma.endswith("#I") and (ref is None or (f.tense, f.person) == (ref.tense, ref.person)
                                                   and _same_clitics(f, ref)):
                        return r
            return None
        # only an explicit pp row: of two ap rows (مسخن misaxxan | misaxxin) the
        # voice's first is the one the passive sense needs (الأكل مسخن misaxxan)
        pp = [r for r, fl in rs if any(f.tense == "pp" for f in fl)]
        return pp[0] if pp else None

    def class_base(self, spelling, cls):
        """The 1s/2ms perfect row of the lemma class ``cls`` ('#I')."""
        for r, fl in self.form_rows(spelling):
            if any(f.lemma.endswith(cls) and f.tense == "perf" and f.person in ("1s", "2ms") for f in fl):
                return r
        return None

    def bases(self, spelling):
        """The mnemonics of the readings espeak may have said for an ambiguous
        spelling (the 1s/2ms perfect rows), the voice's first one first."""
        out = []
        for r, feats in self.rows(spelling):
            for x in feats.split(","):
                f = Feature(x.strip())
                if f.tense == "perf" and f.person in ("1s", "2ms") and r not in out:
                    out.append(r)
        return out

    def alternative(self, spelling, person=None, addressee=None, base=None):
        """The mnemonic of the reading of ``spelling`` with the subject person
        ``person`` (3fs / 2fs, for a 1s/2ms perfect) and / or the 2nd-person
        clitic of ``addressee`` ('f'), of the same lemma and form as the
        reading ``base`` (default: the voice's first reading). None when the
        lexicon has no such reading."""
        rs = self.rows(spelling)
        if not rs:
            return None
        row = next((r for r in rs if r[0] == base), rs[0]) if base else rs[0]
        default = [Feature(x.strip()) for x in row[1].split(",") if ":" in x and not x.strip().startswith(_VOICE)]
        wants = [f.with_person(person, addressee) for f in default
                 if not person or (f.tense == "perf" and f.person in ("1s", "2ms"))]
        if not wants:
            return None
        # the same form: a reading built on the same stem (fihimt -> fihmit,
        # fahhimt -> fahhimit) comes first among same-lemma readings
        hits = []
        for want in wants:
            for r, feats in rs:
                if r != row[0] and want in (x.strip() for x in feats.split(",")):
                    hits.append(r)
        if hits:
            hits.sort(key=lambda r: -_common_prefix(r, row[0]))
            return hits[0]
        if person and addressee:
            return self.alternative(spelling, person=person, base=base)
        return None


def _same_clitics(f, g):
    return f.clitics == g.clitics and f.neg == g.neg


def _common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


_LOCK = threading.Lock()
_LEXICA = {}


def for_root(espeak_root):
    """The (cached) Lexicon of the tree an espeak build belongs to."""
    tools = _tree_of(espeak_root)
    with _LOCK:
        lex = _LEXICA.get(tools)
        if lex is None:
            lex = _LEXICA[tools] = Lexicon(tools)
        return lex


# ── words.tsv: the hand rows the gender pass must not touch ─────────────────
_PERSON_GLOSS = re.compile(r"\b(I|you|your\w*|she|he|it|we|they|so|and|prefixed|gold-backing|please|pronoun|"
                           r"thank|bless|congrat|stem vowel|fa-|one word|by yourself)\b|^لو", re.I)
_DEF_KEY = re.compile(r"^(ال|وال|بال|لل|فال|كال)")
_VERB_GLOSS = re.compile(r"^(I|you|she|so I|and I|I/)|stem vowel", re.I)


def word_sets(words_tsv):
    """(K_STEM, T_NOUN, T_VERB) from a words.tsv: ك-final rows whose ك is the
    stem (شباك, مايك), ت-final rows that are not perfect verbs (تحت, دلوقت),
    and ت-final rows glossed as perfect verbs. The gloss decides: a row
    glossed with a person (I, you, she ...) is left to the shape rules."""
    rows = []
    with open(words_tsv, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and parts[0] and not parts[0].startswith("#"):
                rows.append((parts[0], parts[2]))
    k = sorted({w for w, g in rows if w.endswith("ك") and not _PERSON_GLOSS.search(g) and not _DEF_KEY.match(w)})
    t = sorted({w for w, g in rows if w.endswith("ت") and not _PERSON_GLOSS.search(g) and not _DEF_KEY.match(w)})
    tv = sorted({w for w, g in rows if w.endswith("ت") and _VERB_GLOSS.search(g)})
    return k, t, tv


def live_word_sets(espeak_root):
    """word_sets of the tree an espeak build belongs to, or None."""
    tools = _tree_of(espeak_root)
    if not tools:
        return None
    try:
        return word_sets(os.path.join(tools, "lexicon", "words.tsv"))
    except OSError:
        return None
