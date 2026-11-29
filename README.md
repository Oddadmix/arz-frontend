# arz-frontend

Egyptian Arabic (Cairene) grapheme-to-phoneme front-end for training a
Kokoro/StyleTTS2 TTS model. Mirrors Nabra's `arabic_g2p.py` pipeline, adapted
for the `arz` voice of the [Oddadmix/espeak-ng fork](https://github.com/Oddadmix/espeak-ng) —
**with no diacritizer stage**: the `arz` voice predicts Egyptian vowels itself
(97.2% token accuracy on undiacritized text), so the camel-tools step Nabra
needs for MSA is unnecessary here.

## Pipeline (egy-v2)

The espeak `arz` voice was designed to feed a post-processing layer
(`tts7/arz_g2p.py`, see `tools-arz/README.md` in the fork). Until egy-v2 this
package went straight from espeak to the cleaner; it now carries that layer,
ported and extended:

```
raw text
  │  normalize.analyse    unicode (NFKC presentation forms, Persian letters,
  │                       Eastern digits, ٪ ٫ ٬, ZWNJ/ZWJ/bidi, ٰ ٱ), citations,
  │                       URLs/e-mails, Latin -> IPA, numbers (construct
  │                       numerals, times + ص/م, dates, fractions, decimals,
  │                       thousands, %, ranges, minus, ordinals, ال+N, phones /
  │                       IDs / codes digit by digit), currency and units,
  │                       abbreviations, tatweel proclitics, emoji/symbols out,
  │                       elongation, lone letters -> clauses of units
  ▼
units ──► display_text
  │  phonemize_words      espeak-ng -v arz, ONE RECORD PER WORD (1:1 by
  │                       construction; cached; the 9 multi-word lexicon
  │                       phrases are sent whole)
  ▼
  │  postprocess.prepare_word   markup, ˤ, Cː->CC, glide, ɑɑ -> ɑː
  │  gender.apply               -ak/-ik, -t/-ti/-it, ʔinta/ʔinti from context
  │  postprocess.finish_word    one long vowel, VːCC, CCC repair, initial ʔ, no ʔʔ
  │  sandhi                     ة construct -it, article elision, (CC#C)
  │  postprocess.cairene_stress
  ▼
phonemes  (strict: TTS tokens only -- validate_tts_tokens -- or ValueError)
```

Options: `EgyptianG2P(latin="translit"|"drop"|"espeak", addressee="auto"|"m"|"f",
elision="host"|"previous"|"off", construct=True, epenthesis=False, strict=None)`.
`process_batch(texts, addressee=...)` overrides the addressee per call.

* **Article elision** after a vowel-final word (the speaker elides 81%):
  `في البيت` -> `fˈi lbˈeːt`. The article consonant stays on its host by
  default (the vowel-final word keeps its own form); `elision="previous"`
  gives arz_g2p's `fˈil bˈeːt`. The v4 article before ص ض ط ظ is ʔe-
  (`في الصبح` -> `fˈi ssˈobħ`). Never across a pause.
* **ة construct state** before a definite noun, a place/person name, a kin
  or possessed noun (`عربية بابا`, `شقة أخويا`), a fixed partner (`أوضة نوم`),
  a number after سنة / صفحة ..., or after a measure / container noun:
  `خدمة العملاء` -> `xˈidmit ʔilʕomalˈaːʔ`, `شوية ملح` -> `ʃwˈajjit mˈalħ`;
  -et after ħ / ʕ / an emphatic, as the voice writes it (`جامعة القاهرة`
  `ɡˈamʕet`). Never before an adjective (`كمية كبيرة`, `عربية حمرا`), a
  pronoun, a pause; not after an elative/quantifier, not on adverbs.
* **Round 3**: ولا is walla "or" and wala only after a negation (لا ده ولا
  ده, ولا حاجة); a verb + لي spelled like a 2fs (تقولي) is half a cue and,
  for a masculine or unmarked addressee, the masculine + dative (tiʔulli);
  imperative homographs from the lexicon rows (shadda-free keys: شد الباب
  وراك ʃidd; لازم اكتب ʔaktib; noun-read lemmas هو فكر fakkar); 3fs before a
  news-register subject (أصدرت النقابة) or a non-human plural (انتشرت
  الأخبار, الأسعار زادت); a number after يوم / رقم / صفحة is absolute; the
  construct 100 is mit; the adjectival construct قليلة الأدب; a word ending
  in a pronoun clitic shortens its unstressed long vowel.
* **Written numerals**: `خمسمية` xumsumijja, `تلاتة أيام` talat tijjaːm; the
  MSA future `سيتم` sajatimm, `ستتوقف` satatwaqqaf.
* **CC#C epenthesis** (`كل حاجة` -> `kˈulli ħˈaːɡa`) is off by default: the
  data audit measured it in only ~6% of the speaker's tokens.
* **Context gender** (egy-v2 round 2, `gender.plan` over a whole sentence).
  The addressee is feminine when the text cues it: إنتي; يا + a female name
  (~500) or a feminine noun; a name before a comma; a feminine adjective or
  participle with no other subject (إنت تعبانة, شكلك مرهقة, عاملة إيه؟ -- full
  weight in a question or after شكلك / لو / حضرتك, none before a 1s verb it
  governs: مش عارفة أقولك is the speaker); a 2fs form (عليكي, any 2fs verb of
  the paradigm lexicon that is not also a masculine spelling); a kasra on
  ـكِ / ـتِ. Masculine cues count against it; masculine is the default.
  The person of a ت-perfect (also with a clitic: katabitli, mafhimitʃ) comes
  from a vowel on the ت, the subject before it (pronoun; a feminine noun or
  name opening its clause; N دي; the head of a construct, مرات خالي; N اللي
  ...), a feminine animate subject after it (اتصلت البنت) or any feminine
  noun after an intransitive verb (حصلت مشكلة), the next verb (قعدت تعيط 3fs,
  قعدت أعيط 1s, or a later وقالتلي), the topic carried from the previous verb
  or clause-opening noun, a feminine addressee. The reading itself is the
  voice's: the paradigm lexicon's row for that person, of the lemma espeak
  actually said (`lexicon.py`); the shape rules are the fallback.
* **The voice's paradigm lexicon** (`lexicon.py`) is read from the CURRENT
  espeak tree next to the build (`<root>/../tools-arz`): `ambiguous.tsv`
  live, and the generator's candidates (`paradigms.generate()`, ~10 s) once
  per change of its inputs, reduced to person / agreement tags and cached in
  `~/.cache/arz_frontend/tags-<version>-<hash>.tsv.gz`. A reading goes to
  espeak as `[[mnemonic]]` after `lexicon.spread` (the voice's emphasis
  spread, which phoneme input does not get). `ARZ_LEXICON=off` disables it.
  `lexdata.py` (regenerated from v4 by `tools/gen_lexdata.py`) is only the
  fallback for the ك/ت word sets, which are read live from `words.tsv` too.
* **Sentence context.** `process_phrases(phrases, text=sentence)` reads the
  phrases of one sentence (as tiny_voca splits it at its pauses) with one
  context: the addressee and the subject of a verb carry across the pauses
  (يا سلمى، عملت إيه -> ʕamalti). `process_sentences` batches it.
* **Latin** is transliterated into Egyptian phones (brand table, letter-by-
  letter acronyms, a fallback mapper); Arabic-script loans (كود, الواي فاي,
  اللابتوب ...) are read the same way.

## Strict TTS tokens

`validate_tts_tokens` accepts only the TTS inventory of `tiny_voca/text.py`:
25 consonants `b t d k ɡ q ʔ f v p s z ʃ ʒ x ɣ ħ ʕ h m n l r w j`, the vowels
`a aː i iː u uː e eː o oː ɑ ɑː`, the stress marks `ˈ ˌ`, and single spaces
(a geminate is written `CC`, never `Cː`). The pipeline enforces it unless
`latin="espeak"`. `validate_vocab` (Kokoro's 178 symbols) is kept for the
legacy cleaner.

## The one deliberate divergence from a naive Nabra port: keep the backed vowels

Nabra strips `ˤ`, collapsing ص→`s`, ض→`d`, ط→`t`, ظ→`z`. We do the same —
**but we keep the backed-vowel allophones `ɑ e o`** that the `arz` voice emits
after emphatics:

| word | raw IPA | cleaned |
|------|---------|---------|
| صار | `sˤˈaːr` | `sˈaːr` |
| سار | `sˈaːr` | `sˈaːr` |
| صوم | `sˤˈoːm` | `sˈoːm` |
| صاحبة | `sˤˈɑħba` | `sˈɑħba` |

Where the voice provides the backing, the emphatic contrast survives the `ˤ`
strip (`sˈɑħba` vs `sˈahba`). Nabra's MSA voice emits no backed-vowel cue, so
it collapses fully; ours preserves the cue the voice worked hard to produce
(`ph_arz`: *"this vowel colouring is the last cue distinguishing صار from سار"*).

**Honest caveat:** the voice emits backing inconsistently today — the F-context
rules back correctly through rule-derived words (`صاحبة` → `sˤˈɑħba`, nonsense
`صافق` → `sˤˈɑːfiʔ`), but several lexicon (`arz_listx`) entries carry plain
vowels after emphatics (`صار` → `sˤˈaːr`, `طوب` → `tˤˈuːb`). The cleaner is a
faithful function of the voice: it preserves backing where emitted. Closing
the lexicon gaps is voice work for a later round (it must go through the
repo's round discipline: `setrow.py` → regenerate → `ctest` → corpus snapshot).

## Stress marks are kept (deliberate)

Since egy-v2 they are re-placed by `postprocess.cairene_stress` (the same
rule as the fork's stressRule 16) on the final string, because the
post-processing moves syllables (cluster repair, elision, shortening).

An early draft of this spec stripped `ˈ`/`ˌ`. We keep them:

1. Nabra's `clean_phonemes` keeps them;
2. Kokoro's 178-token table has dedicated slots (156/157) because upstream
   Kokoro trains on English espeak output *with* stress marks — keeping them
   is the English-parity choice;
3. the fork's Cairene stress rule (`STRESSPOSN_CAIRENE`, 99.7% on the stress
   suite) is its crown jewel — stripping `ˈ` would discard that supervision.

## `ARZ_ESPEAK_ROOT` — read this

`phonemize()` resolves the espeak-ng binary as: explicit `espeak_root` arg →
`ARZ_ESPEAK_ROOT` env → built-in default (`/tmp/espeak-ng/build`).

**It MUST point at this fork's build directory** (containing `src/espeak-ng`
and `espeak-ng-data`). The Cairene stress rule lives in the fork's
`dictionary.c`, so a stock espeak-ng install would silently produce worse
phonemes. `EgyptianG2P` verifies the `arz` voice is listed at construction
and raises `RuntimeError` otherwise. Never hand-edit the fork — pronunciation
changes go through `tools-arz/` on its `v3` branch.

## Install & usage

```bash
pip install ./arz-frontend            # or: pip install -e ./arz-frontend
export ARZ_ESPEAK_ROOT=/path/to/fork/build   # optional if default fits
```

```python
from arz_frontend import EgyptianG2P, text_to_phonemes

# one-liner
print(text_to_phonemes("أهلاً وسهلاً بيكم"))
# ʔˈahlan wisˈahlan bˈiːkum

# corpus run (batched, one espeak call per chunk)
g2p = EgyptianG2P()                      # keep_latin=False: training policy
pairs = g2p.process_batch(transcripts)   # [(display_text, phonemes), ...]
print(g2p.summary())

# code-switched inference: keep Latin spans (espeak voices them in English)
g2p_en = EgyptianG2P(keep_latin=True)
print(g2p_en("I love مصر"))              # aɪ lˈʌv mˈasr
```

`EXTRA_SYMBOLS = {"ʕ": 7, "ħ": 8}` reuses Nabra's vocab extension unchanged —
zero new embedding slots needed (see `arz_vocab_mapping.md` in the parent
project). Train with `kmodel.vocab.update(EXTRA_SYMBOLS)` exactly as Nabra does.

## Normalize decisions (all probed against the voice)

| Input | Decision | Why |
|-------|----------|-----|
| `[1]`, `[فر]` | dropped | never voiced (Nabra precedent) |
| `(رويترز)`, `(أ ف ب)`, `(AP)` | dropped (denylist `_SOURCE_TAG`) | source tags, not voiced; policy knob — extend the list |
| other `(…)` | kept, voiced | narrator voices them (Nabra precedent) |
| Latin runs | **transliterated** (egy-v2 default), counted | they are in the audio; `keep_latin=False` drops, `keep_latin=True` gives espeak's English (outside the TTS set) |
| emails/URLs | dropped wholesale | so `@`/`.` residue never reaches espeak |
| `؟ ? ! . … ، ؛ :` | → clause break, output space | sandhi stops at it; `. , :` between digits is part of a number (2.5, 1,500, 5:05) |
| `«»""''()[]{}*&@#+=/\_~^|–—` | → space | noise espeak handles poorly (`&` is mangled) |
| `%` `٪`, `$` `€` `£` EGP LE ج.م | spelled | `50%` → `xamsˈiːn fˈi lmˈijja`, `100$` → `mˈiːt dulˈɑːr` (construct numeral) |
| digits (`3`, `١٢`) | verbalized here (`numbers.py`, same words as espeak) | construct numerals, times, dates ...; no digit can reach the output |
| tatweel `ـ` | proclitic + ـ fused with its word (الـ بـ لـ), else stripped | `الـ WiFi` → `ʔilwajfˈaːj` |
| alef/hamza `أإآءؤئ` | **not** normalized | voice handles all forms; folding would change phonemization (`آ`→`ʔaː` vs `ا`→`a`) |
| tashkeel | kept | signal, not noise; voice validated on diacritized input |

Batching detail: espeak chunks long inputs internally (~400+ chars, measured),
so records over 350 normalized chars go through one subprocess each (chunk
lines joined with space — espeak chunks on its own word tokens); shorter
records batch 1:1 with blank-line separators. A count assertion plus
per-record fallback guards every batch.

## Frozen G2P

**Once training starts, this package's version is pinned with the model.**
The phoneme stream is part of the model's input distribution: any change to
normalization, the voice, or the cleaner silently breaks compatibility with
already-trained weights. Tag the release used for a training run
(`git tag`), record the tag with the model card, and treat any later change
as requiring retraining or a compatibility audit.
Since round 2 the context pass also reads the espeak tree's paradigm lexicon
(`tools-arz/lexicon`, the generator's candidates): pin the espeak commit with
the model as well, and train from the phrase cache (`TINY_VOCA_ARZ_CACHE`),
whose sentence-keyed entries hold the context readings exactly.

## Tests

```bash
ARZ_ESPEAK_ROOT=/opt/projects/math-gsk8/espeak-ng-v4/build python -m unittest discover -s tests
```

The v4 voice's conventions are pinned (و wu-, e/o next to ħ/ʕ, emphasis
spread, q in learned words). `TestContext` runs my own dev sentences in
`tests/dev/*.tsv` (context gender, 3fs) through `process_phrases`; their
expected forms follow the voice's base readings, which move with the tree,
so that gate is a rate (≤ 5% misses, each printed).

Includes a 200-row wild-corpus test (Egyptian translation dataset, Arabic
column) asserting zero unknown symbols and zero surviving digits through the
full pipeline.
