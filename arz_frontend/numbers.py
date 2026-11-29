"""Egyptian number words, as IPA in the TTS inventory.

The plain cardinals reproduce what the espeak ``arz`` voice says for digits
(``1500`` -> ``ʔalf wi xumsumijja``, ``3000`` -> ``talat talaːf``), so a
sentence reads the same whether a number went through espeak or through this
module. What espeak cannot do from a digit string alone is done here:

* construct numerals before a counted noun: 3 سنين -> talat siniːn,
  100 جنيه -> miːt ɡineːh, 300 جنيه -> tultumiːt ɡineːh;
* clock times: 5:05 -> xamsa wi xamsa, 2:30 -> itneːn wi noss,
  2:45 -> talaːta ʔilla rubʕ, 1:00 -> waħda;
* decimals (2.5 -> itneːn wi noss, 3.14 -> talaːta fɑːsel ʔarbaʕtaːʃar),
  fractions (1/2 -> noss, 3/4 -> talat tirbaːʕ), ordinals (التالت);

Vowels next to an emphatic are written the way the arz voice writes them
(نص noss, الصبح ʔessobħ, فاصل fɑːsel), so a number reads like the same words
typed out.
* digit-by-digit reading for phone numbers, IDs and codes.

Nothing here decides WHEN a rule applies; that is :mod:`arz_frontend.normalize`.
"""

ONES = ["sefr", "waːħid", "itneːn", "talaːta", "ʔarbaʕa", "xamsa", "sitta",
        "sabʕa", "tamanja", "tisʕa", "ʕaʃara"]
TEENS = {11: "ħidaːʃar", 12: "itnaːʃar", 13: "talattaːʃar", 14: "ʔarbaʕtaːʃar",
         15: "xamastaːʃar", 16: "sittaːʃar", 17: "sabaʕtaːʃar", 18: "tamantaːʃar",
         19: "tisaʕtaːʃar"}
TENS = {20: "ʕiʃriːn", 30: "talatiːn", 40: "ʔarbiʕiːn", 50: "xamsiːn", 60: "sittiːn",
        70: "sabʕiːn", 80: "tamaniːn", 90: "tisʕiːn"}
HUNDREDS = {1: "mijja", 2: "miteːn", 3: "tultumijja", 4: "rubʕumijja", 5: "xumsumijja",
            6: "suttumijja", 7: "subʕumijja", 8: "tumnumijja", 9: "tusʕumijja"}
# construct forms (before a counted noun)
CONSTRUCT = {3: "talat", 4: "ʔarbaʕ", 5: "xamas", 6: "sitt", 7: "sabaʕ", 8: "taman",
             9: "tisaʕ", 10: "ʕaʃar"}
CONSTRUCT_HUNDREDS = {1: "mit", 2: "miteːn", 3: "tultumiːt", 4: "rubʕumiːt",
                      5: "xumsumiːt", 6: "suttumiːt", 7: "subʕumiːt", 8: "tumnumiːt",
                      9: "tusʕumiːt"}
DIGITS = ONES[:10]
WA = "wu"          # the conjunction و as the v4 voice says it (gen_rules CONJ_WAW)


def _below_1000(n):
    assert 0 <= n < 1000
    out = []
    h, r = divmod(n, 100)
    if h:
        out.append(HUNDREDS[h])
    if r:
        if out:
            out.append(WA)
        if r <= 10:
            out.append(ONES[r])
        elif r < 20:
            out.append(TEENS[r])
        else:
            t, u = divmod(r, 10)
            if u:
                out += [ONES[u], WA]
            out.append(TENS[t * 10])
    return out


def _scale(count, one, two, plural):
    """count x scale word: 1 -> ʔalf, 2 -> ʔalfeːn, 3-10 -> talat talaːf,
    a round hundred in its construct form (100000 -> mit ʔalf, 300000 ->
    tultumiːt ʔalf, as before a noun)."""
    if count == 1:
        return [one]
    if count == 2:
        return [two]
    if 3 <= count <= 10:
        return [CONSTRUCT[count], plural]
    if count < 1000 and count % 100 == 0:
        return [CONSTRUCT_HUNDREDS[count // 100], one]
    return _below_1000(count) + [one] if count < 1000 else cardinal(count) + [one]


def cardinal(n: int) -> list:
    """Non-negative integer -> IPA words (as espeak's arz voice reads it)."""
    if n < 0:
        return ["naːʔes"] + cardinal(-n)
    if n == 0:
        return ["sefr"]
    parts = []
    for size, one, two, plural in ((10 ** 9, "maljaːr", "maljareːn", "miljaraːt"),
                                   (10 ** 6, "maljoːn", "maljoneːn", "malajiːn"),
                                   (1000, "ʔalf", "ʔalfeːn", "talaːf")):
        if n >= size:
            c, n = divmod(n, size)
            if parts:
                parts.append(WA)
            parts += _scale(c, one, two, plural)
    if n:
        if parts:
            parts.append(WA)
        parts += _below_1000(n)
    return parts


def construct(n: int):
    """Construct form before a counted noun, or None when it has none."""
    if n in CONSTRUCT:
        return [CONSTRUCT[n]]
    if n % 100 == 0 and 100 <= n <= 900:
        return [CONSTRUCT_HUNDREDS[n // 100]]
    if n % 1000 == 0 and 3000 <= n <= 10000:
        return cardinal(n)
    return None


def digits(s: str) -> list:
    """Digit by digit (phone numbers, IDs, codes)."""
    return [DIGITS[int(c)] for c in s if c.isdigit()]


# ── ordinals ────────────────────────────────────────────────────────────────
# masculine, with and without the article; 11+ are the cardinal with il-.
ORDINALS = {1: "ʔawwil", 2: "taːni", 3: "taːlit", 4: "raːbiʕ", 5: "xaːmis",
            6: "saːdis", 7: "saːbiʕ", 8: "taːmin", 9: "taːsiʕ", 10: "ʕaːʃir"}
ORDINALS_F = {1: "ʔula", 2: "tanja", 3: "talta", 4: "rabʕa", 5: "xamsa",
              6: "sadsa", 7: "sabʕa", 8: "tamna", 9: "tasʕa", 10: "ʕaʃra"}
SUN = ("t", "d", "s", "z", "ʃ", "r", "n", "l")


def with_article(word: str, art: str = "ʔil") -> str:
    """il- + host with sun-letter assimilation (ʔittaːlit, ʔilxaːmis)."""
    host = word[1:] if word.startswith("ʔ") else word
    if word.startswith("ʔ"):
        return art + word
    if host.startswith(SUN) and not host.startswith(("dʒ", "ts")):
        return art[:-1] + host[0] + host
    return art + host


# ── clock times ─────────────────────────────────────────────────────────────
HOUR = {1: "waħda", 2: "itneːn", 3: "talaːta", 4: "ʔarbaʕa", 5: "xamsa", 6: "sitta",
        7: "sabʕa", 8: "tamanja", 9: "tisʕa", 10: "ʕaʃara", 11: "ħidaːʃar", 12: "itnaːʃar"}


def _minutes(m):
    if m == 1:
        return ["diʔiːʔa"]
    if m == 2:
        return ["diʔiʔteːn"]
    if 3 <= m <= 10:
        return [CONSTRUCT[m], "daʔaːjiʔ"]
    return cardinal(m) + ["diʔiːʔa"]


def clock(h: int, m: int) -> list:
    """H:MM the Egyptian way: quarter, third, half and 'minus' readings."""
    h12 = h % 12 or 12
    nxt = h12 % 12 + 1
    H, N = HOUR[h12], HOUR[nxt]
    if m == 0:
        return [H]
    table = {
        5: [H, WA, "xamsa"], 10: [H, WA, "ʕaʃara"], 15: [H, WA, "rubʕ"],
        20: [H, WA, "tilt"], 25: [H, WA, "noss", "ʔilla", "xamsa"],
        30: [H, WA, "noss"], 35: [H, WA, "noss", WA, "xamsa"],
        40: [N, "ʔilla", "tilt"], 45: [N, "ʔilla", "rubʕ"],
        50: [N, "ʔilla", "ʕaʃara"], 55: [N, "ʔilla", "xamsa"],
    }
    if m in table:
        return table[m]
    return [H, WA] + _minutes(m)


def meridiem(h: int, pm: bool) -> list:
    """The part of the day an Egyptian names for ص / م (AM / PM)."""
    h12 = h % 12 or 12
    if not pm:
        return ["ʔessobħ"] if 4 <= h12 <= 11 else ["billeːl"]
    if h12 == 12 or h12 <= 2:
        return ["ʔeddɑhr"]
    if h12 <= 5:
        return ["ʔilʕɑsr"]
    return ["billeːl"]


# ── fractions and decimals ──────────────────────────────────────────────────
FRACTIONS = {(1, 2): ["noss"], (1, 3): ["tilt"], (2, 3): ["tilteːn"],
             (1, 4): ["rubʕ"], (3, 4): ["talat", "tirbaːʕ"], (1, 8): ["tumn"],
             (1, 5): ["xums"], (1, 10): ["ʕuʃr"]}
# x and a half, x and a quarter ...: the fraction a decimal part names
DECIMAL_FRACTION = {"5": ["noss"], "50": ["noss"], "25": ["rubʕ"], "75": ["talat", "tirbaːʕ"]}


def fraction(a: int, b: int) -> list:
    if (a, b) in FRACTIONS:
        return list(FRACTIONS[(a, b)])
    return cardinal(a) + ["ʕala"] + cardinal(b)


def decimal(int_part: str, frac: str) -> list:
    """2.5 -> itneːn wi noss; 0.5 -> noss; 3.14 -> talaːta fɑːsel ʔarbaʕtaːʃar;
    2.05 -> itneːn fɑːsel sefr xamsa."""
    n = int(int_part or "0")
    if len(frac) > 2:
        frac = frac.rstrip("0") or "0"
    if frac in DECIMAL_FRACTION:
        f = DECIMAL_FRACTION[frac]
        if n == 0:
            return list(f)
        return cardinal(n) + [WA] + list(f)
    if not frac.strip("0"):
        return cardinal(n)
    head = cardinal(n) + ["fɑːsel"]
    if frac.startswith("0") or len(frac) > 3:
        return head + digits(frac)
    return head + cardinal(int(frac))
