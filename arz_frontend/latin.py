"""Latin script -> Egyptian-phoneme IPA, inside the TTS token set.

Latin words in Egyptian text (brands, apps, acronyms, code-switched English)
ARE spoken: the round-trip audit found 37 of 37 dropped and 123 training
utterances whose transcript had lost words that are in the audio. They are
rendered the way an Egyptian says them, with Egyptian phones only (p -> b,
v -> f, θ -> s, ŋ -> nɡ, ə -> a ...), straight to IPA: going through Arabic
script and espeak put native vowel and syllable rules on them (واتساب
witsˈaːb, الباسورد ʔilbasˈuːrad).

Three layers, in order:

1. :data:`LOANS` -- a brand and loanword table (WhatsApp, WiFi, iPhone,
   Vodafone, Orange, Etisalat, e&, Instagram, ...), case-insensitive;
2. acronyms (all capitals, or letters mixed with digits: VIP, PDF, CR7, 4G)
   spelled letter by letter with the English letter names as Egyptians say
   them (:data:`LETTER_NAMES`);
3. :func:`english_to_ipa`, a grapheme-to-phone fallback for anything else.

Every function returns a list of IPA words without stress; the pipeline adds
the initial glottal and the Cairene stress like for any other word.
"""

import re

# ── 1. brands and loanwords ─────────────────────────────────────────────────
# Egyptian pronunciations. A value may hold several words ("vodafone cash").
LOANS = {
    # telecom / payment
    "vodafone": "fodafoːn", "orange": "ʔoranʒ", "etisalat": "ʔitisalaːt",
    "e&": "ʔiː ʔand", "we": "wiː", "fawry": "fawri", "instapay": "ʔinstabaj",
    "paypal": "bajbal", "visa": "fiːza", "mastercard": "mastarkard",
    "meeza": "miːza", "cash": "kaːʃ", "wallet": "walit", "valu": "faljuː",
    # apps / internet
    "whatsapp": "watsab", "whatsup": "watsab", "wifi": "wajfaːj", "wi-fi": "wajfaːj",
    "instagram": "ʔinstaɡraːm", "insta": "ʔinsta", "facebook": "feːsbuk",
    "fb": "feːsbuk", "youtube": "jutjuːb", "google": "ɡuːɡil", "gmail": "ʒiːmeːl",
    "tiktok": "tiktok", "twitter": "twittar", "telegram": "tiliɡraːm",
    "snapchat": "snabtʃat", "snap": "snab", "messenger": "masinʒar",
    "linkedin": "linkidin", "zoom": "zuːm", "teams": "tiːmz", "skype": "skaːjb",
    "netflix": "netfliks", "spotify": "sbotifaj", "shahid": "ʃaːhid",
    "watchit": "wotʃit", "uber": "ʔuːbar", "careem": "kariːm", "indrive": "ʔindraːjf",
    "talabat": "talabaːt", "amazon": "ʔamazoːn", "jumia": "ʒumja", "noon": "nuːn",
    "chatgpt": "tʃat ʒiː biː tiː", "gpt": "ʒiː biː tiː", "chrome": "kroːm", "java": "ʒaːva", "javascript": "ʒaːva skribt",
    "safari": "safari", "windows": "windoz", "android": "ʔandrojd", "ios": "ʔaj ʔoː ʔis",
    "email": "ʔiːmeːl", "e-mail": "ʔiːmeːl", "mail": "meːl", "online": "ʔonlajn",
    "offline": "ʔoflajn", "website": "websaːjt", "internet": "ʔintirnit",
    "bluetooth": "bluːtuːs", "router": "rawtar", "app": "ʔabb", "apps": "ʔabs",
    "excel": "ʔeksil", "word": "word", "powerpoint": "bawarbojnt", "file": "fajl",
    "files": "fajlaːt", "folder": "foldar", "server": "servar", "data": "data",
    "system": "sistim", "account": "ʔakawnt", "check": "tʃek", "ticket": "tikit",
    "booking": "bukinɡ", "hotel": "hotiːl", "airport": "ʔerbort", "taxi": "taksi",
    "bus": "baːs", "metro": "mitro", "cafe": "kafeː", "restaurant": "restoraːn",
    "reels": "riːlz", "reel": "riːl", "podcast": "bodkast", "episode": "ʔibizod",
    "season": "siːzon", "series": "sirjas", "movie": "muːfi", "song": "sonɡ",
    "party": "barti", "event": "ʔivent", "wow": "waw", "omg": "ʔoː ʔim ʒiː",
    "lol": "lol", "btw": "biː tiː dabliju", "asap": "ʔeːsab", "via": "faja",
    "sure": "ʃuːr", "really": "rijli", "welcome": "welkam", "thank you": "sank juː",
    "good luck": "ɡud lak", "happy birthday": "habbi birsdeː", "air fryer": "ʔer frajar",
    "mixer": "miksar", "freezer": "friːzar", "microwave": "majkroweːv", "uber eats": "ʔuːbar ʔiːts",
    "excel sheet": "ʔeksil ʃiːt", "sheet": "ʃiːt", "presentation": "brizinteːʃin",
    "task": "task", "tasks": "tasks", "call": "koːl", "zoom call": "zuːm koːl",

    "application": "ʔablikeːʃin", "link": "link", "post": "boːst", "story": "stori",
    "like": "laːjk", "likes": "laːjks", "share": "ʃeːr", "comment": "komint",
    "follow": "follo", "followers": "followarz", "chat": "tʃat", "group": "ɡruːb",
    "video": "fidjo", "photo": "foto", "selfie": "selfi", "live": "lajf",
    "password": "basswoːrd", "username": "juːzarneːm", "code": "koːd",
    "login": "loɡin", "update": "ʔabdeːt", "download": "dawnloːd", "upload": "ʔabloːd",
    "screen": "skriːn", "screenshot": "skriːnʃot", "mobile": "mobajl",
    "laptop": "labtob", "tablet": "tablit", "charger": "tʃarʒar",
    # devices / brands
    "iphone": "ʔajfoːn", "ipad": "ʔajbad", "airpods": "ʔeːrbodz", "apple": "ʔabl",
    "samsung": "samsonɡ", "galaxy": "ɡalaksi", "huawei": "hawaːwi", "xiaomi": "ʃawmi",
    "oppo": "ʔobbo", "realme": "rijalmi", "nokia": "nokja", "sony": "soni",
    "playstation": "blejsteːʃin", "ps5": "bi ʔis faːjf", "xbox": "ʔeks boks",
    "microsoft": "majkrosoft", "dell": "dell", "hp": "ʔitʃ biː", "lenovo": "linofo",
    "toyota": "tojota", "bmw": "biː ʔim dabliju", "mercedes": "mirsiːdis",
    "hyundai": "hjundaj", "kia": "kija", "fiat": "fijat", "nike": "najki",
    "adidas": "ʔadidas", "zara": "zara", "pepsi": "bibsi", "coca-cola": "koka kola",
    "cocacola": "koka kola", "mcdonalds": "makdonaldz", "kfc": "keː ʔif siː",
    "starbucks": "starbaks", "nescafe": "neskafeː",
    # everyday English
    "ok": "ʔokeː", "okay": "ʔokeː", "okey": "ʔokeː", "hi": "haːj", "hello": "halo",
    "bye": "baːj", "thanks": "sanks", "thank": "sank", "thx": "sanks",
    "sorry": "sori", "please": "bliːz", "plz": "bliːz", "yes": "jes", "no": "noː",
    "nice": "naːjs", "cool": "kuːl", "baby": "beːbi", "weekend": "wiːkend",
    "shopping": "ʃobinɡ", "team": "tiːm", "project": "broʒikt", "deadline": "dedlajn",
    "feedback": "fiːdbak", "meeting": "miːtinɡ", "manager": "maniʒar", "boss": "bos",
    "office": "ʔofis", "sale": "seːl", "offer": "ʔofar", "free": "friː",
    "premium": "brimjam", "plus": "blas", "pro": "broː", "max": "maks", "mini": "mini",
    "ultra": "ʔultra", "smart": "smart", "delivery": "diliferi", "order": "ʔordar",
    "menu": "minju", "pizza": "biːtza", "burger": "barɡar", "coffee": "kofi",
    "latte": "latteː", "mall": "moːl", "compound": "kombawnd", "gym": "ʒim",
    "match": "matʃ", "goal": "ɡoːl", "penalty": "bilanti", "var": "faːr",
    "the": "za", "and": "ʔand", "of": "ʔof", "is": "ʔiz", "my": "maːj",
    "you": "juː", "love": "laf", "i": "ʔaj", "me": "miː", "to": "tuː",
    "good": "ɡud", "morning": "morninɡ", "night": "naːjt", "happy": "habbi",
    "birthday": "birsdeː", "new": "njuː", "year": "jiːr", "best": "best",
    "show": "ʃoː", "top": "tob", "level": "lefil", "game": "ɡeːm", "games": "ɡeːmz",
    "player": "blejar", "fans": "fanz", "fan": "fan", "style": "staːjl",
    "trend": "trend", "content": "kontent", "creator": "krijeːtar",
    "marketing": "markitinɡ", "business": "biznis", "startup": "startab",
    "cv": "siː fiː", "hr": "ʔitʃ ʔaːr", "ceo": "siː ʔiː ʔoː", "it": "ʔaj tiː",
    "ai": "ʔeː ʔaj", "otp": "ʔoː tiː biː", "pin": "bin", "sms": "ʔis ʔim ʔis",
    "usb": "juː ʔis biː", "gps": "ʒiː biː ʔis", "atm": "ʔeː tiː ʔim",
    "tv": "tiː fiː", "dj": "diː ʒeː", "vip": "fiː ʔaj biː", "pdf": "biː diː ʔif",
    "covid": "koːfid", "corona": "korona", "fifa": "fiːfa", "uefa": "jowifa",
    "nasa": "naːsa", "nba": "ʔin biː ʔeː",
    "computer": "kombjutar", "laptop": "labtob", "mobile phone": "mobajl",
    # names often written in Latin
    "ahmed": "ʔaħmad", "ahmad": "ʔaħmad", "mohamed": "muħammad", "mohammed": "muħammad",
    "muhammad": "muħammad", "mahmoud": "maħmuːd", "ali": "ʕali", "omar": "ʕumar",
    "mostafa": "mustafa", "mustafa": "mustafa", "youssef": "juːsif", "yousef": "juːsif",
    "hassan": "ħasan", "hussein": "ħusseːn", "khaled": "xaːlid", "karim": "kariːm",
    "sara": "saːra", "sarah": "saːra", "mona": "muna", "nour": "nuːr", "mariam": "marjam",
    "salma": "salma", "fatma": "fatma", "aya": "ʔaːja", "egypt": "ʔiːʒibt", "cairo": "kajro",
    # currencies and units, when written out in Latin
    "egp": "ɡineːh", "le": "ɡineːh", "l.e": "ɡineːh", "usd": "dulaːr",
    "dollar": "dulaːr", "dollars": "dulaːr", "euro": "jiːro", "eur": "jiːro",
    "km": "kiːlo", "kg": "kiːlo", "cm": "santi", "mm": "milli", "ml": "milli",
    "gb": "ɡiɡa", "mb": "miɡa", "kb": "kiːlo baːjt", "mbps": "miɡa",
    "tb": "tiːra", "gbps": "ɡiɡa", "mg": "milli ɡraːm", "ghz": "ɡiɡa hirtz", "mhz": "miɡa hirtz",
    "mah": "milli ʔambeːr", "kw": "kiːlo waːt", "kwh": "kiːlo waːt saːʕa",
    "sar": "rijaːl", "aed": "dirham",
    # titles (Dr. Ahmed, Mr. Bean) and a few more everyday words
    "dr": "duktoːr", "mr": "mistar", "mrs": "misiz", "prof": "brofisoːr", "eng": "muhandis",
    "swvl": "swiːfil", "friday": "frajdaj", "black friday": "blak frajdaj", "versus": "virsis",
}

# English letter names as Egyptians say them.
LETTER_NAMES = {
    "a": "ʔeː", "b": "biː", "c": "siː", "d": "diː", "e": "ʔiː", "f": "ʔif",
    "g": "ʒiː", "h": "ʔitʃ", "i": "ʔaj", "j": "ʒeː", "k": "keː", "l": "ʔil",
    "m": "ʔim", "n": "ʔin", "o": "ʔoː", "p": "biː", "q": "kjuː", "r": "ʔaːr",
    "s": "ʔis", "t": "tiː", "u": "juː", "v": "fiː", "w": "dabliju", "x": "ʔiks",
    "y": "waːj", "z": "zid",
}
DIGIT_NAMES = {"0": "ziːro", "1": "wan", "2": "tuː", "3": "sriː", "4": "foːr",
               "5": "faːjf", "6": "siks", "7": "sifin", "8": "ʔeːt", "9": "naːjn"}

# ── 3. fallback: English spelling -> Egyptian phones ────────────────────────
_VOW = "aeiouy"
# Longest match first. Values are IPA in the TTS inventory.
_GRAPHEMES = [
    ("tion", "ʃin"), ("sion", "ʒin"), ("ture", "tʃar"), ("eigh", "eː"),
    ("ough", "of"), ("augh", "oː"), ("igh", "aj"), ("tch", "tʃ"), ("dge", "ʒ"),
    ("sch", "sk"), ("sh", "ʃ"), ("ch", "tʃ"), ("th", "s"), ("ph", "f"),
    ("gh", "ɡ"), ("ck", "k"), ("qu", "kw"), ("wh", "w"), ("wr", "r"),
    ("oo", "uː"), ("ee", "iː"), ("ea", "iː"), ("ie", "iː"), ("ei", "eː"),
    ("ai", "eː"), ("ay", "eː"), ("ey", "eː"), ("oa", "oː"), ("oe", "oː"),
    ("oi", "oj"), ("oy", "oj"), ("au", "oː"), ("aw", "oː"), ("ou", "aw"),
    ("ue", "uː"), ("ui", "uː"), ("ng", "nɡ"), ("x", "ks"),
]
_SINGLE = {"a": "a", "b": "b", "d": "d", "e": "e", "f": "f", "h": "h", "i": "i",
           "j": "ʒ", "k": "k", "l": "l", "m": "m", "n": "n", "o": "o", "p": "b",
           "q": "k", "r": "r", "s": "s", "t": "t", "u": "u", "v": "f", "w": "w",
           "z": "z"}
_HARD_G = ("get", "give", "girl", "gift", "gear", "geek", "begin", "target", "tiger")


def _magic_e(w):
    """CVCe -> long vowel (code koːd, line laːjn, cute kjuːt, game ɡeːm)."""
    if (len(w) >= 4 and w[-1] == "e" and w[-2] not in _VOW and w[-2] != "r"
            and w[-3] in "aiou" and w[-4] not in _VOW):
        return w[:-3], {"a": "eː", "i": "aːj", "o": "oː", "u": "juː"}[w[-3]], w[-2]
    return None


def english_to_ipa(word: str) -> str:
    """Best-effort English spelling -> Egyptian IPA (no stress)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    w = re.sub(r"([bcdfghjklmnpqrstvwxz])\1", r"\1", w)
    tail = ""
    m = _magic_e(w)
    if m:
        head, vowel, cons = m
        cons_ipa = {"c": "s", "g": "ʒ", "s": "s", "x": "ks", "v": "f", "p": "b",
                    "j": "ʒ", "q": "k"}.get(cons, _SINGLE.get(cons, cons))
        w, tail = head, vowel + cons_ipa
    elif len(w) > 3 and w.endswith("e") and w[-2] not in _VOW:
        w = w[:-1]                                   # silent final e
    if w.endswith("er") and len(w) > 3:
        w, tail = w[:-2], "ar" + tail
    if w.endswith("y") and len(w) > 2 and w[-2] not in _VOW:
        w, tail = w[:-1], "i" + tail
    if w.endswith("ow") and len(w) > 2:
        w, tail = w[:-2], "oː" + tail
    out, i = [], 0
    while i < len(w):
        for src, dst in _GRAPHEMES:
            if w.startswith(src, i):
                out.append(dst)
                i += len(src)
                break
        else:
            ch = w[i]
            nxt = w[i + 1] if i + 1 < len(w) else ""
            if ch == "c":
                out.append("s" if nxt and nxt in "eiy" else "k")
            elif ch == "g":
                out.append("ʒ" if nxt and nxt in "eiy" and w not in _HARD_G else "ɡ")
            elif ch == "y":
                out.append("j" if i == 0 or (nxt and nxt in _VOW) else "i")
            elif ch == "u" and i == 0 and nxt and nxt not in _VOW:
                out.append("ʔa")                     # up, us, under
            elif ch == "u" and i + 2 < len(w) and w[i + 1] not in _VOW and w[i + 2] in _VOW:
                out.append("juː" if i == 0 else "u")  # user, music
            elif ch == "h" and not nxt:
                pass                                 # silent final h (ah, oh)
            else:
                out.append(_SINGLE.get(ch, ""))
            i += 1
    ipa = "".join(out) + tail
    # no three vowels in a row and no doubled vowel letters
    ipa = re.sub(r"([aeiouɑ])ː?\1ː?", r"\1ː", ipa)
    return ipa


def spell(word: str) -> list:
    """Letter by letter (VIP, PDF, CR7, 4G)."""
    out = []
    for ch in word:
        lo = ch.lower()
        if lo in LETTER_NAMES:
            out.append(LETTER_NAMES[lo])
        elif ch in DIGIT_NAMES:
            out.append(DIGIT_NAMES[ch])
    return out


_CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


_STRETCHED = re.compile(r"([a-z])\1{2,}")


def _unstretch(word):
    """yesss -> yes, noooo -> no, gooood -> good, looool -> lol: a letter
    written three times or more is once or twice, whichever the table knows."""
    once = _STRETCHED.sub(r"\1", word)
    twice = _STRETCHED.sub(r"\1\1", word)
    if once.lower() not in LOANS and twice.lower() in LOANS:
        return twice
    return once


def latin_to_ipa(token: str) -> list:
    """One Latin token (letters, digits, ' & -) -> list of IPA words."""
    word = token.replace("'", "").replace("’", "")
    key = word.lower()
    if key not in LOANS and _STRETCHED.search(key) and len(set(key)) > 1:
        flat = _unstretch(word if not word.isupper() else key)
        if not word.isupper() or flat.lower() in LOANS:     # OKKK -> ok; WWW, AAA stay acronyms
            word = flat
            key = word.lower()
    if key in LOANS:
        return LOANS[key].split()
    if not any(c.isalpha() for c in word):
        return spell(word)
    if "-" in word:
        # a number after the hyphen is said in Arabic: COVID-19 koːfid tisaʕtaːʃar, F-16
        from .numbers import cardinal
        return [w for part in word.split("-") if part
                for w in (cardinal(int(part)) if part.isdigit() and len(part) <= 4 else latin_to_ipa(part))]
    letters = [c for c in word if c.isalpha()]
    upper = sum(c.isupper() for c in letters)
    lower = len(letters) - upper
    has_digit = any(c.isdigit() for c in word)
    if has_digit:
        parts = re.findall(r"[A-Za-z]+|\d", word)
        out = []
        for p in parts:
            if p.isdigit():
                out.append(DIGIT_NAMES[p])
            elif p.lower() in LOANS:
                out += LOANS[p.lower()].split()
            elif len(p) <= 3 or p.isupper():
                out += spell(p)
            else:
                out.append(english_to_ipa(p))
        return out
    if len(letters) == 1:
        return spell(word)
    if lower == 0:
        # an acronym, unless it reads as a word (NASA, FIFA are in LOANS; a
        # shouted English word of five letters or more is read as a word)
        if len(word) >= 5 and re.search(r"[AEIOU]", word) and re.search(r"[^AEIOU]{0,2}[AEIOU]", word[1:]):
            return [english_to_ipa(word)]
        return spell(word)
    if upper >= 2 and lower >= 1 and not word[0].islower() or (word[0].islower() and upper >= 1):
        # CamelCase / iPhone-like: known parts from the table, glued
        parts = _CAMEL.findall(word)
        if len(parts) > 1:
            ipa = []
            for p in parts:
                k = p.lower()
                if k in LOANS:
                    ipa.append(LOANS[k].replace(" ", ""))
                elif p.isupper() and len(p) <= 3:
                    ipa.append("".join(spell(p)))
                else:
                    ipa.append(english_to_ipa(p))
            return ["".join(ipa)]
    ipa = english_to_ipa(word)
    if not re.search("[aeiouɑ]", ipa):
        return spell(word)          # no vowel to say (Swvl is in the table)
    return [ipa]


# ── Arabic-script loanwords ─────────────────────────────────────────────────
# Written in Arabic letters, a loanword gets espeak's native vowel and
# syllable rules (كود kˈawwad, لابتوب liʔabtˈuːb, واتساب witsˈaːb, ميتنج
# mˈitnaɡ: 24 bad readings in 22 of 50 loanword sentences of the round-trip
# audit). These are read like their Latin spelling. Keys are bare (no harakat);
# a two-word key is matched as a phrase.
ARABIC_LOANS = {
    "كود": "koːd", "واي فاي": "wajfaːj", "وايفاي": "wajfaːj", "واي-فاي": "wajfaːj",
    "لابتوب": "labtob", "لاب توب": "labtob", "باسورد": "basswoːrd", "باسوورد": "basswoːrd",
    "ميتنج": "miːtinɡ", "ميتينج": "miːtinɡ", "سكرين": "skriːn", "اسكرين": "ʔiskriːn",
    "واتساب": "watsab", "واتس اب": "watsab", "واتس آب": "watsab", "واتس": "wats",
    "فيسبوك": "feːsbuk", "فيس بوك": "feːsbuk", "فيس": "feːs", "انستجرام": "ʔinstaɡraːm",
    "إنستجرام": "ʔinstaɡraːm", "انستاجرام": "ʔinstaɡraːm", "انستا": "ʔinsta",
    "تيك توك": "tiktok", "تيكتوك": "tiktok", "يوتيوب": "jutjuːb", "اونلاين": "ʔonlajn",
    "أونلاين": "ʔonlajn", "اوفلاين": "ʔoflajn", "موبايل": "mobajl", "بوست": "boːst",
    "ستوري": "stori", "شير": "ʃeːr", "كومنت": "komint", "كومنتات": "komintaːt",
    "جروب": "ɡruːb", "جروبات": "ɡrubaːt", "فيديو": "fidjo", "فيديوهات": "fidjohaːt",
    "اكونت": "ʔakawnt", "أكونت": "ʔakawnt", "ايميل": "ʔiːmeːl", "إيميل": "ʔiːmeːl",
    "ابلكيشن": "ʔablikeːʃin", "أبلكيشن": "ʔablikeːʃin", "ابليكيشن": "ʔablikeːʃin",
    "داونلود": "dawnloːd", "ابديت": "ʔabdeːt", "أبديت": "ʔabdeːt", "سيستم": "sistim",
    "براند": "brand", "زووم": "zuːm", "تيمز": "tiːmz", "لوجين": "loɡin",
    "تشات": "tʃat", "شات": "ʃat", "اوردر": "ʔordar", "أوردر": "ʔordar",
    "ديليفري": "diliferi", "دليفري": "diliferi", "فودافون": "fodafoːn",
    "اورانج": "ʔoranʒ", "أورانج": "ʔoranʒ", "انترنت": "ʔintirnit", "إنترنت": "ʔintirnit",
    "راوتر": "rawtar", "بلوتوث": "bluːtuːs", "سوشيال ميديا": "soːʃjal midja",
    "سوشيال": "soːʃjal", "ميديا": "midja", "تريند": "trend", "كونتنت": "kontent",
    "كمبيوتر": "kombjuːtar", "كومبيوتر": "kombjuːtar", "تابلت": "tablit",
    "سوبر ماركت": "subarmarkit", "سوبرماركت": "subarmarkit", "ماركت": "markit",
    "ميسدج": "mesiʒ", "مسدج": "mesiʒ", "ماسدج": "mesiʒ", "سيلفي": "selfi",
    "بروفايل": "brofajl", "لايف": "lajf", "فولو": "follo", "فولورز": "followarz",
    # round 2: everyday loans the voice reads by its Arabic rules
    "أكاونت": "ʔakawnt", "اكاونت": "ʔakawnt", "سامسونج": "samsonɡ", "كافيه": "kafeːh",
    "كافيهات": "kafeːhaːt", "ريسبشن": "risebʃin", "تيشيرت": "tiʃirt", "تي شيرت": "tiʃirt",
    "جينز": "ʒiːnz", "كولا": "kola", "نسكافيه": "niskafeːh", "كابتشينو": "kabutʃiːno",
    "لاتيه": "lateːh", "موكا": "moka", "كرواسون": "kirwasoːn",
    "دونتس": "donats", "فريزر": "friːzar", "ديب فريزر": "diːb friːzar",
    "ميكروويف": "mikroweːv", "مايكروويف": "majkroweːv", "تليفزيون": "tilifizjoːn",
    "تلفزيون": "tilifizjoːn", "سينما": "sinima", "بروفة": "brofa", "بريزنتيشن": "brizinteːʃin",
    "برزنتيشن": "brizinteːʃin", "ديدلاين": "dedlajn", "بروجكت": "broɡekt", "بروجيكت": "broɡekt",
    "تاسك": "task", "تاسكات": "taskaːt", "داتا": "data", "سيرفر": "servar", "باك اب": "bakab",
    "فايل": "fajl", "فايلات": "fajlaːt", "فولدر": "foldar", "أبلود": "ʔabloːd", "ابلود": "ʔabloːd",
    "سوفتوير": "softwer", "هاردوير": "hardwer", "ماوس": "maws", "كيبورد": "kiːbord",
    "هيدفون": "hedfoːn", "هيدفونز": "hedfoːnz", "باور بانك": "bawar bank", "بلايستيشن": "blajsteːʃin",
    "بلاي ستيشن": "blajsteːʃin", "بنالتي": "banalti", "كورنر": "kornar", "أوفسايد": "ʔofsajd",
    "اوفسايد": "ʔofsajd", "كارديو": "kardjo", "بروتين": "brotiːn", "دايت": "dajt",
    "أنسولين": "ʔinsuliːn", "انسولين": "ʔinsuliːn", "أنتي بيوتيك": "ʔantibajotik",
    "انتي بيوتيك": "ʔantibajotik", "كلينك": "kliːnik", "سكانر": "skanar", "أوت لت": "ʔawtlit",
    "اوت لت": "ʔawtlit", "بلوفر": "bulofar", "كوتشي": "kotʃi", "كيك": "keːk", "جوجل": "ɡuːɡil",
    "تيك توك": "tiktok", "اير فراير": "ʔer frajar", "إير فراير": "ʔer frajar", "ميكسر": "miksar",
    "بلندر": "blendar", "سكرين شوت": "skriːnʃot", "اسكرين شوت": "ʔiskriːnʃot", "ريلز": "riːlz",
    "بودكاست": "bodkast", "سيزون": "siːzon", "نتفليكس": "netfliks", "أمازون": "ʔamazoːn",
    "امازون": "ʔamazoːn", "انستاباي": "ʔinstabaj", "إنستاباي": "ʔinstabaj",
    "فوري": "fawri", "ماستركارد": "mastarkard", "ايفون": "ʔajfoːn", "أيفون": "ʔajfoːn",
    "آيفون": "ʔajfoːn", "ايباد": "ʔajbad", "آيباد": "ʔajbad", "شيبسي": "ʃibsi", "سنيكرز": "snikarz",
    "بيبي": "beːbi", "ويك اند": "wiːkend", "ويكند": "wiːkend", "سيشن": "seʃin", "كورس": "kors",
    "كورسات": "korsaːt", "انترفيو": "ʔintarfju", "إنترفيو": "ʔintarfju", "سي في": "siː fiː",
    "اتش ار": "ʔitʃ ʔaːr", "ميل": "meːl", "ايميلات": "ʔiːmeːlaːt", "إيميلات": "ʔiːmeːlaːt",
    "باسوردات": "basswoːrdaːt", "يوزر": "juːzar", "يوزرنيم": "juːzarneːm", "لوج اوت": "loɡ ʔawt",
    "سيتنجز": "setinɡz", "نوتيفيكيشن": "notifikeːʃin", "نوتيفيكيشنز": "notifikeːʃinz",
    "ابديتات": "ʔabdeːtaːt", "سكرول": "skrol", "كليك": "klik", "دبل كليك": "dabal klik",
    # work, shopping, transport, health, social media, food
    "ريبورت": "ribort", "باج": "baɡ", "ديباج": "dibaɡ", "باك إند": "bak ʔend",
    "باك اند": "bak ʔend", "فرونت إند": "front ʔend", "فرونت اند": "front ʔend",
    "داشبورد": "daʃbord", "أكسيس": "ʔaksis", "اكسيس": "ʔaksis", "ريكويست": "rikwest",
    "كونفرم": "konfirm", "ريفيو": "rifju", "فيدباك": "fiːdbak", "فيد باك": "fiːdbak",
    "بلان": "blan", "ماركتينج": "markitinɡ", "ماركيتنج": "markitinɡ", "سيلز": "seːlz",
    "كلاينت": "klajant", "مانجر": "maniʒar", "مانيجر": "maniʒar", "أوفيس": "ʔofis",
    "اوفيس": "ʔofis", "أوفر تايم": "ʔofar tajm", "اوفر تايم": "ʔofar tajm", "بونص": "bonis",
    "ديسكاونت": "diskawnt", "تراكينج": "trakinɡ", "ريتيرن": "ritarn", "ريفاند": "rifand",
    "ستوك": "stok", "سايز": "sajz", "لارج": "larʒ", "ميديم": "midjam", "سمول": "smol",
    "موتوسيكل": "motosikl", "سكوتر": "skuːtar", "ترينر": "treːnar", "إكس راي": "ʔeks raj",
    "اكس راي": "ʔeks raj", "كونجستال": "konɡestal", "أوميجا": "ʔomeɡa", "اوميجا": "ʔomeɡa",
    "كالسيوم": "kalsjum", "كولسترول": "kolistrol", "إنفلونسر": "ʔinfluwensar",
    "انفلونسر": "ʔinfluwensar", "بلوجر": "bloɡar", "فلتر": "filtar", "إيموجي": "ʔimoːʒi",
    "ايموجي": "ʔimoːʒi", "منشن": "menʃin", "تاج": "taɡ", "بيدج": "beːʒ", "بيج": "beːʒ",
    "كريب": "kreːb", "بانكيك": "bankeːk", "لازانيا": "lazanja", "ستيك": "steːk",
    "فرايز": "frajz", "فرنش فرايز": "frenʃ frajz", "ناجتس": "naɡits", "إسبريسو": "ʔesbresso",
    "اسبريسو": "ʔesbresso", "فرابيه": "frabeːh", "سموذي": "smuːzi", "ميلك شيك": "milk ʃeːk",
    "تشيز كيك": "tʃiːz keːk", "براونيز": "brawniz", "كوكيز": "kukiz", "سناكس": "snaks",
    "ماك": "mak", "سبيرو سباتس": "spiro spats", "تيكت": "tikit", "أوتيل": "ʔoteːl",
    "اوتيل": "ʔoteːl", "إيربورت": "ʔerbort", "ايربورت": "ʔerbort", "فيزا كارد": "fiːza kard",
    "ماستر كارد": "mastar kard", "كريديت": "kredit", "ديبت": "debit", "إنستا باي": "ʔinstabaj",
    "انستا باي": "ʔinstabaj", "كاش باك": "kaʃ bak", "كاش": "kaːʃ", "سفن أب": "sevin ʔab",
    "سفن اب": "sevin ʔab", "ريد بول": "red bul", "بيتزا هت": "biːtza hat",
    # round 6: everyday loans whose Arabic-letter reading is wrong: ج is ʒ
    # (جيم, جراج, بلاج, جاكيت), ي/و are eː/oː or long (كاشير, شاليه, بيتزا), a
    # final و is -o (مترو)
    "أتوبيس": "ʔutubiːs", "اتوبيس": "ʔutubiːs", "أوتوبيس": "ʔutubiːs", "اوتوبيس": "ʔutubiːs",
    "مترو": "mitro", "بيتزا": "biːtza", "جاكيت": "ʒakitt", "جاكت": "ʒakitt", "جيم": "ʒiːm",
    "جراج": "ɡaraːʒ", "بلاج": "bilaːʒ", "مساج": "masaːʒ", "شاليه": "ʃaleːh", "شاليهات": "ʃaleːhaːt",
    "كاشير": "kaʃeːr", "شورت": "ʃort", "ستوديو": "studjo", "استوديو": "ʔistudjo", "راديو": "radjo",
    "بلاستيك": "blastik", "ريموت": "rimoːt", "تيشرت": "tiʃirt", "سويتشيرت": "switʃirt",
    "بيجامة": "biʒaːma", "بيجامه": "biʒaːma", "جيلي": "ʒiːli", "جاكوزي": "ʒakuːzi",
    "لاب": "lab", "كافيتريا": "kafitirja", "كافتيريا": "kafitirja", "كونسيلر": "konsilar",
    "فيسبا": "vespa", "بليزر": "blejzar", "سنترال": "sintraːl", "كوكاكولا": "kokakola",
    "كوكا كولا": "koka kola", "بسكوت": "baskoːt", "آيس كريم": "ʔajs kriːm", "ايس كريم": "ʔajs kriːm",
    "أيس كريم": "ʔajs kriːm", "كب كيك": "kab keːk", "كاب كيك": "kab keːk", "دونات": "donat",
    "بانيه": "baneːh", "استربس": "stribs", "ستربس": "stribs", "ميكب": "mejkab", "ميكاب": "mejkab",
    "ميك اب": "mejk ʔab", "روج": "ruːʒ", "كومباوند": "kombawnd", "كمباوند": "kombawnd",
    "جاراج": "ɡaraːʒ", "اوفر": "ʔofar", "أوفر": "ʔofar", "كيتو": "kiːto", "بلوك": "blok",
    "نت": "net",
}

