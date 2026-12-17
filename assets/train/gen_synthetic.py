#!/usr/bin/env python3
"""Synthetic text for GlotLID labels of scripts with little or no real text (und_{Script} and the scripts of
small languages). Replaces the uniform random lines of gen_und.py ("randomhumanreadble").

Per script, in this order:
  1. translit: real text of the script's language (or a close one) transliterated into the script, by
     Unicode character names (Brahmic: DEVANAGARI LETTER KA -> KAITHI LETTER KA), by the 22 letters of the
     Semitic alphabet (Syriac Aramaic -> Nabataean, Palmyrene, ...), or by a romanization read from the
     character names (Latin Buginese -> Lontara).
  2. structured: letters of the script only (no symbols), letter frequencies from the label's real lines
     when it has any (else a Zipf law over a fixed order), combining marks only after a base letter,
     word lengths like real text, the script's own punctuation at line ends and its digits rarely; no spaces
     for large logographic inventories.
Lines from 1 and 2 are mixed (--translit-share of the lines from 1 when a source is set and maps well).

  python gen_synthetic.py --ucd data/unicode --corpus CORPUS/data --scripts Kthi Jurc --out OUT --seed 0
"""
import argparse
import collections
import glob
import json
import math
import os
import random
import re

# script -> (mechanism, source labels). Sources are labels of the corpus; their generated files are skipped.
SOURCES = {
    "Kthi": ("brahmic", ["bho_Deva"]),
    "Modi": ("brahmic", ["mar_Deva"]),
    "Tirh": ("brahmic", ["mai_Deva"]),
    "Takr": ("brahmic", ["doi_Deva"]),
    "Dogr": ("brahmic", ["doi_Deva"]),
    "Shrd": ("brahmic", ["san_Deva"]),
    "Sidd": ("brahmic", ["san_Deva"]),
    "Nand": ("brahmic", ["san_Deva"]),
    "Gran": ("brahmic", ["san_Deva"]),
    "Bhks": ("brahmic", ["san_Deva"]),
    "Khar": ("brahmic", ["san_Deva"]),
    "Mahj": ("brahmic", ["hin_Deva"]),
    "Khoj": ("brahmic", ["snd_Deva"]),
    "Sind": ("brahmic", ["snd_Deva"]),
    "Tutg": ("brahmic", ["tcy_Knda"]),
    "Gukh": ("brahmic", ["gvr_Deva"]),
    "Tols": ("alphabet", ["kru_Deva"]),  # Tolong Siki: consonants without inherent vowel
    "Marc": ("brahmic", ["bod_Tibt"]),
    "Kawi": ("brahmic", ["jav_Java"]),
    "Bugi": ("roman", ["bug_Latn"]),
    "Batk": ("roman", ["bbc_Latn", "btx_Latn"]),
    "Tagb": ("roman", ["tbw_Latn"]),
    "Nbat": ("semitic", ["arc_Armi", "aii_Syrc"]),  # Imperial Aramaic first, Neo-Aramaic fills
    "Palm": ("semitic", ["arc_Armi", "aii_Syrc"]),
    "Hatr": ("semitic", ["arc_Armi", "aii_Syrc"]),
    "Elym": ("semitic", ["arc_Armi", "aii_Syrc"]),
    "Armi": ("semitic", ["aii_Syrc"]),
    "Samr": ("semitic", ["heb_Hebr"]),  # Samaritan Hebrew
    "Mani": ("semitic", ["pal_Phli", "pal_Phlp", "aii_Syrc"]),  # Middle Persian first
    "Prti": ("semitic", ["aii_Syrc"]),
    "Phli": ("semitic", ["aii_Syrc"]),
    "Phlp": ("semitic", ["aii_Syrc"]),
    "Phnx": ("semitic", ["heb_Hebr"]),
    "Ugar": ("semitic", ["heb_Hebr"]),
    "Sogd": ("semitic", ["aii_Syrc"]),
    "Sogo": ("semitic", ["aii_Syrc"]),
    "Chrs": ("semitic", ["aii_Syrc"]),
    "Narb": ("brahmic", ["arb_Arab"]),  # Old North Arabian letters carry the Arabic letter names
    "Glag": ("table", ["chu_Cyrl"]),
    "Elba": ("latin", ["als_Latn"]),
    "Todr": ("latin", ["als_Latn"]),
    "Vith": ("latin", ["als_Latn"]),
    "Wcho": ("latin", ["nnp_Latn"]),
    "Sora": ("latin", ["srb_Latn"]),
    "Tnsa": ("latin", ["nst_Latn"]),
    "Bass": ("latin", ["bsq_Latn"]),
    "Adlm": ("latin", ["fuf_Latn"]),
    "Osma": ("latin", ["som_Latn"]),
    "Nagm": ("latin", ["unr_Deva"]),
    "Onao": ("latin", ["unr_Deva"]),  # Ol Onal, for Bhumij (a Mundari variety)
    "Sunu": ("latin", ["suz_Deva"]),
    "Rohg": ("latin", ["rhg_Latn"]),  # vowels are letters (VOWEL A)
    "Buhd": ("roman", ["bku_Latn"]),
    "Hano": ("roman", ["hnn_Latn"]),
    "Rjng": ("roman", ["rej_Latn"]),
    "Maka": ("roman", ["mak_Latn"]),
    "Gara": ("roman", ["wol_Latn"]),
    "Ogam": ("latin", ["gle_Latn"]),  # Primitive/Old Irish: Modern Irish is the closest text we have
    "Sarb": ("arabic", ["arb_Arab"]),  # Sabaean: Arabic letters map one to one
}
# Latin keys of letters whose names are not their sound (the rest is read from the names)
KEYS = {
    "Adlm": {"ALIF": "a", "DAALI": "d", "LAAM": "l", "MIIM": "m", "BA": "b", "SINNYIIYHE": "s", "PE": "p", "BHE": "ɓ",
             "RA": "r", "E": "e", "FA": "f", "I": "i", "O": "o", "DHA": "ɗ", "YHE": "ƴ", "WAW": "w", "NUN": "n", "KAF": "k",
             "YA": "y", "U": "u", "JIIM": "j", "CHI": "c", "HA": "h", "QAAF": "q", "GA": "g", "NYA": "ñ", "TU": "t",
             "NHA": "ŋ", "VA": "v", "KHA": "x", "GBE": "gb", "ZAL": "z", "KPO": "kp", "SHA": "sh"},
    "Ogam": {"BEITH": "b", "LUIS": "l", "FEARN": "f", "SAIL": "s", "NION": "n", "UATH": "h", "DAIR": "d", "TINNE": "t",
             "COLL": "c", "CEIRT": "q", "MUIN": "m", "GORT": "g", "NGEADAL": "ng", "STRAIF": "z", "RUIS": "r",
             "AILM": "a", "ONN": "o", "UR": "u", "EADHADH": "e", "IODHADH": "i", "EABHADH": "ea", "OR": "oi",
             "UILLEANN": "ui", "IFIN": "ia", "EAMHANCHOLL": "ae", "PEITH": "p"},
    "Osma": {"ALEF": "'", "DEEL": "d", "SHIIN": "sh", "CAYN": "c", "QAAF": "q", "KAAF": "k", "LAAN": "l", "MIIN": "m",
             "NUUN": "n", "WAW": "w", "XA": "x", "KHA": "kh", "DHA": "dh", "AA": "aa", "EE": "ee", "OO": "oo"},
}
# Church Slavonic Cyrillic -> Glagolitic, by the letter names
GLAG = {"A": "AZU", "BE": "BUKY", "VE": "VEDE", "GHE": "GLAGOLI", "DE": "DOBRO", "IE": "YESTU", "UKRAINIAN IE": "YESTU",
        "IOTIFIED E": "YESTU", "ZHE": "ZHIVETE", "DZE": "DZELO", "ZE": "ZEMLJA", "I": "IZHE", "SHORT I": "IZHE",
        "BYELORUSSIAN-UKRAINIAN I": "I", "YI": "I", "KA": "KAKO", "EL": "LJUDIJE", "EM": "MYSLITE", "EN": "NASHI",
        "O": "ONU", "PE": "POKOJI", "ER": "RITSI", "ES": "SLOVO", "TE": "TVRIDO", "U": "UKU", "UK": "UKU",
        "MONOGRAPH UK": "UKU", "EF": "FRITU", "HA": "HERU", "OMEGA": "OTU", "ROUND OMEGA": "OTU", "OT": "OTU",
        "SHCHA": "SHTA", "TSE": "TSI", "CHE": "CHRIVI", "SHA": "SHA", "HARD SIGN": "YERU", "YERU": "YERU",
        "YERU WITH BACK YER": "YERU", "SOFT SIGN": "YERI", "YAT": "YATI", "IOTIFIED A": "YATI", "YU": "YU",
        "LITTLE YUS": "SMALL YUS", "IOTIFIED LITTLE YUS": "IOTATED SMALL YUS", "BIG YUS": "BIG YUS",
        "IOTIFIED BIG YUS": "IOTATED BIG YUS", "FITA": "FITA", "IZHITSA": "IZHITSA"}

# Arabic letter -> Old South Arabian letter (Sabaean s1 = SHIN for sin, s2 = SAT for shin)
ARB_SARB = {"ALEF": "ALEF", "ALEF WITH HAMZA ABOVE": "ALEF", "ALEF WITH HAMZA BELOW": "ALEF", "ALEF WITH MADDA ABOVE": "ALEF",
            "HAMZA": "ALEF", "WAW WITH HAMZA ABOVE": "WAW", "YEH WITH HAMZA ABOVE": "YODH", "BEH": "BETH", "TEH": "TAW",
            "TEH MARBUTA": "TAW", "THEH": "THAW", "JEEM": "GIMEL", "HAH": "HETH", "KHAH": "KHETH", "DAL": "DALETH",
            "THAL": "DHALETH", "REH": "RESH", "ZAIN": "ZAYN", "SEEN": "SHIN", "SHEEN": "SAT", "SAD": "SADHE",
            "DAD": "DHADHE", "TAH": "TETH", "ZAH": "THETH", "AIN": "AYN", "GHAIN": "GHAYN", "FEH": "FE", "QAF": "QOPH",
            "KAF": "KAPH", "LAM": "LAMEDH", "MEEM": "MEM", "NOON": "NUN", "HEH": "HE", "WAW": "WAW", "YEH": "YODH",
            "ALEF MAKSURA": "YODH"}

# scripts whose real text separates words with a sign of its own instead of a space
WORDSEP = {"Samr": "\u2e31", "Khoj": "\U0001123a", "Sarb": "\U00010a7d", "Bhks": "\U00011c43", "Xpeo": "\U000103d0",
           "Ugar": "\U0001039f"}

# written without spaces between words
LOGOGRAPHIC = {"Hani", "Tang", "Kits", "Jurc", "Nshu", "Xsux", "Egyp", "Hluw", "Pcun", "Maya"}

SEMITIC = [  # the 22 letters, each with the names Unicode uses for it in different scripts
    ("ALEPH", "ALAPH ALAF ALEF ALPA ALF"), ("BETH", "BET BIT BETA"), ("GIMEL", "GAMAL GAMAN GIMAL GIML GAMLA GAML"),
    ("DALETH", "DALAT DALET DALATH DAALAT DALT DELTA DELT"), ("HE", "HEH HAY HO"), ("WAW", "VAV BAA WAAW WO WAU"),
    ("ZAYIN", "ZAIN ZEN ZAY ZETA ZAI"), ("HETH", "HET KHETH IT HOTA"), ("TETH", "TET TIT"), ("YODH", "YOD YUDH YUT"),
    ("KAPH", "KAF KAAF"), ("LAMEDH", "LAMED LAMADH LABAT LAMDA LAMD"), ("MEM", "MIM"), ("NUN", ""),
    ("SAMEKH", "SEMKATH SINGAAT SIMAT SAMKA SEMK"), ("AYIN", "AIN E IN"), ("PE", "FI PEH PU"), ("SADHE", "TSADI SADE"),
    ("QOPH", "QOF QUF QAPH QUP QOPA"), ("RESH", "RISH RASHA ROSH"), ("SHIN", "SHAN THANNA"), ("TAW", "TAV TAAF TAF TO TAU")]


def load_ucd(d):
    names, gc = {}, {}
    first = None
    for line in open(os.path.join(d, "UnicodeData.txt"), encoding="utf-8"):
        f = line.split(";")
        cp, name, cat = int(f[0], 16), f[1], f[2]
        if name.endswith(", First>"):
            first = cp
            continue
        if name.endswith(", Last>"):
            base = name[1:-7]
            for c in range(first, cp + 1):
                names[c], gc[c] = "%s-%X" % (base.upper(), c), cat
            continue
        names[cp], gc[cp] = name, cat
    long2code = {}
    for line in open(os.path.join(d, "PropertyValueAliases.txt"), encoding="utf-8"):
        f = [x.strip() for x in line.split("#")[0].split(";")]
        if len(f) >= 3 and f[0] == "sc":
            long2code[f[2]] = f[1]
    script = {}
    for line in open(os.path.join(d, "Scripts.txt"), encoding="utf-8"):
        line = line.split("#")[0].strip()
        if not line:
            continue
        r, s = [x.strip() for x in line.split(";")]
        a, _, b = r.partition("..")
        for c in range(int(a, 16), int(b or a, 16) + 1):
            script[c] = long2code[s]
    ext = collections.defaultdict(set)
    for line in open(os.path.join(d, "ScriptExtensions.txt"), encoding="utf-8"):
        line = line.split("#")[0].strip()
        if not line:
            continue
        r, s = [x.strip() for x in line.split(";")]
        a, _, b = r.partition("..")
        for c in range(int(a, 16), int(b or a, 16) + 1):
            ext[c] |= set(s.split())
    return names, gc, script, ext


class Inventory:
    def __init__(self, s, ucd):
        names, gc, script, ext = ucd
        cps = [c for c, x in script.items() if x == s]
        self.s = s
        self.name = {c: names[c] for c in cps if c in names}
        cat = {c: gc[c] for c in self.name}
        # historic sign lists (Bamum phases) are not in running text
        self.bases = [c for c in self.name if cat[c] in ("Lo", "Lu", "Ll", "Lt") and "PHASE-" not in self.name[c]]
        if not self.bases:  # number systems (Proto-Cuneiform): their signs are the text
            self.bases = [c for c in self.name if cat[c] in ("Nl", "No", "So")]
        self.lower = [c for c in self.bases if cat[c] == "Ll"]
        self.upper = {}
        for c in self.bases:
            if cat[c] == "Lu":
                lo = self.name[c].replace("CAPITAL", "SMALL")
                for d in self.lower:
                    if self.name[d] == lo:
                        self.upper[d] = c
        self.marks = [c for c in self.name if cat[c] in ("Mn", "Mc") and "VARIATION" not in self.name[c]]
        self.virama = [c for c in self.marks if re.search(r"VIRAMA|KILLER|PAMUDPOD|PANGOLAT|HALANTA", self.name[c])]
        self.vsigns = [c for c in self.marks if "VOWEL SIGN" in self.name[c]]
        self.digits = [c for c in self.name if cat[c] == "Nd"]
        own_p = [c for c in self.name if cat[c].startswith("P")]
        com_p = [c for c, e in ext.items() if s in e and gc.get(c, "").startswith("P")]
        self.punct = own_p + com_p
        for c in com_p:
            self.name.setdefault(c, names.get(c, ""))
        self.prefix = os.path.commonprefix([self.name[c] for c in self.bases]).strip()
        if not self.prefix.endswith(("LETTER", "SYLLABLE", "CHARACTER", "IDEOGRAPH")):
            self.prefix = " ".join(self.prefix.split()[:-1]) if " " in self.prefix else self.prefix
        self.logographic = s in LOGOGRAPHIC
        self.by_rest = {}
        for c, n in self.name.items():
            self.by_rest.setdefault(rest_of(n), c)

    def full_stop(self):
        for key in ("DOUBLE DANDA", "DANDA", "FULL STOP", "PUNCTUATION", "SEPARATOR"):
            for c in self.punct:
                if key in self.name[c]:
                    return chr(c)
        return "."


SCRIPT_WORDS = None  # filled lazily: words that start a character name and name a script


def rest_of(name):
    """The part of a character name after the script: 'KAITHI LETTER KA' -> 'LETTER KA'."""
    for key in (" LETTER ", " VOWEL SIGN ", " SIGN ", " DIGIT ", " DANDA", " DOUBLE DANDA", " CONSONANT SIGN ",
                " LIGATURE ", " SYLLABLE ", " PUNCTUATION ", " ABBREVIATION "):
        i = name.find(key)
        if i >= 0:
            return name[i + 1:]
    return name


def real_lines(corpus, label, limit=200000):
    out = []
    for f in sorted(glob.glob(os.path.join(corpus, label, "*.txt"))):
        b = os.path.basename(f)
        if "random" in b or "synthetic" in b:
            continue
        for line in open(f, encoding="utf-8", errors="replace"):
            line = line.strip()
            if line:
                out.append(line)
            if len(out) >= limit:
                return out
    return out


# ---------- 1. transliteration ----------

NEAR = {"SHA": ["SSA", "SA"], "SSA": ["SHA", "SA"], "NNA": ["NA"], "TTA": ["TA"], "TTHA": ["THA"],
        "DDA": ["DA"], "DDHA": ["DHA"], "LLA": ["LA"], "LLLA": ["LLA", "LA"], "RRA": ["DDA", "RA"], "RHA": ["DDHA", "RA"],
        "YYA": ["YA"], "NYA": ["NA"], "NNNA": ["NNA", "NA"], "VA": ["BA", "WA"], "BA": ["VA", "WA"], "WA": ["VA", "BA"],
        "KHHA": ["KHA"], "GHHA": ["GHA", "GA"], "ZA": ["JA"], "FA": ["PHA"], "QA": ["KA"], "JJA": ["JA"],
        "II": ["I"], "UU": ["U"], "AI": ["E"], "AU": ["O"], "EE": ["E"], "OO": ["O"], "AA": ["A"],
        "VOCALIC R": ["R", "RI"], "VOCALIC RR": ["VOCALIC R", "R"], "VOCALIC L": ["L"], "CANDRA E": ["E"],
        "CANDRA O": ["O"], "SHORT E": ["E"], "SHORT O": ["O"], "CANDRA A": ["A"],
        "SEEN": ["ES-1", "ES-3"], "JEEM": ["GEEM"], "ALEF WASLA": ["ALEF"], "SHEEN": ["ES-2"], "TEH MARBUTA": ["TEH", "HEH"], "ALEF MAKSURA": ["YEH", "ALEF"],
        "E": ["EE"], "O": ["OO"], "YA": ["JA"], "JHA": ["JA"], "DDDHA": ["RHA", "DDHA", "RA"], "NGA": ["NA"]}
DROP = {"SIGN AVAGRAHA", "OM", "SIGN NUKTA", "LETTER HAMZA", "TATWEEL"}


def brahmic_map(src_lines, inv, ucd):
    """Map a Brahmic source script to the target by character names. Returns (map, unmapped letters, letters)."""
    names, gc, script, ext = ucd
    carrier = inv.by_rest.get("LETTER A")
    def find(kind, key):
        for k in [key] + NEAR.get(key, []):
            t = inv.by_rest.get("%s %s" % (kind, k))
            if t is not None:
                return chr(t)
        return None
    def target(c, ch):
        n = names.get(c, "")
        r = rest_of(n)
        if r in DROP or n.endswith(" OM"):
            return ""
        t = inv.by_rest.get(r)
        if t is not None:
            return chr(t)
        cat = gc.get(c, "")
        for kind in ("LETTER", "VOWEL SIGN", "SIGN"):
            if r.startswith(kind + " "):
                key = r[len(kind) + 1:].split(" WITH ")[0]
                x = find(kind, key)
                if x:
                    return x
                if kind == "LETTER" and carrier is not None and find("VOWEL SIGN", key):
                    return chr(carrier) + find("VOWEL SIGN", key)  # independent vowel = carrier + sign
        if inv.s in ext.get(c, ()) or script.get(c) in ("Zyyy", "Zinh") and not cat.startswith("P"):
            return ch
        if cat.startswith("M"):
            return ""  # the target writes no such mark (Mahajani, Kharoshthi long vowels)
        if cat.startswith("P"):
            return inv.full_stop() if "DANDA" in n or "SHAD" in n else " "
        if cat == "Nd":
            return str(int(unicodedata_digit(n)))
        return None
    m, miss, letters = {}, collections.Counter(), 0
    for line in src_lines:
        for ch in line:
            c = ord(ch)
            if ch.isspace() or ch.isascii():
                continue
            if c not in m:
                t = target(c, ch)
                if t is None:
                    miss[c] += 1
                    letters += 1
                    continue
                m[c] = t
            elif c in miss:
                miss[c] += 1
            if gc.get(c, "").startswith("L"):
                letters += 1
    return m, miss, letters


DIGITS = "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE".split()


def unicodedata_digit(name):
    return DIGITS.index(name.split()[-1]) if name.split()[-1] in DIGITS else 0


def to_alphabet(line, inv, ucd):
    """Brahmic text into an alphabet (Tolong Siki): KA -> K A, KI -> K I, K+virama -> K; schwa dropped at word end.
    Returns None when a letter has no counterpart."""
    names, gc = ucd[0], ucd[1]
    def L(key):
        for k in [key] + [x[:-1] if x.endswith("A") and len(x) > 1 else x for x in NEAR.get(key + "A", [])] + NEAR.get(key, []):
            t = inv.by_rest.get("LETTER " + k)
            if t is not None:
                return chr(t)
        return None
    out = []
    chars = list(line)
    for i, ch in enumerate(chars):
        n = names.get(ord(ch), "")
        r = rest_of(n)
        nxt = rest_of(names.get(ord(chars[i + 1]), "")) if i + 1 < len(chars) else ""
        if ch.isspace() or ch.isascii():
            out.append(ch)
        elif r in DROP or "NUKTA" in r or "CANDRABINDU" in r:
            continue
        elif r.startswith("LETTER ") and r.endswith("A") and r not in ("LETTER A", "LETTER AA"):
            c = L(r[7:-1])
            if c is None:
                return None
            out.append(c)
            end = not nxt or not (nxt.startswith(("LETTER", "VOWEL SIGN", "SIGN")) or "VIRAMA" in nxt)
            if not nxt.startswith("VOWEL SIGN") and "VIRAMA" not in nxt and not end:
                out.append(L("A") or "")
        elif r.startswith(("LETTER ", "VOWEL SIGN ")):
            c = L(r.split(" ", 2)[-1] if r.startswith("VOWEL") else r[7:])
            if c is None:
                return None
            out.append(c)
        elif "VIRAMA" in r:
            continue
        elif "ANUSVARA" in r:
            out.append(L("NG") or "")
        elif gc.get(ord(ch), "").startswith("P"):
            out.append(inv.full_stop() if "DANDA" in n else " ")
        elif gc.get(ord(ch), "") == "Nd":
            out.append(str(unicodedata_digit(n)))
        else:
            return None
    return re.sub(r"\s+", " ", "".join(out)).strip()


def deva_roman(line, ucd):
    """Devanagari to a plain Latin reading: KA -> ka (schwa dropped at word end), KI -> ki, K+virama -> k."""
    names = ucd[0]
    out, chars = [], list(line)
    for i, ch in enumerate(chars):
        r = rest_of(names.get(ord(ch), ""))
        nxt = rest_of(names.get(ord(chars[i + 1]), "")) if i + 1 < len(chars) else ""
        if ch.isspace() or ch.isascii():
            out.append(ch.lower())
        elif r.startswith("LETTER ") and r.endswith("A") and r not in ("LETTER A", "LETTER AA"):
            out.append(r[7:-1].lower().replace("vocalic r", "ri"))
            if not nxt.startswith("VOWEL SIGN") and "VIRAMA" not in nxt and nxt.startswith(("LETTER", "SIGN")):
                out.append("a")
        elif r.startswith("VOWEL SIGN ") or r.startswith("LETTER "):
            out.append(r.split(" ", 2)[-1].lower().replace("vocalic r", "ri"))
        elif "ANUSVARA" in r:
            out.append("ng")
        elif ucd[1].get(ord(ch), "").startswith("P"):
            out.append(" ")
    return "".join(out)


def latin_keys(inv):
    """Latin key -> letter of an alphabet, from the letter names (BA -> b, Ol Onal AB -> b, Sora SAH -> s)."""
    over = KEYS.get(inv.s, {})
    keys = {}
    vowels = {"a", "e", "i", "o", "u", "aa", "ee", "ii", "oo", "uu", "ai", "au", "ei", "ou", "y", "ae", "oe", "ue"}
    for c in sorted(inv.bases, key=lambda c: "CAPITAL" in inv.name[c]):
        n = inv.name[c]
        if " VOWEL " in n and " SIGN " not in n:
            t = n.split(" VOWEL ", 1)[1].lower()
            if t.isalpha():
                keys.setdefault(t, chr(c))
            continue
        if " LETTER " not in n:
            continue
        t = n.split(" LETTER ", 1)[1]
        if t in over:
            keys.setdefault(over[t], chr(c))
            continue
        if " " in t or not t.replace("-", "").isalpha():
            continue
        t = t.lower()
        if t in vowels:
            k = t
        elif t[0] in "aeiou" and len(t) > 1 and t[1] not in "aeiou":
            k = t[1:]
        elif len(t) > 2 and t.endswith(("ah", "eh")):
            k = t[:-2]
        elif len(t) > 1 and t.endswith(("a", "e")) and t[-2] not in "aeiou":
            k = t[:-1]
        else:
            k = t
        keys.setdefault(k, chr(c))
    return keys


def latin_encode(text, keys, upper):
    import unicodedata
    t = unicodedata.normalize("NFD", text.lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = unicodedata.normalize("NFC", t)
    out, miss, i, L = [], 0, 0, max(len(k) for k in keys)
    while i < len(t):
        if t[i].isspace():
            out.append(" ")
            i += 1
            continue
        for n in range(L, 0, -1):
            if t[i:i + n] in keys:
                out.append(keys[t[i:i + n]])
                i += n
                break
        else:
            if t[i].isalpha():
                miss += 1
            i += 1
    s = re.sub(r"\s+", " ", "".join(out)).strip()
    if s and upper:
        s = chr(upper.get(ord(s[0]), ord(s[0]))) + s[1:]
    return s, miss


def glag_map(inv, ucd):
    names = ucd[0]
    tgt = {n: chr(c) for c, n in inv.name.items()}
    m = {}
    for c, n in names.items():
        if not n.startswith("CYRILLIC ") or " LETTER " not in n:
            continue
        case, _, tail = n[9:].partition(" LETTER ")
        g = GLAG.get(tail)
        if g:
            t = tgt.get("GLAGOLITIC %s LETTER %s" % (case, g))
            if t:
                m[c] = t
    return m


def own_words(real, inv):
    bset = set(inv.bases) | set(inv.marks)
    cnt = collections.Counter()
    for line in real:
        for w in line.split():
            w = w.strip("-.,;:()[]")
            if w and all(ord(ch) in bset for ch in w):
                cnt[w] += 1
    return cnt


def semitic_map(src_lines, inv, ucd):
    names = ucd[0]
    idx = {}
    for i, (canon, alt) in enumerate(SEMITIC):
        for w in [canon] + alt.split():
            idx[w] = i
    def letter_index(name, source=False):
        if "LETTER" not in name or "SMALL" in name or "FINAL" in name and not source:
            return None
        w = name.split("LETTER", 1)[1].replace("FINAL ", "").split()
        return idx.get(w[0]) if w else None
    target = {}
    for c in inv.bases:
        n = inv.name[c]
        if "LETTER" in n and "-" in n.split("LETTER", 1)[1]:
            for part in n.split("LETTER", 1)[1].split()[0].split("-"):
                i = idx.get(part)
                if i is not None and i not in target:
                    target[i] = chr(c)
            continue
        i = letter_index(n)
        if i is not None and i not in target:
            target[i] = chr(c)
    m, miss = {}, collections.Counter()
    for line in src_lines[:20000]:
        for ch in line:
            c = ord(ch)
            if ch.isspace() or c in m:
                continue
            i = letter_index(names.get(c, ""), source=True)
            if i is not None and i in target:
                m[c] = target[i]
            elif ucd[1].get(c, "").startswith("M"):
                m[c] = ""  # Syriac vowel points
            elif i is not None:
                miss[c] += 1
                m[c] = ""
    return m, miss, len(target)


def roman_table(inv):
    cons, vow, vsign = {}, {}, {}
    for c in sorted(inv.bases, key=lambda c: "CAPITAL" in inv.name[c]):
        n = inv.name[c]
        if "VOWEL SIGN " in n:
            r = n.split("VOWEL SIGN ", 1)[1].lower()
            if r.isalpha() and len(r) <= 2:
                vsign.setdefault(r[0], chr(c))
            continue
        if " LETTER " not in n:
            continue
        r = n.split(" LETTER ", 1)[1]
        if " " in r or not r.isalpha():
            continue
        r = r.lower()
        if r in ("a", "i", "u", "e", "o"):
            vow.setdefault(r, chr(c))
        elif r.endswith("a"):
            cons.setdefault(r[:-1], chr(c))
    for c in inv.vsigns:
        r = inv.name[c].split("VOWEL SIGN ", 1)[1].lower()
        if r.isalpha() and len(r) <= 2:
            vsign.setdefault(r[0], chr(c))
    vir = chr(inv.virama[0]) if inv.virama else ""
    return cons, vow, vsign, vir


def romanize_to(line, tab):
    cons, vow, vsign, vir = tab
    out = []
    for word in line.lower().split():
        w = re.sub(r"[^a-z]", "", word.replace("é", "e").replace("è", "e"))
        i, res = 0, []
        while i < len(w):
            for L in (3, 2, 1, 0):
                if L and w[i:i + L] in cons:
                    break
            if L:
                c = cons[w[i:i + L]]
                i += L
                if i < len(w) and w[i] in "aiueo":
                    v = w[i]
                    i += 1
                    res.append(c + ("" if v == "a" else vsign.get(v, vsign.get("i" if v == "e" else "u", ""))))
                else:
                    res.append(c + vir)  # coda: killer if the script has one, else dropped vowel
            elif w[i] in "aiueo":
                v = w[i]
                i += 1
                res.append(vow.get(v) or (vow.get("a", "") + vsign.get(v, "")))
            else:
                i += 1
        if res:
            out.append("".join(res))
    return " ".join(out)


# ---------- 2. structured synthetic ----------

class Structured:
    def __init__(self, inv, real, rng):
        self.inv, self.rng = inv, rng
        order = list(inv.lower or inv.bases)
        rng.shuffle(order)
        zipf = {c: 1.0 / (r + 1) for r, c in enumerate(order)}
        cnt = collections.Counter()
        words, nbase, nmark = [], 0, 0
        bset, mset = set(inv.bases), set(inv.marks)
        allowed = bset | mset
        for line in real:
            ws = line.split()
            for w in ws if len(ws) >= 3 else []:
                b = sum(1 for ch in w if ord(ch) in bset)
                if b:
                    words.append(b)
            for ch in line:
                c = ord(ch)
                if c in allowed:
                    cnt[c] += 1
                    if c in mset:
                        nmark += 1
                    else:
                        nbase += 1
        tot_z = sum(zipf.values())
        base_cnt = sum(v for c, v in cnt.items() if c not in mset)
        w_real = 0.8 if base_cnt >= 300 else (0.5 if base_cnt >= 50 else 0.0)
        self.weights = {}
        for c in order:
            p = (1 - w_real) * zipf[c] / tot_z + (w_real * cnt[c] / base_cnt if base_cnt else 0)
            self.weights[c] = p
        self.bl, self.bw = list(self.weights), list(self.weights.values())
        mk = [c for c in inv.marks if c not in inv.virama]
        mcnt = {c: cnt[c] + 0.5 for c in mk}
        self.ml, self.mw = mk, [mcnt[c] for c in mk]
        if nbase >= 300:
            self.p_mark = min(0.8, nmark / nbase)
        else:
            self.p_mark = 0.45 if inv.vsigns else (0.08 if mk else 0.0)
        self.p_vir = 0.08 if inv.virama else 0.0
        self.mean_len = (sum(words) / len(words)) if len(words) >= 30 else 4.0
        self.stop = inv.full_stop()

    def word(self):
        rng = self.rng
        n = max(1, min(14, int(round(rng.gammavariate(2.0, self.mean_len / 2.0)))))
        out = []
        for i in range(n):
            out.append(chr(rng.choices(self.bl, self.bw)[0]))
            if self.ml and rng.random() < self.p_mark:
                out.append(chr(rng.choices(self.ml, self.mw)[0]))
            elif self.p_vir and i < n - 1 and rng.random() < self.p_vir:
                out.append(chr(self.inv.virama[0]))
        return "".join(out)

    def line(self):
        rng, inv = self.rng, self.inv
        if inv.logographic:
            n = rng.randint(4, 40)
            s = "".join(chr(rng.choices(self.bl, self.bw)[0]) for _ in range(n))
            return s + (self.stop if rng.random() < 0.5 else "")
        k = rng.randint(2, 18)
        ws = []
        for _ in range(k):
            if inv.digits and rng.random() < 0.02:
                ws.append("".join(chr(rng.choice(inv.digits)) for _ in range(rng.randint(1, 4))))
            else:
                ws.append(self.word())
        if inv.upper and ws and rng.random() < 0.8:
            f = ws[0]
            ws[0] = chr(inv.upper.get(ord(f[0]), ord(f[0]))) + f[1:]
        s = " ".join(ws)
        if rng.random() < 0.6:
            s += self.stop
        return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ucd", required=True)
    ap.add_argument("--corpus", required=True, help="the data/ folder of the GlotLID corpus")
    ap.add_argument("--labels", nargs="+", required=True, help="labels such as und_Kthi hlu_Hluw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lines", type=int, default=10000)
    ap.add_argument("--translit-share", type=float, default=0.7)
    ap.add_argument("--min-map", type=float, default=0.97, help="share of source letters that must map")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ucd = load_ucd(a.ucd)
    report = {}
    for label in a.labels:
        s = label.split("_")[1]
        rng = random.Random("%d-%s" % (a.seed, label))
        inv = Inventory(s, ucd)
        real = real_lines(a.corpus, label)
        st = Structured(inv, real, rng)
        info = {"bases": len(inv.bases), "marks": len(inv.marks), "real_lines": len(real),
                "p_mark": round(st.p_mark, 3), "mean_word": round(st.mean_len, 2), "logographic": inv.logographic}
        trans = []
        mech, srcs = SOURCES.get(s, (None, []))
        if mech:
            src = []
            for l in srcs:
                src += real_lines(a.corpus, l, 100000)
            rng.shuffle(src)
            if mech == "brahmic":
                m, miss, letters = brahmic_map(src[:30000], inv, ucd)
                ok = 1 - sum(miss.values()) / max(1, letters)
                info["map"] = round(ok, 4)
                info["unmapped"] = ["%s %d" % (ucd[0].get(c, "?"), n) for c, n in miss.most_common(8)]
                if ok >= a.min_map:
                    for line in src:
                        if any(ord(ch) in miss for ch in line):
                            continue
                        t = "".join(m.get(ord(ch), ch) for ch in line)
                        if any(ord(ch) > 127 and not ch.isspace() and ucd[2].get(ord(ch)) not in (s, "Zyyy", "Zinh")
                               for ch in t):
                            continue
                        trans.append(re.sub(r"\s+", " ", t).strip())
                        if len(trans) >= a.lines:
                            break
            elif mech == "alphabet":
                bad = 0
                for line in src:
                    t = to_alphabet(line, inv, ucd)
                    if t is None:
                        bad += 1
                        continue
                    if len(t) >= 3:
                        trans.append(t)
                    if len(trans) >= a.lines:
                        break
                info["map"] = round(len(trans) / max(1, len(trans) + bad), 4)
            elif mech == "semitic":
                m, miss, nt = semitic_map(src, inv, ucd)
                info["letters_found"] = nt
                info["unmapped"] = ["%s %d" % (ucd[0].get(c, "?"), n) for c, n in miss.most_common(8)]
                if nt >= 17:
                    for line in src:
                        t = "".join(m.get(ord(ch), ch if ch == " " else "") for ch in line)
                        t = re.sub(r"\s+", " ", t).strip()
                        if len(t) >= 3:
                            trans.append(t)
                        if len(trans) >= a.lines:
                            break
            elif mech == "latin":
                keys = latin_keys(inv)
                info["keys"] = len(keys)
                miss_all = letters = 0
                for line in src:
                    if line and ucd[2].get(ord(next((c for c in line if not c.isspace()), " "))) == "Deva":
                        line = deva_roman(line, ucd)
                    t, miss = latin_encode(line, keys, inv.upper)
                    n = sum(ch.isalpha() for ch in line)
                    letters += n
                    miss_all += miss
                    if n and miss / n <= 0.05 and len(t) >= 3:
                        trans.append(t)
                    if len(trans) >= a.lines:
                        break
                info["map"] = round(1 - miss_all / max(1, letters), 4)
            elif mech == "arabic":
                tgt = {inv.name[c].split(" LETTER ", 1)[1]: chr(c) for c in inv.bases if " LETTER " in inv.name[c]}
                m = {}
                for c, n in ucd[0].items():
                    if n.startswith("ARABIC LETTER ") and ARB_SARB.get(n[14:]) in tgt:
                        m[c] = tgt[ARB_SARB[n[14:]]]
                info["keys"] = len(set(m.values()))
                for line in src:
                    if any(ucd[2].get(ord(ch)) == "Arab" and ch.isalpha() and ord(ch) not in m for ch in line):
                        continue
                    t = "".join(m.get(ord(ch), " " if ch.isspace() else "") for ch in line)
                    t = re.sub(r"\s+", " ", t).strip()
                    if len(t) >= 3:
                        trans.append(t)
                    if len(trans) >= a.lines:
                        break
            elif mech == "table":
                m = glag_map(inv, ucd)
                info["keys"] = len(m)
                for line in src:
                    if any(ch.isalpha() and ord(ch) not in m for ch in line):
                        continue
                    t = "".join(m.get(ord(ch), ch if ch.isspace() or ch in ".,;:" else "") for ch in line)
                    t = re.sub(r"\s+", " ", t).strip()
                    if len(t) >= 3:
                        trans.append(t)
                    if len(trans) >= a.lines:
                        break
            elif mech == "roman":
                tab = roman_table(inv)
                info["roman"] = {"cons": len(tab[0]), "vow": len(tab[1]), "vsign": sorted(tab[2])}
                if len(tab[0]) >= 12:
                    for line in src:
                        t = romanize_to(line, tab)
                        if len(t) >= 3:
                            trans.append(t)
                        if len(trans) >= a.lines:
                            break
        words = own_words(real, inv) if not label.startswith("und_") else collections.Counter()
        use_words = len(words) >= 30
        share_tr = a.translit_share - (0.1 if use_words else 0.0)
        n_tr = min(len(trans), int(round(a.lines * share_tr))) if trans else 0
        n_w = int(round(a.lines * (0.25 if n_tr else 0.6))) if use_words else 0
        parts = ([mech] if n_tr else []) + (["words"] if n_w else []) + ["structured"]
        info["mechanism"] = "+".join(parts)
        info["translit_lines"], info["word_lines"], info["own_words"] = n_tr, n_w, len(words)
        wl, ww = list(words), [v ** 0.7 for v in words.values()]
        def word_line():
            k = rng.randint(2, 14) if not inv.logographic else rng.randint(2, 8)
            return ("" if inv.logographic else " ").join(rng.choices(wl, ww, k=k)) + (st.stop if rng.random() < 0.5 else "")
        lines = trans[:n_tr] + [word_line() for _ in range(n_w)] + [st.line() for _ in range(a.lines - n_tr - n_w)]
        rng.shuffle(lines)
        if s in WORDSEP:
            lines = [line.replace(" ", WORDSEP[s]) for line in lines]
            info["word_sep"] = "U+%04X" % ord(WORDSEP[s])
        os.makedirs(os.path.join(a.out, label), exist_ok=True)
        with open(os.path.join(a.out, label, "%s_synthetic+und.txt" % label), "w", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")
        report[label] = info
        print(label, json.dumps(info, ensure_ascii=False))
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
