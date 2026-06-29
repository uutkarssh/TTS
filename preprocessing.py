"""
src/preprocessing.py
====================
Text preprocessing pipeline for bilingual (English + Hindi) TTS.

Responsibilities
----------------
1. Per-token / per-sentence script detection (Devanagari vs Latin).
2. Text normalization:
   - Number expansion (integers, decimals, ordinals, years, currency).
   - Abbreviation expansion (Mr., Dr., कि., मि., etc.).
   - Date / time / unit normalization in both languages.
3. Romanization / transliteration when needed (Devanagari → IAST/ISO).
4. Phonemization:
   - English: epitran `eng-Latn` (IPA).
   - Hindi:   epitran `hin-Deva` (IPA).
5. Code-switch handling: tag spans, phonemize each with the right backend,
   merge with explicit language tokens so XTTS-v2's multilingual decoder
   knows which acoustic space to drop into.

License of dependencies: langdetect (MIT), indic-nlp-library (MIT),
epitran (MIT), num2words (MIT), regex (Apache-2.0).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Tuple

import regex  # Unicode-aware regex
from num2words import num2words

# ---------------------------------------------------------------------
# Optional imports — kept lazy so the module imports cleanly even if a
# heavyweight dependency is missing (e.g. epitran requires espeak on Linux).
# ---------------------------------------------------------------------
try:
    import epitran
    _EPITRAN_EN = epitran.Epitran("eng-Latn")
    _EPITRAN_HI = epitran.Epitran("hin-Deva")
    _HAVE_EPITRAN = True
except Exception:  # pragma: no cover
    _EPITRAN_EN = _EPITRAN_HI = None
    _HAVE_EPITRAN = False

try:
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
    from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator
    _HI_NORMALIZER = IndicNormalizerFactory().get_normalizer("hi")
    _HAVE_INDICNLP = True
except Exception:  # pragma: no cover
    _HI_NORMALIZER = None
    _HAVE_INDICNLP = False

try:
    from langdetect import detect as _langdetect_detect
    _HAVE_LANGDETECT = True
except Exception:
    _HAVE_LANGDETECT = False


# =====================================================================
# 1. Script / language detection
# =====================================================================

# Unicode ranges we care about
_DEVANAGARI_RE = regex.compile(r"[\u0900-\u097F]+")
_LATIN_RE = regex.compile(r"[A-Za-z]+")
_DIGIT_RE = regex.compile(r"\d+([.,]\d+)?")

# Tokens that strongly bias language ID even if their script is ambiguous
_HI_HINTS = {
    "hai", "tha", "thi", "ho", "hain", "kar", "karna", "kya", "kyaa",
    "ka", "ki", "ke", "ko", "mein", "mera", "meri", "tum", "aap",
    "namaste", "dhanyavaad", "shukriya", "achha", "theek", "ab",
}
_EN_HINTS = {
    "the", "is", "are", "was", "were", "you", "i", "we", "they",
    "meeting", "schedule", "project", "team", "please", "thank",
    "hello", "ok", "okay", "yes", "no", "what", "how",
}


@dataclass
class Span:
    text: str
    lang: str  # "en" | "hi" | "num" | "other"
    start: int
    end: int


def detect_script_of_token(tok: str) -> str:
    """Return 'hi' (Devanagari), 'en' (Latin), 'num' (digits), or 'other'."""
    if _DEVANAGARI_RE.fullmatch(tok):
        return "hi"
    if _LATIN_RE.fullmatch(tok):
        return "en"
    if _DIGIT_RE.fullmatch(tok):
        return "num"
    return "other"


def detect_language(text: str) -> str:
    """Sentence-level language detection. Returns 'en' | 'hi' | 'mixed'."""
    # Script-count heuristic is fast and robust for code-switched text
    devanagari_chars = len(_DEVANAGARI_RE.findall(text))
    latin_chars = len(_LATIN_RE.findall(text))
    if devanagari_chars == 0 and latin_chars == 0:
        return "other"
    if devanagari_chars > 0 and latin_chars == 0:
        return "hi"
    if latin_chars > 0 and devanagari_chars == 0:
        return "en"
    # Both scripts present
    ratio = devanagari_chars / max(devanagari_chars + latin_chars, 1)
    if 0.1 < ratio < 0.9:
        return "mixed"
    return "hi" if ratio >= 0.5 else "en"


def tag_spans(text: str) -> List[Span]:
    """
    Token-level span tagging for code-switched text.

    Strategy
    --------
    1. Tokenize on whitespace + punctuation (Unicode-aware).
    2. For each token, determine script (hi / en / num / other).
    3. Adjacent tokens of the same language are merged into a single span.
    4. Numeric tokens adopt the language of the *previous* non-numeric span
       (Hindi numbers spelled out in Hindi, English numbers in English).
    """
    # Keep punctuation as its own token so we can re-join cleanly later
    token_re = regex.compile(r"[\p{L}\p{M}]+|\p{N}+([.,]\p{N}+)?|[^\s\p{L}\p{N}]+")
    tokens: List[Tuple[str, int, int]] = []
    for m in token_re.finditer(text):
        tokens.append((m.group(0), m.start(), m.end()))

    spans: List[Span] = []
    last_non_num_lang = "en"
    for tok, start, end in tokens:
        lang = detect_script_of_token(tok)
        if lang == "num":
            lang = last_non_num_lang if last_non_num_lang in ("en", "hi") else "en"
        elif lang == "other":
            # punctuation: attach to the previous span if any
            if spans:
                spans[-1].text += tok
                spans[-1].end = end
                continue
        else:
            last_non_num_lang = lang

        # Merge with previous span if same language
        if spans and spans[-1].lang == lang:
            spans[-1].text += tok
            spans[-1].end = end
        else:
            spans.append(Span(text=tok, lang=lang, start=start, end=end))

    return spans


# =====================================================================
# 2. Text normalization
# =====================================================================

# --- English abbreviation map (extend for your domain) --------------
_EN_ABBREV = {
    "mr.": "mister", "mrs.": "missus", "ms.": "miss",
    "dr.": "doctor", "prof.": "professor", "sr.": "senior",
    "jr.": "junior", "st.": "street", "ave.": "avenue",
    "etc.": "etcetera", " approx.": " approximately",
    "min.": "minute", "max.": "maximum", "avg.": "average",
    "inc.": "incorporated", "ltd.": "limited", "co.": "company",
    "no.": "number", "fig.": "figure", "vol.": "volume",
    "ph.": "phone", "approx": "approximately",
}

# --- Hindi abbreviation map -----------------------------------------
_HI_ABBREV = {
    "डॉ.": "डॉक्टर", "प्रो.": "प्रोफेसर", "श्री": "श्रीमान",
    "श्रीमती": "श्रीमती", "कि.": "किलोमीटर", "मि.": "मीटर",
    "से.": "सेंटीमीटर", "मि.मी.": "मिलीमीटर", "कि.ग्रा.": "किलोग्राम",
    "ग्रा.": "ग्राम", "रु.": "रुपया", "सं.": "संख्या", "पृ.": "पृष्ठ",
    "वि.": "विभाग", "मा.": "माननीय",
}

# --- Regex helpers ---------------------------------------------------
_CURRENCY_MAP = {
    "$": ("dollar", "सेंट"), "€": ("euro", "सेंट"),
    "£": ("pound", "pence"), "₹": ("रुपया", "पैसा"),
    "rs.": ("रुपया", "पैसा"), "inr": ("रुपया", "पैसा"),
    "usd": ("dollar", "सेंट"),
}
_NUMBER_RE = re.compile(r"(?P<sign>-?)(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?")
_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")
_DATE_RE = regex.compile(
    r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b"   # dd/mm/yyyy
)
_TIME_RE = regex.compile(r"\b(\d{1,2}):(\d{2})\s*(am|pm|AM|PM)?\b")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_ORDINAL_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.IGNORECASE)


def _expand_number(match: re.Match, lang: str) -> str:
    sign = "-" if match.group("sign") else ""
    int_str = match.group("int").replace(",", "")
    frac = match.group("frac") or ""
    try:
        n = int(int_str)
    except ValueError:
        return match.group(0)

    if lang == "hi":
        words = num2words(n, lang="hi")
        if frac:
            frac_words = " ".join(num2words(int(d), lang="hi") for d in frac)
            words = f"{words} दशमलव {frac_words}"
        return f"माइनस {words}" if sign else words
    else:
        words = num2words(n, lang="en")
        if frac:
            words = f"{words} point " + " ".join(num2words(int(d), lang="en") for d in frac)
        return f"minus {words}" if sign else words


def _expand_ordinal(match: re.Match, lang: str) -> str:
    n = int(match.group(1))
    if lang == "hi":
        return num2words(n, lang="hi", to="ordinal")
    return num2words(n, lang="en", to="ordinal")


def _expand_year(match: re.Match, lang: str) -> str:
    year = int(match.group(1))
    if lang == "hi":
        return num2words(year, lang="hi")
    # English years are read in pairs: 1999 -> "nineteen ninety-nine"
    if 1100 <= year <= 1999:
        return f"{num2words(year // 100, lang='en')} {num2words(year % 100, lang='en')}"
    return num2words(year, lang="en")


def _expand_date(match: regex.Match, lang: str) -> str:
    d, m, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if lang == "hi":
        months_hi = ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून",
                     "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]
        return f"{d} {months_hi[m-1]} {y}"
    months_en = ["January", "February", "March", "April", "May", "June",
                 "July", "August", "September", "October", "November", "December"]
    return f"{d} {months_en[m-1]} {y}"


def _expand_time(match: regex.Match, lang: str) -> str:
    h, m = int(match.group(1)), int(match.group(2))
    ampm = match.group(3)
    if lang == "hi":
        s = f"{h} बजकर {m} मिनट"
        if ampm:
            s += " रात" if ampm.lower() == "am" else " शाम"
        return s
    s = f"{h} {m:02d}"
    if ampm:
        s += f" {ampm.lower()}"
    return s


def _expand_percent(match: re.Match, lang: str) -> str:
    n = float(match.group(1))
    if lang == "hi":
        return f"{n} प्रतिशत"
    return f"{n} percent"


def _expand_currency(text: str, lang: str) -> str:
    """Expand $100, ₹50, etc. into spoken form."""
    def repl(m: re.Match) -> str:
        sym = m.group("sym").lower()
        n = float(m.group("n"))
        unit, _ = _CURRENCY_MAP.get(sym, (sym, ""))
        if lang == "hi":
            return f"{n} {unit}"
        return f"{n} {unit}s" if n != 1 else f"{n} {unit}"
    cur_re = re.compile(
        r"(?P<sym>\$|€|£|₹|rs\.|inr|usd)\s*(?P<n>\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )
    return cur_re.sub(repl, text)


def normalize_text(text: str, lang: str = "auto") -> str:
    """
    Full text normalization for one language.

    Parameters
    ----------
    text : str
        Input sentence (already split if multi-sentence).
    lang : str
        "en" | "hi" | "auto"
    """
    if lang == "auto":
        lang = detect_language(text)
        if lang == "mixed":
            # Caller should have used the span tagger; default to dominant script
            lang = "hi" if len(_DEVANAGARI_RE.findall(text)) >= len(_LATIN_RE.findall(text)) else "en"
        elif lang == "other":
            lang = "en"

    # 1. Unicode NFC normalization (composes combining marks consistently)
    text = unicodedata.normalize("NFC", text)
    # 2. Indic-specific normalization (canonical vowel signs, nukta, etc.)
    if lang == "hi" and _HAVE_INDICNLP and _HI_NORMALIZER is not None:
        text = _HI_NORMALIZER.normalize(text)

    # 3. Whitespace cleanup
    text = regex.sub(r"\s+", " ", text).strip()

    # 4. Abbreviation expansion (case-insensitive lookup for EN)
    if lang == "en":
        lowered = text.lower()
        for abbr, full in _EN_ABBREV.items():
            lowered = regex.sub(rf"\b{regex.escape(abbr)}", full, lowered)
        text = lowered
    else:
        for abbr, full in _HI_ABBREV.items():
            text = text.replace(abbr, full)

    # 5. Numeric expansions (order matters: ordinals & years before plain numbers)
    text = _ORDINAL_RE.sub(lambda m: _expand_ordinal(m, lang), text)
    text = _YEAR_RE.sub(lambda m: _expand_year(m, lang), text)
    text = _DATE_RE.sub(lambda m: _expand_date(m, lang), text)
    text = _TIME_RE.sub(lambda m: _expand_time(m, lang), text)
    text = _PERCENT_RE.sub(lambda m: _expand_percent(m, lang), text)
    text = _expand_currency(text, lang)
    text = _NUMBER_RE.sub(lambda m: _expand_number(m, lang), text)

    # 6. Strip stray punctuation that confuses phonemizers (e.g. smart quotes)
    text = text.translate({
        0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"',
        0x2013: "-", 0x2014: "-", 0x2026: "...",
    })
    return text.strip()


# =====================================================================
# 3. Phonemization
# =====================================================================

def phonemize_span(text: str, lang: str) -> str:
    """Phonemize a single-language span via epitran (IPA)."""
    if not _HAVE_EPITRAN:
        # Fallback: return the normalized text unchanged (grapheme mode)
        return text
    if lang == "hi" and _EPITRAN_HI is not None:
        return _EPITRAN_HI.transliterate(text)
    if lang == "en" and _EPITRAN_EN is not None:
        return _EPITRAN_EN.transliterate(text)
    return text


def romanize_hindi(text: str) -> str:
    """Devanagari → IAST romanization (used when backend needs Latin input)."""
    if _HAVE_INDICNLP:
        return UnicodeIndicTransliterator.transliterate(text, "hi", "IAST")
    # Crude fallback: keep Devanagari (model can still handle it)
    return text


# =====================================================================
# 4. Public class
# =====================================================================

@dataclass
class TextPreprocessor:
    """
    End-to-end preprocessor used by both the training data loader and the
    inference engine. Calling an instance returns the model-ready string.

    For XTTS-v2 (grapheme-based multilingual) we do NOT phonemize by default —
    we only normalize + tag language spans so the decoder picks the right
    acoustic space. Set `phonemize=True` for backends like VITS2.
    """
    phonemize: bool = False
    romanize_hindi_when_en_backend: bool = False
    # XTTS-v2 wants the language label as a prefix token
    prepend_lang_token: bool = True

    def __call__(self, text: str) -> str:
        return self.process(text)

    def process(self, text: str) -> str:
        # Sentence-level pre-clean
        text = unicodedata.normalize("NFC", text)
        text = regex.sub(r"\s+", " ", text).strip()
        if not text:
            return ""

        lang = detect_language(text)
        if lang in ("en", "hi", "other"):
            norm = normalize_text(text, lang=lang if lang != "other" else "en")
            if self.phonemize:
                norm = phonemize_span(norm, lang if lang != "other" else "en")
            if self.prepend_lang_token:
                return f"[{lang if lang != 'other' else 'en'}]{norm}"
            return norm

        # Code-switched ("mixed") text: tag spans and process each
        spans = tag_spans(text)
        out_parts: List[str] = []
        for sp in spans:
            sp_lang = sp.lang if sp.lang in ("en", "hi") else "en"
            norm = normalize_text(sp.text, lang=sp_lang)
            if self.phonemize:
                norm = phonemize_span(norm, sp_lang)
            elif self.romanize_hindi_when_en_backend and sp_lang == "hi":
                norm = romanize_hindi(norm)
            if self.prepend_lang_token:
                out_parts.append(f"[{sp_lang}]{norm}")
            else:
                out_parts.append(norm)
        return " ".join(out_parts)

    def split_sentences(self, text: str) -> List[str]:
        """Sentence splitter that respects both '.' (EN) and '।' / '॥' (HI)."""
        # Use lookahead so the delimiter stays attached
        parts = regex.split(r"(?<=[\.!\?।॥])\s+", text)
        return [p.strip() for p in parts if p.strip()]


# =====================================================================
# Self-test
# =====================================================================
if __name__ == "__main__":  # pragma: no cover
    pp = TextPreprocessor(phonemize=False)
    samples = [
        "The meeting is at 3:30 PM on 15/08/2024.",
        "आज 15/08/2024 को दोपहर 3:30 बजे मीटिंग है।",
        "आज का meeting कैसा रहा? Total cost was ₹5000, approx. 5% of budget.",
        "Dr. Sharma ने कहा कि project 2025 तक पूरा होगा।",
    ]
    for s in samples:
        print("IN :", s)
        print("OUT:", pp(s))
        print()
