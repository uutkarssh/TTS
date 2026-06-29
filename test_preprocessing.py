"""
tests/test_preprocessing.py
===========================
Unit tests for src/preprocessing.py — run with `pytest tests/`.

These tests do NOT require torch or the TTS package to be installed,
so they can run in any minimal CI environment.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from src.preprocessing import (
    detect_language, tag_spans, normalize_text, TextPreprocessor,
)


# --- detect_language --------------------------------------------------

def test_detect_language_en():
    assert detect_language("The meeting is at 3pm tomorrow.") == "en"


def test_detect_language_hi():
    assert detect_language("आज मीटिंग है दोपहर तीन बजे।") == "hi"


def test_detect_language_mixed():
    assert detect_language("आज का meeting कैसा रहा?") == "mixed"


def test_detect_language_other():
    assert detect_language("12345!!!") == "other"


# --- tag_spans --------------------------------------------------------

def test_tag_spans_pure_en():
    spans = tag_spans("Hello world")
    assert all(s.lang == "en" for s in spans)


def test_tag_spans_pure_hi():
    spans = tag_spans("नमस्ते दुनिया")
    assert all(s.lang == "hi" for s in spans)


def test_tag_spans_code_switch():
    spans = tag_spans("आज का meeting कैसा रहा?")
    langs = [s.lang for s in spans]
    assert "hi" in langs and "en" in langs


def test_tag_spans_numbers_inherit_lang():
    spans = tag_spans("the price is 50 rupees")
    # "50" should be tagged as "en" (inherits from surrounding context)
    for s in spans:
        if "50" in s.text:
            assert s.lang == "en"


# --- normalize_text ---------------------------------------------------

def test_normalize_en_numbers():
    assert "twenty" in normalize_text("I have 20 apples", lang="en").lower()


def test_normalize_en_currency():
    out = normalize_text("It cost $50", lang="en").lower()
    assert "fifty" in out and "dollar" in out


def test_normalize_hi_numbers():
    out = normalize_text("मेरे पास 20 सेब हैं", lang="hi")
    assert "बीस" in out or "twenty" in out  # num2words may fall back


def test_normalize_en_ordinal():
    assert "first" in normalize_text("the 1st time", lang="en").lower()
    assert "second" in normalize_text("the 2nd time", lang="en").lower()


def test_normalize_en_year():
    assert "nineteen" in normalize_text("In 1999", lang="en").lower()


def test_normalize_en_abbrev():
    assert "doctor" in normalize_text("Dr. Smith is here", lang="en").lower()


def test_normalize_hi_abbrev():
    assert "डॉक्टर" in normalize_text("डॉ. शर्मा आए हैं", lang="hi")


def test_normalize_en_time():
    out = normalize_text("Meet at 3:30 PM", lang="en").lower()
    assert "fifteen" in out or "three" in out or "3" not in out


# --- TextPreprocessor end-to-end -------------------------------------

def test_preprocessor_en():
    pp = TextPreprocessor()
    out = pp("Hello! The meeting is at 3:30 PM on 15/08/2024.")
    assert out.startswith("[en]")


def test_preprocessor_hi():
    pp = TextPreprocessor()
    out = pp("नमस्ते! आज मीटिंग है।")
    assert out.startswith("[hi]")


def test_preprocessor_code_switch():
    pp = TextPreprocessor()
    out = pp("आज का meeting कैसा रहा? Total cost was ₹5000.")
    assert "[hi]" in out and "[en]" in out


def test_preprocessor_split_sentences():
    pp = TextPreprocessor()
    sents = pp.split_sentences(
        "Hello world. आज मीटिंग है। The third one! धन्यवाद।"
    )
    assert len(sents) == 4


# --- Edge cases -------------------------------------------------------

def test_empty_string():
    assert normalize_text("", lang="en") == ""
    pp = TextPreprocessor()
    assert pp("") == ""


def test_only_punctuation():
    spans = tag_spans("!!!")
    # Punctuation attaches to the previous span or is dropped
    assert len(spans) <= 1


def test_emoji_handling():
    # Emoji should not crash; they will be classified as "other"
    out = normalize_text("Hello 👋 world", lang="en")
    assert "hello" in out.lower()
