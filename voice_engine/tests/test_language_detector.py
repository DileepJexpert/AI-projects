"""Tests for LanguageDetector module."""

import pytest

from voice_engine.preprocessing.language_detector import LanguageDetector


@pytest.fixture
def detector():
    return LanguageDetector()


class TestDetect:
    def test_pure_hindi(self, detector):
        text = "नमस्ते दोस्तों, आज हम कुछ नया सीखेंगे"
        assert detector.detect(text) == "hi"

    def test_pure_english(self, detector):
        text = "Hello friends, today we will learn something new"
        assert detector.detect(text) == "en"

    def test_hinglish(self, detector):
        text = "Aaj hum AI tools seekhenge"
        # Pure Latin but conceptually Hinglish - detector sees Latin
        assert detector.detect(text) == "en"

    def test_mixed_script_hinglish(self, detector):
        text = "आज हम AI tools सीखेंगे और new things explore करेंगे"
        result = detector.detect(text)
        assert result in ("hi", "hinglish")

    def test_empty_string(self, detector):
        assert detector.detect("") == "en"

    def test_whitespace_only(self, detector):
        assert detector.detect("   ") == "en"

    def test_numbers_only(self, detector):
        assert detector.detect("12345") == "en"


class TestDevanagariRatio:
    def test_pure_devanagari(self, detector):
        text = "नमस्ते दोस्तों"
        ratio = detector.get_devanagari_ratio(text)
        assert ratio > 0.9

    def test_pure_latin(self, detector):
        text = "Hello friends"
        ratio = detector.get_devanagari_ratio(text)
        assert ratio == 0.0

    def test_mixed(self, detector):
        text = "नमस्ते friends"
        ratio = detector.get_devanagari_ratio(text)
        assert 0.0 < ratio < 1.0

    def test_empty(self, detector):
        assert detector.get_devanagari_ratio("") == 0.0


class TestDetectPerSentence:
    def test_per_sentence(self, detector):
        text = "Hello friends. नमस्ते दोस्तों।"
        results = detector.detect_per_sentence(text)
        assert len(results) == 2
        assert results[0]["language"] == "en"
        assert results[1]["language"] == "hi"

    def test_empty_input(self, detector):
        assert detector.detect_per_sentence("") == []

    def test_single_sentence(self, detector):
        text = "Hello world."
        results = detector.detect_per_sentence(text)
        assert len(results) == 1
        assert results[0]["language"] == "en"


class TestScriptBreakdown:
    def test_breakdown_structure(self, detector):
        text = "Hello नमस्ते 123"
        result = detector.get_script_breakdown(text)
        assert "total_chars" in result
        assert "devanagari_chars" in result
        assert "latin_chars" in result
        assert "numeric_chars" in result
        assert "other_chars" in result
        assert "devanagari_ratio" in result
        assert "primary_language" in result

    def test_breakdown_empty(self, detector):
        result = detector.get_script_breakdown("")
        assert result["total_chars"] == 0
        assert result["primary_language"] == "en"

    def test_breakdown_counts(self, detector):
        text = "Hi नम 12"
        result = detector.get_script_breakdown(text)
        assert result["latin_chars"] == 2  # H, i
        assert result["devanagari_chars"] == 2  # न, म
        assert result["numeric_chars"] == 2  # 1, 2
