"""Integration tests (require GPU and model for full tests).

These tests verify the full pipeline works end-to-end.
Run with: pytest tests/test_integration.py -v (requires GPU)
"""

import pytest

from voice_engine.core.config import Config
from voice_engine.preprocessing.language_detector import LanguageDetector
from voice_engine.preprocessing.script_parser import ScriptParser
from voice_engine.preprocessing.text_processor import TextProcessor


class TestPreprocessingIntegration:
    """Integration tests for the preprocessing pipeline (no GPU needed)."""

    def test_full_preprocessing_hindi(self):
        config = Config()
        processor = TextProcessor(config)
        detector = LanguageDetector()

        text = "नमस्ते दोस्तों। आज हम कुछ नया सीखेंगे। यह बहुत मजेदार होगा।"
        lang = detector.detect(text)
        assert lang == "hi"

        chunks = processor.process(text, lang)
        assert len(chunks) > 0
        for chunk in chunks:
            assert "text" in chunk
            assert "language" in chunk
            assert "pause_after" in chunk

    def test_full_preprocessing_english(self):
        config = Config()
        processor = TextProcessor(config)
        detector = LanguageDetector()

        text = "Hello friends. Today we will learn something new. This will be fun."
        lang = detector.detect(text)
        assert lang == "en"

        chunks = processor.process(text, lang)
        assert len(chunks) > 0

    def test_full_preprocessing_with_numbers(self):
        config = Config()
        processor = TextProcessor(config)

        text = "Dr. Smith has 500 patients. About 50% are new."
        chunks = processor.process(text, "en")
        assert len(chunks) > 0
        # Numbers should be converted to words
        full_text = " ".join(c["text"] for c in chunks)
        assert "500" not in full_text
        assert "50" not in full_text

    def test_script_parser_string_input(self):
        parser = ScriptParser()
        result = parser.parse("Hello world. This is a test.")
        assert result["format"] == "string"
        assert result["word_count"] == 6
        assert result["estimated_duration_seconds"] > 0

    def test_long_text_chunking(self):
        config = Config()
        processor = TextProcessor(config)

        # Generate a long text
        sentences = ["This is sentence number " + str(i) + "." for i in range(100)]
        text = " ".join(sentences)

        chunks = processor.process(text, "en")
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk["text"]) <= config.max_chunk_chars
