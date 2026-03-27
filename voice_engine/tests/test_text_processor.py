"""Tests for TextProcessor module."""

import pytest

from voice_engine.core.config import Config
from voice_engine.preprocessing.text_processor import TextProcessor


@pytest.fixture
def processor():
    return TextProcessor(Config())


class TestCleanText:
    def test_clean_removes_markdown_headers(self, processor):
        text = "# Header\n## Subheader\nContent here"
        result = processor.clean_text(text)
        assert "#" not in result
        assert "Content here" in result

    def test_clean_removes_urls(self, processor):
        text = "Visit https://example.com for more info."
        result = processor.clean_text(text)
        assert "https://example.com" not in result
        assert "Visit" in result
        assert "for more info." in result

    def test_clean_removes_emojis(self, processor):
        text = "Hello world! \U0001F600\U0001F680"
        result = processor.clean_text(text)
        assert "\U0001F600" not in result
        assert "Hello world!" in result

    def test_clean_preserves_hindi_punctuation(self, processor):
        text = "यह एक वाक्य है। दूसरा वाक्य।"
        result = processor.clean_text(text)
        assert "।" in result

    def test_clean_removes_markdown_bold_italic(self, processor):
        text = "This is **bold** and *italic* text"
        result = processor.clean_text(text)
        assert "**" not in result
        assert "*" not in result
        assert "bold" in result
        assert "italic" in result

    def test_clean_removes_markdown_links(self, processor):
        text = "Click [here](https://example.com) for details"
        result = processor.clean_text(text)
        assert "[" not in result
        assert "](https" not in result
        assert "here" in result

    def test_clean_removes_code_blocks(self, processor):
        text = "Before\n```python\nprint('hello')\n```\nAfter"
        result = processor.clean_text(text)
        assert "```" not in result
        assert "Before" in result
        assert "After" in result

    def test_clean_normalizes_whitespace(self, processor):
        text = "Too   many    spaces"
        result = processor.clean_text(text)
        assert "   " not in result


class TestNormalizeNumbers:
    def test_normalize_numbers_english(self, processor):
        result = processor.normalize_numbers("I have 5 apples", "en")
        assert "5" not in result
        assert "five" in result.lower()

    def test_normalize_numbers_hindi(self, processor):
        result = processor.normalize_numbers("mere paas 5 seb hain", "hi")
        assert "5" not in result

    def test_normalize_rupees_hindi(self, processor):
        result = processor.normalize_numbers("Rs. 500 hai", "hi")
        assert "500" not in result
        assert "rupaye" in result.lower()

    def test_normalize_rupees_english(self, processor):
        result = processor.normalize_numbers("Rs. 500 cost", "en")
        assert "500" not in result
        assert "rupees" in result

    def test_normalize_percentage(self, processor):
        result = processor.normalize_numbers("50% done", "en")
        assert "50" not in result
        assert "percent" in result

    def test_normalize_percentage_hindi(self, processor):
        result = processor.normalize_numbers("50% ho gaya", "hi")
        assert "50" not in result
        assert "pratishat" in result


class TestNormalizeAbbreviations:
    def test_normalize_dr(self, processor):
        result = processor.normalize_abbreviations("Dr. Kumar says", "en")
        assert "Dr." not in result
        assert "Doctor" in result

    def test_normalize_etc(self, processor):
        result = processor.normalize_abbreviations("apples, oranges, etc.", "en")
        assert "etc." not in result
        assert "etcetera" in result

    def test_normalize_etc_hindi(self, processor):
        result = processor.normalize_abbreviations("seb, santra, etc.", "hi")
        assert "etc." not in result
        assert "vagairah" in result

    def test_normalize_acronyms(self, processor):
        result = processor.normalize_abbreviations("We use AI tools", "en")
        assert "A I" in result


class TestChunkText:
    def test_chunk_short_text_single_chunk(self, processor):
        text = "This is a short sentence."
        chunks = processor.chunk_text(text, max_chars=250, language="en")
        assert len(chunks) == 1
        assert chunks[0]["text"] == text

    def test_chunk_splits_at_sentences(self, processor):
        text = "First sentence. Second sentence. Third sentence."
        chunks = processor.chunk_text(text, max_chars=30, language="en")
        assert len(chunks) >= 2
        for chunk in chunks:
            assert len(chunk["text"]) <= 30

    def test_chunk_splits_at_paragraphs(self, processor):
        text = "First paragraph content.\n\nSecond paragraph content."
        chunks = processor.chunk_text(text, max_chars=250, language="en")
        assert len(chunks) == 2
        # Last chunk of first paragraph should have paragraph pause
        paragraph_chunks = [c for c in chunks if c["ends_with"] == "paragraph"]
        assert len(paragraph_chunks) >= 1

    def test_chunk_never_exceeds_max_chars(self, processor):
        text = "A " * 200  # Long text
        chunks = processor.chunk_text(text, max_chars=100, language="en")
        for chunk in chunks:
            assert len(chunk["text"]) <= 100

    def test_chunk_never_breaks_mid_word(self, processor):
        text = "Supercalifragilistic is a long word. Another sentence here."
        chunks = processor.chunk_text(text, max_chars=250, language="en")
        for chunk in chunks:
            # No word should be broken
            assert not chunk["text"].startswith(" ")

    def test_chunk_pause_metadata(self, processor):
        text = "Statement here. Question here? Exclamation here!"
        chunks = processor.chunk_text(text, max_chars=250, language="en")
        assert len(chunks) >= 1
        # Each chunk should have pause_after
        for chunk in chunks:
            assert "pause_after" in chunk
            assert chunk["pause_after"] > 0

    def test_chunk_index_sequential(self, processor):
        text = "First. Second. Third."
        chunks = processor.chunk_text(text, max_chars=15, language="en")
        for i, chunk in enumerate(chunks):
            assert chunk["index"] == i

    def test_chunk_hindi_purna_viram(self, processor):
        text = "पहला वाक्य। दूसरा वाक्य।"
        chunks = processor.chunk_text(text, max_chars=20, language="hi")
        assert len(chunks) >= 1

    def test_chunk_empty_text(self, processor):
        assert processor.chunk_text("", max_chars=250, language="en") == []
        assert processor.chunk_text("   ", max_chars=250, language="en") == []


class TestFullProcess:
    def test_process_returns_list(self, processor):
        result = processor.process("Hello world.", "en")
        assert isinstance(result, list)
        assert len(result) > 0

    def test_process_empty_text(self, processor):
        result = processor.process("", "en")
        assert result == []

    def test_process_hindi_text(self, processor):
        result = processor.process("नमस्ते दोस्तों, आज हम कुछ नया सीखेंगे।", "hi")
        assert isinstance(result, list)
        assert len(result) > 0
