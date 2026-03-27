"""Clean, normalize, and chunk text for TTS processing."""

import logging
import re
from typing import Dict, List

from voice_engine.core.config import Config

logger = logging.getLogger(__name__)

# Regex patterns for cleaning
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_MARKDOWN_HEADER = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_MARKDOWN_BOLD_ITALIC = re.compile(r"\*{1,3}(.*?)\*{1,3}")
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MARKDOWN_CODE_BLOCK = re.compile(r"```[\s\S]*?```")
_MARKDOWN_INLINE_CODE = re.compile(r"`([^`]+)`")
_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_EMOJI_PATTERN = re.compile(
    r"[\U0001F600-\U0001F64F"
    r"\U0001F300-\U0001F5FF"
    r"\U0001F680-\U0001F6FF"
    r"\U0001F1E0-\U0001F1FF"
    r"\U00002702-\U000027B0"
    r"\U000024C2-\U0001F251"
    r"\U0001F900-\U0001F9FF"
    r"\U0001FA00-\U0001FA6F"
    r"\U0001FA70-\U0001FAFF"
    r"\U00002600-\U000026FF]+",
    flags=re.UNICODE,
)
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")

# Sentence splitting patterns
_HINDI_SENTENCE_SPLIT = re.compile(r"(?<=[।!?])\s+")
_ENGLISH_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT = re.compile(r"(?<=[,;:])\s+")

# Hindi number words
_HINDI_ONES = [
    "", "ek", "do", "teen", "chaar", "paanch", "chhah", "saat", "aath", "nau",
    "das", "gyaarah", "baarah", "terah", "chaudah", "pandrah", "solah",
    "satrah", "atharah", "unees", "bees",
]

# Common abbreviations
_ABBREVIATIONS_EN = {
    "Dr.": "Doctor",
    "Mr.": "Mister",
    "Mrs.": "Misses",
    "Ms.": "Miss",
    "Prof.": "Professor",
    "Jr.": "Junior",
    "Sr.": "Senior",
    "etc.": "etcetera",
    "e.g.": "for example",
    "i.e.": "that is",
    "vs.": "versus",
    "govt.": "government",
    "dept.": "department",
    "approx.": "approximately",
    "min.": "minutes",
    "sec.": "seconds",
    "hr.": "hours",
    "hrs.": "hours",
}

_ABBREVIATIONS_HI = {
    "Dr.": "Doctor",
    "Mr.": "Mister",
    "Mrs.": "Misses",
    "etc.": "vagairah",
}

# Acronyms to spell out
_ACRONYMS = re.compile(r"\b([A-Z]{2,6})\b")


class TextProcessor:
    """
    Clean, normalize, and chunk text for TTS processing.

    Key responsibilities:
    1. Strip unwanted characters (emojis, URLs, markdown formatting)
    2. Normalize numbers to spoken words
    3. Expand abbreviations
    4. Split into TTS-friendly chunks (max ~250 chars)
    5. Preserve natural pause points
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    def process(self, text: str, language: str) -> List[Dict]:
        """
        Full preprocessing pipeline.

        Args:
            text: Raw input text.
            language: "hi", "en", or "hinglish".

        Returns:
            List of ready-to-synthesize chunk dicts.
        """
        if not text or not text.strip():
            return []

        text = self.clean_text(text)
        text = self.normalize_abbreviations(text, language)
        text = self.normalize_numbers(text, language)
        chunks = self.chunk_text(text, self.config.max_chunk_chars, language)

        logger.info("Processed text into %d chunks", len(chunks))
        return chunks

    def clean_text(self, text: str) -> str:
        """
        Remove markdown, URLs, emojis, and excessive whitespace.
        Preserves Hindi punctuation (purna viram) and paragraph breaks.

        Args:
            text: Raw input text.

        Returns:
            Cleaned text.
        """
        # Remove markdown code blocks first (before other patterns)
        text = _MARKDOWN_CODE_BLOCK.sub("", text)

        # Remove markdown images
        text = _MARKDOWN_IMAGE.sub(r"\1", text)

        # Remove markdown links (keep link text)
        text = _MARKDOWN_LINK.sub(r"\1", text)

        # Remove markdown headers
        text = _MARKDOWN_HEADER.sub("", text)

        # Remove bold/italic markers
        text = _MARKDOWN_BOLD_ITALIC.sub(r"\1", text)

        # Remove inline code markers
        text = _MARKDOWN_INLINE_CODE.sub(r"\1", text)

        # Remove URLs
        text = _URL_PATTERN.sub("", text)

        # Remove emojis
        text = _EMOJI_PATTERN.sub("", text)

        # Normalize whitespace (preserve paragraph breaks)
        text = _MULTI_SPACE.sub(" ", text)
        text = _MULTI_NEWLINE.sub("\n\n", text)

        # Strip lines
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)

        return text.strip()

    def normalize_numbers(self, text: str, language: str) -> str:
        """
        Convert digits to spoken form.

        Args:
            text: Text with numeric digits.
            language: "hi" or "en".

        Returns:
            Text with numbers converted to words.
        """
        # Handle rupees pattern: Rs. NNN or ₹NNN
        text = re.sub(
            r"(?:Rs\.?\s*|₹\s*)(\d[\d,]*)",
            lambda m: self._convert_rupees(m.group(1), language),
            text,
        )

        # Handle percentages: NN%
        text = re.sub(
            r"(\d+)%",
            lambda m: self._convert_percentage(m.group(1), language),
            text,
        )

        # Handle remaining standalone numbers
        text = re.sub(
            r"\b(\d[\d,]*)\b",
            lambda m: self._number_to_words(m.group(1), language),
            text,
        )

        return text

    def normalize_abbreviations(self, text: str, language: str) -> str:
        """
        Expand common abbreviations and spell out acronyms.

        Args:
            text: Text with abbreviations.
            language: "hi" or "en".

        Returns:
            Text with expanded abbreviations.
        """
        abbrevs = _ABBREVIATIONS_HI if language == "hi" else _ABBREVIATIONS_EN

        for abbr, expansion in abbrevs.items():
            text = text.replace(abbr, expansion)

        # Spell out acronyms (AI -> A I, NASA -> N A S A)
        text = _ACRONYMS.sub(lambda m: " ".join(m.group(1)), text)

        return text

    def chunk_text(
        self, text: str, max_chars: int = 250, language: str = "hi"
    ) -> List[Dict]:
        """
        Split text into optimal chunks for XTTS-v2.

        Splitting priority:
        1. Paragraph boundaries (double newline)
        2. Sentence boundaries (. ! ? ।)
        3. Clause boundaries (, ; :) only if sentence > max_chars
        4. Word boundaries (last resort)

        Args:
            text: Cleaned text.
            max_chars: Maximum characters per chunk.
            language: "hi" or "en".

        Returns:
            List of chunk dicts with text, index, language, and pause metadata.
        """
        if not text or not text.strip():
            return []

        chunks: List[Dict] = []

        # Split by paragraphs first
        paragraphs = re.split(r"\n\n+", text.strip())

        for para_idx, paragraph in enumerate(paragraphs):
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            is_last_paragraph = para_idx == len(paragraphs) - 1

            # Split paragraph into sentences
            if language == "hi":
                sentences = _HINDI_SENTENCE_SPLIT.split(paragraph)
            else:
                sentences = _ENGLISH_SENTENCE_SPLIT.split(paragraph)

            for sent_idx, sentence in enumerate(sentences):
                sentence = sentence.strip()
                if not sentence:
                    continue

                is_last_sentence = sent_idx == len(sentences) - 1

                if len(sentence) <= max_chars:
                    pause, ends_with = self._get_pause_info(
                        sentence, is_last_sentence and not is_last_paragraph
                    )
                    if is_last_sentence and not is_last_paragraph:
                        ends_with = "paragraph"
                        pause = self.config.pause_paragraph

                    chunks.append(
                        {
                            "text": sentence,
                            "index": len(chunks),
                            "language": language,
                            "ends_with": ends_with,
                            "pause_after": pause,
                        }
                    )
                else:
                    # Sentence too long, split at clauses then words
                    sub_chunks = self._split_long_sentence(
                        sentence, max_chars, language
                    )
                    for sub_idx, sub_text in enumerate(sub_chunks):
                        is_last_sub = sub_idx == len(sub_chunks) - 1
                        if is_last_sub and is_last_sentence and not is_last_paragraph:
                            ends_with = "paragraph"
                            pause = self.config.pause_paragraph
                        elif is_last_sub:
                            pause, ends_with = self._get_pause_info(sub_text, False)
                        else:
                            ends_with = "clause"
                            pause = self.config.pause_sentence * 0.5

                        chunks.append(
                            {
                                "text": sub_text,
                                "index": len(chunks),
                                "language": language,
                                "ends_with": ends_with,
                                "pause_after": pause,
                            }
                        )

        return chunks

    def _split_long_sentence(
        self, sentence: str, max_chars: int, language: str
    ) -> List[str]:
        """Split a long sentence at clause boundaries or word boundaries."""
        # Try clause boundaries first
        parts = _CLAUSE_SPLIT.split(sentence)
        if len(parts) > 1:
            merged = self._merge_parts_to_max(parts, max_chars)
            if all(len(p) <= max_chars for p in merged):
                return merged

        # Fall back to word boundaries
        return self._split_at_words(sentence, max_chars)

    def _merge_parts_to_max(self, parts: List[str], max_chars: int) -> List[str]:
        """Merge small parts together until reaching max_chars."""
        merged: List[str] = []
        current = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if current and len(current) + len(part) + 1 <= max_chars:
                current = current + " " + part
            else:
                if current:
                    merged.append(current.strip())
                current = part
        if current:
            merged.append(current.strip())
        return merged

    def _split_at_words(self, text: str, max_chars: int) -> List[str]:
        """Split text at word boundaries, never exceeding max_chars."""
        words = text.split()
        chunks: List[str] = []
        current = ""
        for word in words:
            if current and len(current) + len(word) + 1 > max_chars:
                chunks.append(current.strip())
                current = word
            else:
                current = (current + " " + word).strip()
        if current:
            chunks.append(current.strip())
        return chunks

    def _get_pause_info(self, text: str, is_paragraph_end: bool) -> tuple:
        """Determine pause duration and type based on punctuation."""
        text = text.rstrip()
        if is_paragraph_end:
            return self.config.pause_paragraph, "paragraph"
        if text.endswith("?"):
            return self.config.pause_question, "question"
        if text.endswith("!"):
            return self.config.pause_exclamation, "exclamation"
        if text.endswith((".", "।")):
            return self.config.pause_sentence, "sentence"
        return self.config.pause_sentence, "sentence"

    def _number_to_words(self, num_str: str, language: str) -> str:
        """Convert a number string to spoken words."""
        num_str = num_str.replace(",", "")
        try:
            num = int(num_str)
        except ValueError:
            return num_str

        try:
            from num2words import num2words as n2w

            if language == "hi":
                try:
                    return n2w(num, lang="hi")
                except NotImplementedError:
                    # Hindi not supported in this version, use English
                    return n2w(num, lang="en")
            return n2w(num, lang="en")
        except ImportError:
            logger.warning("num2words not installed, returning digits")
            return num_str

    def _convert_rupees(self, num_str: str, language: str) -> str:
        """Convert rupee amount to spoken form."""
        words = self._number_to_words(num_str, language)
        if language == "hi":
            return f"{words} rupaye"
        return f"{words} rupees"

    def _convert_percentage(self, num_str: str, language: str) -> str:
        """Convert percentage to spoken form."""
        words = self._number_to_words(num_str, language)
        if language == "hi":
            return f"{words} pratishat"
        return f"{words} percent"
