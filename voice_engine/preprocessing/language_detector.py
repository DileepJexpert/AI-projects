"""Auto-detect Hindi vs English vs Hinglish at sentence level."""

import logging
import re
from typing import Dict, List

logger = logging.getLogger(__name__)

# Devanagari Unicode range
_DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
_LATIN_PATTERN = re.compile(r"[a-zA-Z]")
_SENTENCE_SPLIT = re.compile(r"(?<=[।.!?])\s+")


class LanguageDetector:
    """
    Detect language at sentence level for proper TTS routing.

    Detection strategy:
    1. Count Devanagari characters (U+0900 to U+097F)
    2. Count Latin characters (a-z, A-Z)
    3. Calculate ratio:
       - > 70% Devanagari -> "hi"
       - > 70% Latin -> "en"
       - Mixed -> "hinglish" (process as Hindi)
    4. Fallback: use langdetect library for edge cases
    """

    def detect(self, text: str) -> str:
        """
        Detect primary language of the full text.

        Args:
            text: Input text to analyze.

        Returns:
            "hi", "en", or "hinglish".
        """
        if not text or not text.strip():
            return "en"

        breakdown = self.get_script_breakdown(text)
        return breakdown["primary_language"]

    def detect_per_sentence(self, text: str) -> List[Dict[str, str]]:
        """
        Detect language for each sentence individually.

        Args:
            text: Input text with multiple sentences.

        Returns:
            List of dicts with "text" and "language" keys.
        """
        if not text or not text.strip():
            return []

        sentences = _SENTENCE_SPLIT.split(text.strip())
        results = []
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            lang = self.detect(sentence)
            results.append({"text": sentence, "language": lang})

        return results

    def get_devanagari_ratio(self, text: str) -> float:
        """
        Proportion of Devanagari characters (ignoring spaces, numbers, punctuation).

        Args:
            text: Input text.

        Returns:
            0.0 (pure English) to 1.0 (pure Hindi).
        """
        if not text:
            return 0.0

        devanagari_count = len(_DEVANAGARI_PATTERN.findall(text))
        latin_count = len(_LATIN_PATTERN.findall(text))
        total = devanagari_count + latin_count

        if total == 0:
            return 0.0

        return devanagari_count / total

    def get_script_breakdown(self, text: str) -> Dict[str, object]:
        """
        Detailed character breakdown of the text.

        Args:
            text: Input text.

        Returns:
            Dict with character counts, ratios, and primary language.
        """
        if not text:
            return {
                "total_chars": 0,
                "devanagari_chars": 0,
                "latin_chars": 0,
                "numeric_chars": 0,
                "other_chars": 0,
                "devanagari_ratio": 0.0,
                "primary_language": "en",
            }

        devanagari_chars = len(_DEVANAGARI_PATTERN.findall(text))
        latin_chars = len(_LATIN_PATTERN.findall(text))
        numeric_chars = sum(1 for c in text if c.isdigit())
        total_chars = len(text)
        other_chars = total_chars - devanagari_chars - latin_chars - numeric_chars

        script_total = devanagari_chars + latin_chars
        if script_total == 0:
            devanagari_ratio = 0.0
        else:
            devanagari_ratio = devanagari_chars / script_total

        if devanagari_ratio > 0.7:
            primary_language = "hi"
        elif devanagari_ratio < 0.3:
            primary_language = "en"
        else:
            primary_language = "hinglish"

        return {
            "total_chars": total_chars,
            "devanagari_chars": devanagari_chars,
            "latin_chars": latin_chars,
            "numeric_chars": numeric_chars,
            "other_chars": other_chars,
            "devanagari_ratio": round(devanagari_ratio, 4),
            "primary_language": primary_language,
        }
