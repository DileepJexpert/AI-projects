"""Parse script files in multiple formats (.txt, .md, .srt)."""

import logging
import os
import re
from typing import Dict, List

logger = logging.getLogger(__name__)

# SRT timestamp pattern
_SRT_TIMESTAMP = re.compile(
    r"\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{2}:\d{2}:\d{2},\d{3}"
)
_SRT_INDEX = re.compile(r"^\d+$")


class ScriptParser:
    """
    Parse script files in multiple formats.

    Supported formats:
    - .txt: plain text, paragraphs separated by blank lines
    - .md: markdown, strip formatting but keep structure
    - .srt: subtitle file, extract text and timing
    - Direct string input
    """

    def parse(self, source: str) -> Dict:
        """
        Auto-detect format and parse.

        Args:
            source: File path or direct text string.

        Returns:
            Dict with source, format, full_text, paragraphs, word_count,
            and estimated_duration_seconds.
        """
        if os.path.isfile(source):
            ext = os.path.splitext(source)[1].lower()
            if ext == ".srt":
                return self.parse_srt(source)
            elif ext == ".md":
                return self.parse_markdown(source)
            else:
                return self.parse_txt(source)

        # Direct string input
        paragraphs = self._split_paragraphs(source)
        word_count = len(source.split())
        return {
            "source": "direct_input",
            "format": "string",
            "full_text": source.strip(),
            "paragraphs": paragraphs,
            "word_count": word_count,
            "estimated_duration_seconds": self.estimate_duration(source, "hi"),
        }

    def parse_txt(self, file_path: str) -> Dict:
        """
        Parse a plain text file.

        Args:
            file_path: Path to .txt file.

        Returns:
            Parsed script dict.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        text = text.strip()
        paragraphs = self._split_paragraphs(text)
        word_count = len(text.split())

        return {
            "source": file_path,
            "format": "txt",
            "full_text": text,
            "paragraphs": paragraphs,
            "word_count": word_count,
            "estimated_duration_seconds": self.estimate_duration(text, "hi"),
        }

    def parse_markdown(self, file_path: str) -> Dict:
        """
        Parse a markdown file, stripping formatting but keeping structure.

        Args:
            file_path: Path to .md file.

        Returns:
            Parsed script dict.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        # Strip markdown formatting
        text = re.sub(r"```[\s\S]*?```", "", text)  # code blocks
        text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)  # images
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # links
        text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)  # headers
        text = re.sub(r"\*{1,3}(.*?)\*{1,3}", r"\1", text)  # bold/italic
        text = re.sub(r"`([^`]+)`", r"\1", text)  # inline code
        text = re.sub(r"^[-*+]\s+", "", text, flags=re.MULTILINE)  # list items
        text = re.sub(r"^\d+\.\s+", "", text, flags=re.MULTILINE)  # numbered lists
        text = re.sub(r"^>\s+", "", text, flags=re.MULTILINE)  # blockquotes
        text = re.sub(r"---+", "", text)  # horizontal rules

        text = text.strip()
        paragraphs = self._split_paragraphs(text)
        word_count = len(text.split())

        return {
            "source": file_path,
            "format": "md",
            "full_text": text,
            "paragraphs": paragraphs,
            "word_count": word_count,
            "estimated_duration_seconds": self.estimate_duration(text, "hi"),
        }

    def parse_srt(self, file_path: str) -> Dict:
        """
        Parse an SRT subtitle file, extracting text.

        Args:
            file_path: Path to .srt file.

        Returns:
            Parsed script dict.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        lines = content.strip().split("\n")
        text_lines: List[str] = []

        for line in lines:
            line = line.strip()
            if not line:
                continue
            if _SRT_INDEX.match(line):
                continue
            if _SRT_TIMESTAMP.match(line):
                continue
            # Remove HTML tags from subtitles
            line = re.sub(r"<[^>]+>", "", line)
            text_lines.append(line)

        text = " ".join(text_lines)
        paragraphs = self._split_paragraphs(text)
        word_count = len(text.split())

        return {
            "source": file_path,
            "format": "srt",
            "full_text": text,
            "paragraphs": paragraphs,
            "word_count": word_count,
            "estimated_duration_seconds": self.estimate_duration(text, "hi"),
        }

    def estimate_duration(self, text: str, language: str) -> float:
        """
        Estimate audio duration from text.

        Args:
            text: Input text.
            language: "hi" (~2.5 words/sec) or "en" (~3.0 words/sec).

        Returns:
            Estimated duration in seconds.
        """
        word_count = len(text.split())
        words_per_second = 2.5 if language == "hi" else 3.0
        return round(word_count / words_per_second, 1)

    def _split_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs on double newlines."""
        paragraphs = re.split(r"\n\n+", text.strip())
        return [p.strip() for p in paragraphs if p.strip()]
