"""Direct wrapper around XTTS-v2 for single-chunk synthesis."""

import logging
from typing import Any, List, Optional

import numpy as np

from voice_engine.core.model_manager import ModelManager

logger = logging.getLogger(__name__)


class ModelNotLoadedError(Exception):
    """Raised when synthesis is attempted without a loaded model."""
    pass


class ChunkSynthesisError(Exception):
    """Raised when a chunk fails to synthesize."""
    pass


class TTSEngine:
    """
    Direct wrapper around XTTS-v2 for single-chunk synthesis.
    Handles one text chunk at a time (max ~250 chars).

    VRAM: ~2-3 GB
    Speed: ~1-2 seconds per chunk on RTX 4060
    """

    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager
        self.model: Optional[Any] = None

    def initialize(self) -> None:
        """Get model reference from model_manager."""
        if not self.model_manager.is_model_loaded():
            raise ModelNotLoadedError(
                "Model not loaded. Call model_manager.load_model() first."
            )
        self.model = self.model_manager.model

    def synthesize(
        self,
        text: str,
        language: str,
        speaker_wav: Optional[str] = None,
        speed: float = 1.0,
    ) -> np.ndarray:
        """
        Synthesize a single text chunk.

        Args:
            text: Text to synthesize (max ~250 chars).
            language: Language code ("hi", "en").
            speaker_wav: Path to reference WAV for voice cloning.
            speed: Speech speed multiplier.

        Returns:
            numpy array of audio samples at 22050Hz.

        Raises:
            ModelNotLoadedError: If model is not loaded.
            ChunkSynthesisError: If synthesis fails.
        """
        if self.model is None:
            raise ModelNotLoadedError("TTSEngine not initialized. Call initialize().")

        try:
            if speaker_wav:
                wav = self.model.tts(
                    text=text,
                    language=language,
                    speaker_wav=speaker_wav,
                    speed=speed,
                )
            else:
                wav = self.model.tts(
                    text=text,
                    language=language,
                    speed=speed,
                )

            audio = np.array(wav, dtype=np.float32)
            logger.debug(
                "Synthesized chunk: %d chars -> %d samples (%.2fs)",
                len(text),
                len(audio),
                len(audio) / 22050,
            )
            return audio

        except Exception as e:
            raise ChunkSynthesisError(
                f"Failed to synthesize chunk: {text[:50]}... Error: {e}"
            ) from e

    def synthesize_with_multi_ref(
        self,
        text: str,
        language: str,
        reference_wavs: List[str],
        num_refs: int = 3,
    ) -> np.ndarray:
        """
        Generate using multiple reference WAVs, return best result.

        Args:
            text: Text to synthesize.
            language: Language code.
            reference_wavs: List of paths to reference WAV files.
            num_refs: Number of references to try.

        Returns:
            numpy array of audio from the first successful reference.
        """
        if self.model is None:
            raise ModelNotLoadedError("TTSEngine not initialized. Call initialize().")

        refs_to_try = reference_wavs[:num_refs]
        last_error: Optional[Exception] = None

        for ref_wav in refs_to_try:
            try:
                audio = self.synthesize(
                    text=text,
                    language=language,
                    speaker_wav=ref_wav,
                )
                return audio
            except ChunkSynthesisError as e:
                logger.warning("Reference %s failed: %s", ref_wav, e)
                last_error = e
                continue

        raise ChunkSynthesisError(
            f"All {len(refs_to_try)} references failed for chunk: {text[:50]}..."
        ) from last_error

    def get_supported_languages(self) -> List[str]:
        """Get list of languages supported by XTTS-v2."""
        return [
            "en", "es", "fr", "de", "it", "pt", "pl", "tr",
            "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi",
        ]
