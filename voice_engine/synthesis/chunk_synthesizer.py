"""Process long scripts chunk-by-chunk and merge."""

import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from voice_engine.core.config import Config
from voice_engine.postprocessing.crossfader import Crossfader
from voice_engine.synthesis.tts_engine import ChunkSynthesisError, TTSEngine

logger = logging.getLogger(__name__)


class ChunkSynthesizer:
    """
    Process long scripts chunk-by-chunk and merge.

    Error handling:
    - Retry 3 times with text modifications
    - Insert silence on permanent failure (never crash pipeline)
    """

    def __init__(self, tts_engine: TTSEngine, config: Config) -> None:
        self.tts_engine = tts_engine
        self.config = config
        self.crossfader = Crossfader()

    def synthesize_all(
        self,
        chunks: List[Dict],
        speaker_wav: Optional[str] = None,
        reference_wavs: Optional[List[str]] = None,
        speed: float = 1.0,
        progress_callback: Optional[Callable] = None,
    ) -> np.ndarray:
        """
        Synthesize all chunks, merge with crossfading.

        Args:
            chunks: List of chunk dicts from TextProcessor.
            speaker_wav: Path to reference WAV for voice cloning.
            reference_wavs: List of reference WAV paths for multi-ref.
            speed: Speech speed multiplier.
            progress_callback: function(current, total, elapsed_sec).

        Returns:
            Complete numpy audio array.
        """
        if not chunks:
            return np.array([], dtype=np.float32)

        audio_segments: List[np.ndarray] = []
        pauses: List[float] = []
        start_time = time.time()

        for i, chunk in enumerate(chunks):
            chunk_audio = self.synthesize_single_chunk(
                chunk=chunk,
                speaker_wav=speaker_wav,
                reference_wavs=reference_wavs,
                speed=speed,
            )

            # Trim silence from chunk edges
            chunk_audio = self.trim_silence(chunk_audio)

            audio_segments.append(chunk_audio)
            pauses.append(chunk.get("pause_after", self.config.pause_sentence))

            if progress_callback:
                elapsed = time.time() - start_time
                progress_callback(i + 1, len(chunks), elapsed)

            logger.info(
                "Chunk %d/%d synthesized (%.1fs audio)",
                i + 1,
                len(chunks),
                len(chunk_audio) / self.config.sample_rate,
            )

        # Merge all chunks with crossfading and pauses
        merged = self.merge_chunks(
            audio_segments, pauses, self.config.crossfade_ms
        )

        total_time = time.time() - start_time
        duration = len(merged) / self.config.sample_rate
        logger.info(
            "Synthesis complete: %d chunks, %.1fs audio in %.1fs",
            len(chunks),
            duration,
            total_time,
        )

        return merged

    def synthesize_single_chunk(
        self,
        chunk: Dict,
        speaker_wav: Optional[str] = None,
        reference_wavs: Optional[List[str]] = None,
        speed: float = 1.0,
        retry_count: int = 3,
    ) -> np.ndarray:
        """
        Synthesize a single chunk with retry strategy.

        Retry strategy:
        - Attempt 1: original text
        - Attempt 2: simplified text (remove special chars)
        - Attempt 3: split into smaller pieces
        - All failed: return silence of estimated duration

        Args:
            chunk: Chunk dict with "text" and "language" keys.
            speaker_wav: Reference WAV path.
            reference_wavs: List of reference WAV paths.
            speed: Speech speed multiplier.
            retry_count: Number of retries.

        Returns:
            numpy audio array (silence on total failure).
        """
        text = chunk["text"]
        language = chunk.get("language", self.config.default_language)

        for attempt in range(retry_count):
            try:
                if attempt == 0:
                    synth_text = text
                elif attempt == 1:
                    # Simplify: remove special characters
                    synth_text = re.sub(r"[^\w\s.,!?।]", "", text)
                    logger.warning("Retry %d with simplified text", attempt + 1)
                else:
                    # Split into two halves and synthesize each
                    logger.warning("Retry %d: splitting chunk in half", attempt + 1)
                    mid = len(text) // 2
                    space_idx = text.rfind(" ", 0, mid)
                    if space_idx == -1:
                        space_idx = mid

                    parts = [text[:space_idx].strip(), text[space_idx:].strip()]
                    audio_parts = []
                    for part in parts:
                        if not part:
                            continue
                        sub_chunk = {"text": part, "language": language}
                        sub_audio = self.synthesize_single_chunk(
                            sub_chunk,
                            speaker_wav=speaker_wav,
                            reference_wavs=reference_wavs,
                            speed=speed,
                            retry_count=1,
                        )
                        audio_parts.append(sub_audio)

                    if audio_parts:
                        return np.concatenate(audio_parts)
                    raise ChunkSynthesisError("Split produced no audio")

                # Try multi-ref first, fall back to single ref
                if reference_wavs:
                    return self.tts_engine.synthesize_with_multi_ref(
                        text=synth_text,
                        language=language,
                        reference_wavs=reference_wavs,
                    )
                else:
                    return self.tts_engine.synthesize(
                        text=synth_text,
                        language=language,
                        speaker_wav=speaker_wav,
                        speed=speed,
                    )

            except (ChunkSynthesisError, Exception) as e:
                logger.warning(
                    "Chunk synthesis attempt %d failed: %s", attempt + 1, e
                )
                if attempt == retry_count - 1:
                    # All retries failed: return silence
                    estimated_duration = len(text.split()) / 2.5
                    silence_samples = int(
                        estimated_duration * self.config.sample_rate
                    )
                    logger.error(
                        "All retries failed for chunk '%s...', inserting %.1fs silence",
                        text[:30],
                        estimated_duration,
                    )
                    return np.zeros(silence_samples, dtype=np.float32)

        # Should not reach here, but safety fallback
        return np.zeros(self.config.sample_rate, dtype=np.float32)

    def merge_chunks(
        self,
        audio_chunks: List[np.ndarray],
        pauses: List[float],
        crossfade_ms: int = 50,
    ) -> np.ndarray:
        """
        Merge audio chunks with pauses and crossfading.

        Args:
            audio_chunks: List of numpy audio arrays.
            pauses: List of pause durations (seconds) after each chunk.
            crossfade_ms: Crossfade duration in milliseconds.

        Returns:
            Merged numpy audio array.
        """
        if not audio_chunks:
            return np.array([], dtype=np.float32)

        if len(audio_chunks) == 1:
            return audio_chunks[0]

        sr = self.config.sample_rate
        result = audio_chunks[0]

        for i in range(1, len(audio_chunks)):
            # Add pause between chunks
            pause_duration = pauses[i - 1] if i - 1 < len(pauses) else 0.3
            silence = self.crossfader.insert_silence(pause_duration, sr)

            # Crossfade current result with silence + next chunk
            next_with_pause = np.concatenate([silence, audio_chunks[i]])

            crossfade_samples = int(crossfade_ms * sr / 1000)
            if crossfade_samples > 0 and len(result) > crossfade_samples and len(next_with_pause) > crossfade_samples:
                result = self.crossfader.crossfade(
                    result, next_with_pause, crossfade_samples
                )
            else:
                result = np.concatenate([result, next_with_pause])

        return result

    def trim_silence(
        self,
        audio: np.ndarray,
        threshold_db: float = -40,
        margin_ms: int = 50,
    ) -> np.ndarray:
        """
        Trim silence from start/end, keeping a small margin.

        Args:
            audio: Input audio array.
            threshold_db: Silence threshold in dB.
            margin_ms: Margin to keep at edges in milliseconds.

        Returns:
            Trimmed audio array.
        """
        if len(audio) == 0:
            return audio

        threshold = 10 ** (threshold_db / 20)
        margin_samples = int(margin_ms * self.config.sample_rate / 1000)

        # Find first non-silent sample
        abs_audio = np.abs(audio)
        non_silent = np.where(abs_audio > threshold)[0]

        if len(non_silent) == 0:
            return audio

        start = max(0, non_silent[0] - margin_samples)
        end = min(len(audio), non_silent[-1] + margin_samples)

        return audio[start:end]
