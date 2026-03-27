"""Main VoiceEngine class - single entry point for all voice generation."""

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf

from voice_engine.core.config import Config
from voice_engine.core.model_manager import ModelManager
from voice_engine.preprocessing.language_detector import LanguageDetector
from voice_engine.preprocessing.script_parser import ScriptParser
from voice_engine.preprocessing.text_processor import TextProcessor
from voice_engine.synthesis.chunk_synthesizer import ChunkSynthesizer
from voice_engine.synthesis.tts_engine import TTSEngine

logger = logging.getLogger(__name__)


class VoiceEngine:
    """
    Single entry point for all voice generation operations.
    Orchestrates: preprocessing -> synthesis -> postprocessing.

    Usage:
        engine = VoiceEngine()
        engine.load_model()
        engine.generate(text="Namaste doston", language="hi", output_path="output/greeting.wav")
        engine.unload_model()
    """

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or Config()
        self.config.ensure_directories()
        self.model_manager = ModelManager(self.config)
        self.text_processor = TextProcessor(self.config)
        self.language_detector = LanguageDetector()
        self.script_parser = ScriptParser()
        self.tts_engine: Optional[TTSEngine] = None
        self.chunk_synthesizer: Optional[ChunkSynthesizer] = None

    def load_model(self) -> None:
        """Load XTTS-v2 onto GPU. ~2-3GB VRAM."""
        logger.info("Loading XTTS-v2 model...")
        self.model_manager.load_model()
        self.tts_engine = TTSEngine(self.model_manager)
        self.tts_engine.initialize()
        self.chunk_synthesizer = ChunkSynthesizer(self.tts_engine, self.config)
        logger.info("Voice engine ready")

    def unload_model(self) -> None:
        """Free GPU memory completely. Call before avatar engine."""
        logger.info("Unloading model...")
        self.model_manager.unload_model()
        self.tts_engine = None
        self.chunk_synthesizer = None
        logger.info("GPU memory freed")

    def generate(
        self,
        text: Optional[str] = None,
        script_file: Optional[str] = None,
        language: str = "auto",
        voice_sample: Optional[str] = None,
        voice_profile: Optional[str] = None,
        output_path: str = "output/output.wav",
        speed: float = 1.0,
        normalize_loudness: bool = True,
        reduce_noise: bool = True,
    ) -> Dict[str, Any]:
        """
        Full pipeline: text -> chunks -> TTS -> post-process -> save.

        Args:
            text: Direct text input.
            script_file: Path to script file (.txt, .md, .srt).
            language: "hi", "en", "hinglish", or "auto" for detection.
            voice_sample: Path to WAV file for voice cloning.
            voice_profile: Path to saved voice profile JSON.
            output_path: Where to save the output audio.
            speed: Speech speed multiplier.
            normalize_loudness: Apply loudness normalization.
            reduce_noise: Apply noise reduction.

        Returns:
            Dict with output_path, duration, language, chunks, processing time.
        """
        start_time = time.time()

        if self.chunk_synthesizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Step 1: Get text from input or file
        if script_file:
            parsed = self.script_parser.parse(script_file)
            input_text = parsed["full_text"]
            logger.info(
                "Parsed %s: %d words, est. %.1fs",
                parsed["format"],
                parsed["word_count"],
                parsed["estimated_duration_seconds"],
            )
        elif text:
            input_text = text
        else:
            raise ValueError("Either 'text' or 'script_file' must be provided")

        # Step 2: Detect language
        if language == "auto":
            language = self.language_detector.detect(input_text)
            logger.info("Auto-detected language: %s", language)

        # Map hinglish to hi for XTTS-v2
        tts_language = "hi" if language == "hinglish" else language

        # Step 3-4: Clean, normalize, and chunk text
        chunks = self.text_processor.process(input_text, tts_language)

        if not chunks:
            raise ValueError("No text chunks produced after preprocessing")

        logger.info("Text split into %d chunks", len(chunks))

        # Step 5: Resolve voice reference
        speaker_wav = voice_sample
        reference_wavs: Optional[List[str]] = None

        if voice_profile:
            reference_wavs = self._load_profile_segments(voice_profile)

        # Step 6-7: Synthesize all chunks
        def progress(current: int, total: int, elapsed: float) -> None:
            logger.info(
                "Progress: %d/%d chunks (%.1fs elapsed)", current, total, elapsed
            )

        audio = self.chunk_synthesizer.synthesize_all(
            chunks=chunks,
            speaker_wav=speaker_wav,
            reference_wavs=reference_wavs,
            speed=speed,
            progress_callback=progress,
        )

        # Step 8-9: Post-processing (Phase 3 modules, basic for now)
        # Loudness normalization and noise reduction will be added in Phase 3

        # Step 10: Save output
        output_path = self._save_audio(audio, output_path)

        processing_time = time.time() - start_time
        duration = len(audio) / self.config.sample_rate

        result = {
            "output_path": output_path,
            "duration_seconds": round(duration, 2),
            "language_detected": language,
            "chunks_processed": len(chunks),
            "processing_time_seconds": round(processing_time, 2),
        }

        logger.info(
            "Generation complete: %.1fs audio in %.1fs (%.1fx realtime)",
            duration,
            processing_time,
            duration / processing_time if processing_time > 0 else 0,
        )

        return result

    def create_voice_profile(
        self,
        audio_paths: List[str],
        profile_name: str,
        num_segments: int = 10,
    ) -> str:
        """
        Build a reusable voice profile from audio recordings (Phase 2).

        Args:
            audio_paths: List of audio file paths.
            profile_name: Name for the profile.
            num_segments: Number of segments to extract.

        Returns:
            Path to saved .json profile.
        """
        raise NotImplementedError("Voice profiles are Phase 2. Coming soon.")

    def list_profiles(self) -> List[Dict]:
        """List all saved voice profiles with metadata (Phase 2)."""
        raise NotImplementedError("Voice profiles are Phase 2. Coming soon.")

    def test_profile(
        self, profile_name: str, test_text: str, language: str = "hi"
    ) -> str:
        """Quick test generation with a profile (Phase 2)."""
        raise NotImplementedError("Voice profiles are Phase 2. Coming soon.")

    def _save_audio(self, audio: np.ndarray, output_path: str) -> str:
        """Save audio array to file."""
        Path(os.path.dirname(output_path) or ".").mkdir(parents=True, exist_ok=True)

        sf.write(output_path, audio, self.config.sample_rate)
        logger.info("Saved audio to %s", output_path)
        return output_path

    def _load_profile_segments(self, profile_path: str) -> List[str]:
        """Load segment WAV paths from a voice profile JSON (Phase 2 stub)."""
        import json

        if not os.path.exists(profile_path):
            raise FileNotFoundError(f"Voice profile not found: {profile_path}")

        with open(profile_path, "r", encoding="utf-8") as f:
            profile = json.load(f)

        segments = profile.get("segments", [])
        return [seg["path"] for seg in segments if os.path.exists(seg["path"])]
