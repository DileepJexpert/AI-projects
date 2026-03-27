"""Configuration constants for Voice Engine. Single source of truth."""

from dataclasses import dataclass, field
import os
from pathlib import Path


@dataclass
class Config:
    """All configuration for the Voice Engine pipeline."""

    # -- Model --
    model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    device: str = "auto"  # "auto", "cuda", "cpu"
    max_vram_gb: float = 4.0  # Leave headroom for avatar engine

    # -- Audio --
    sample_rate: int = 22050
    output_format: str = "wav"  # "wav" or "mp3"
    mp3_bitrate: int = 192

    # -- Text Processing --
    max_chunk_chars: int = 250  # XTTS-v2 optimal chunk size
    default_language: str = "hi"

    # -- Synthesis --
    default_speed: float = 1.0
    temperature: float = 0.7  # Lower = more stable, less creative
    repetition_penalty: float = 5.0
    num_reference_segments: int = 3  # For multi-ref cloning

    # -- Post-processing --
    normalize_loudness: bool = True
    target_lufs: float = -16.0  # YouTube: -14, Podcast: -16
    reduce_noise: bool = True
    noise_reduction_strength: float = 0.3
    crossfade_ms: int = 50

    # -- Pause Durations (seconds) --
    pause_sentence: float = 0.3
    pause_paragraph: float = 0.6
    pause_question: float = 0.4
    pause_exclamation: float = 0.35

    # -- Voice Profiles --
    profiles_dir: str = "profiles/"
    max_profile_segments: int = 10
    segment_duration: float = 24.0  # XTTS-v2 optimal reference window
    min_segment_duration: float = 6.0  # XTTS-v2 minimum for cloning

    # -- Paths --
    output_dir: str = "output/"
    cache_dir: str = ".cache/"

    def ensure_directories(self) -> None:
        """Create required directories if they don't exist."""
        for dir_path in [self.profiles_dir, self.output_dir, self.cache_dir]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)

    def get_output_path(self, filename: str) -> str:
        """Build full output path for a given filename."""
        return os.path.join(self.output_dir, filename)

    def get_profile_path(self, profile_name: str) -> str:
        """Build full path for a voice profile directory."""
        return os.path.join(self.profiles_dir, profile_name)
