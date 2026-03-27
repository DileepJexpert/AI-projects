"""Abstract base class for animation engines."""

from abc import ABC, abstractmethod
from typing import Tuple


class AnimationEngine(ABC):
    """Interface for animation engines (SadTalker, Wav2Lip, etc.)."""

    @abstractmethod
    def check_installation(self) -> Tuple[bool, str]:
        """
        Check if the engine is properly installed.

        Returns:
            Tuple of (is_ready, message).
        """

    @abstractmethod
    def generate(
        self,
        photo_path: str,
        audio_path: str,
        output_path: str,
        **kwargs,
    ) -> str:
        """
        Generate a talking head video from photo + audio.

        Args:
            photo_path: Path to face photo.
            audio_path: Path to audio file.
            output_path: Path to save output video.
            **kwargs: Engine-specific parameters.

        Returns:
            Path to the generated video file.
        """

    @abstractmethod
    def get_vram_usage_gb(self) -> float:
        """
        Get estimated VRAM usage in GB.

        Returns:
            Estimated VRAM usage.
        """
