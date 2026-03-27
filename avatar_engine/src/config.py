"""All configuration constants for Avatar Engine."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Config:
    """Single source of truth for all avatar engine settings."""

    # -- Hardware --
    device: str = "cuda"
    max_vram_gb: float = 8.0

    # -- Face Processing --
    min_face_size_px: int = 256
    default_output_size: int = 512
    face_detection_confidence: float = 0.9

    # -- SadTalker --
    sadtalker_checkpoint_dir: str = "models/sadtalker/"
    sadtalker_expression_scale: float = 1.0
    sadtalker_preprocess: str = "crop"  # crop | resize | full
    sadtalker_still_mode: bool = True
    sadtalker_pose_style: int = 0  # 0-45
    sadtalker_batch_size: int = 2

    # -- Wav2Lip --
    wav2lip_checkpoint: str = "models/wav2lip/wav2lip_gan.pth"
    wav2lip_face_padding: List[int] = field(
        default_factory=lambda: [0, 10, 0, 0]
    )  # [top, bottom, left, right]
    wav2lip_smooth: bool = False

    # -- Enhancement (GFPGAN) --
    gfpgan_model_path: str = "models/gfpgan/GFPGANv1.4.pth"
    gfpgan_upscale: int = 2

    # -- Video Output --
    default_fps: int = 25
    default_video_codec: str = "libx264"
    default_video_format: str = "mp4"
    default_crf: int = 18
    audio_bitrate: str = "192k"
    subprocess_timeout_sec: int = 600  # 10 minutes

    # -- Subtitles --
    subtitle_font: str = "Arial"
    subtitle_font_size: int = 32
    subtitle_color: str = "white"
    subtitle_bg_color: str = "black"
    subtitle_bg_opacity: float = 0.6
    subtitle_position: str = "bottom"

    # -- Paths --
    photos_dir: str = "photos/"
    backgrounds_dir: str = "backgrounds/"
    output_dir: str = "output/"
    models_dir: str = "models/"

    # -- Platform Output Formats --
    # Defined as (width, height) tuples
    output_formats: dict = field(default_factory=lambda: {
        "youtube_landscape": (1920, 1080),
        "youtube_shorts": (1080, 1920),
        "instagram_reel": (1080, 1920),
        "instagram_square": (1080, 1080),
    })

    def ensure_directories(self) -> None:
        """Create required directories if they don't exist."""
        for dir_path in [
            self.photos_dir,
            self.backgrounds_dir,
            self.output_dir,
            self.models_dir,
            self.sadtalker_checkpoint_dir,
            os.path.dirname(self.wav2lip_checkpoint) or "models/wav2lip",
            os.path.dirname(self.gfpgan_model_path) or "models/gfpgan",
        ]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)

    def get_output_path(self, filename: str) -> str:
        """Build full output path for a given filename."""
        return os.path.join(self.output_dir, filename)

    def get_photo_path(self, filename: str) -> str:
        """Build full path for a photo file."""
        return os.path.join(self.photos_dir, filename)

    def get_format_resolution(self, format_name: str) -> tuple:
        """
        Get (width, height) for a named output format.

        Args:
            format_name: One of youtube_landscape, youtube_shorts, etc.

        Returns:
            (width, height) tuple.

        Raises:
            ValueError: If format_name is not recognized.
        """
        if format_name not in self.output_formats:
            raise ValueError(
                f"Unknown format '{format_name}'. "
                f"Available: {list(self.output_formats.keys())}"
            )
        return self.output_formats[format_name]
