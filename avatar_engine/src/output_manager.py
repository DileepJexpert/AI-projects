"""Video encoding, format conversion, and output management."""

import datetime
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from avatar_engine.src.config import Config

logger = logging.getLogger(__name__)


class OutputError(Exception):
    """Raised when output operations fail."""
    pass


class OutputManager:
    """Handle video encoding, format conversion, and file management."""

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or Config()

    def encode(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
        fps: Optional[int] = None,
        codec: Optional[str] = None,
        crf: Optional[int] = None,
    ) -> str:
        """
        Encode video with audio using FFmpeg.

        Args:
            video_path: Path to input video (or frame sequence).
            audio_path: Path to audio file.
            output_path: Path to save encoded video.
            fps: Frames per second (default from config).
            codec: Video codec (default from config).
            crf: Constant Rate Factor for quality (default from config).

        Returns:
            Path to encoded video.

        Raises:
            OutputError: If encoding fails.
        """
        self._check_ffmpeg()

        fps = fps or self.config.default_fps
        codec = codec or self.config.default_video_codec
        crf = crf or self.config.default_crf

        Path(os.path.dirname(output_path) or ".").mkdir(
            parents=True, exist_ok=True
        )

        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-c:v", codec,
            "-crf", str(crf),
            "-preset", "medium",
            "-c:a", "aac",
            "-b:a", self.config.audio_bitrate,
            "-shortest",
            output_path,
        ]

        logger.info("Encoding video: %s", " ".join(cmd))

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.subprocess_timeout_sec,
            )
        except subprocess.TimeoutExpired:
            raise OutputError("FFmpeg encoding timed out")
        except FileNotFoundError:
            raise OutputError(
                "FFmpeg not found. Install it: "
                "sudo apt install ffmpeg (Linux) or conda install ffmpeg"
            )

        if result.returncode != 0:
            raise OutputError(
                f"FFmpeg encoding failed (exit code {result.returncode}): "
                f"{result.stderr[:500]}"
            )

        logger.info("Encoded video: %s", output_path)
        return output_path

    def merge_audio_video(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
    ) -> str:
        """
        Merge separate video and audio files without re-encoding video.

        Args:
            video_path: Path to video file.
            audio_path: Path to audio file.
            output_path: Path to save merged file.

        Returns:
            Path to merged video.
        """
        self._check_ffmpeg()

        Path(os.path.dirname(output_path) or ".").mkdir(
            parents=True, exist_ok=True
        )

        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", self.config.audio_bitrate,
            "-shortest",
            output_path,
        ]

        result = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=self.config.subprocess_timeout_sec,
        )

        if result.returncode != 0:
            raise OutputError(
                f"Audio-video merge failed: {result.stderr[:500]}"
            )

        return output_path

    def get_video_info(self, path: str) -> Dict[str, Any]:
        """
        Get video file information using ffprobe.

        Args:
            path: Path to video file.

        Returns:
            Dict with duration, width, height, fps, codec, file_size_mb.
        """
        self._check_ffmpeg()

        if not os.path.isfile(path):
            raise OutputError(f"Video file not found: {path}")

        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            path,
        ]

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30
            )
        except FileNotFoundError:
            raise OutputError("ffprobe not found. Install ffmpeg.")

        if result.returncode != 0:
            raise OutputError(f"ffprobe failed: {result.stderr[:300]}")

        import json
        data = json.loads(result.stdout)

        # Extract video stream info
        video_stream = None
        for stream in data.get("streams", []):
            if stream.get("codec_type") == "video":
                video_stream = stream
                break

        format_info = data.get("format", {})
        duration = float(format_info.get("duration", 0))
        file_size = int(format_info.get("size", 0))

        info = {
            "path": path,
            "duration_sec": round(duration, 2),
            "file_size_mb": round(file_size / (1024 * 1024), 2),
        }

        if video_stream:
            info["width"] = int(video_stream.get("width", 0))
            info["height"] = int(video_stream.get("height", 0))
            info["codec"] = video_stream.get("codec_name", "unknown")
            # Parse fps from r_frame_rate (e.g. "25/1")
            fps_str = video_stream.get("r_frame_rate", "25/1")
            try:
                num, den = fps_str.split("/")
                info["fps"] = round(int(num) / int(den), 2)
            except (ValueError, ZeroDivisionError):
                info["fps"] = 25.0

        return info

    def auto_name(self, prefix: str = "avatar") -> str:
        """
        Generate a timestamped output filename.

        Args:
            prefix: Filename prefix.

        Returns:
            Full path like "output/avatar_20260327_103045.mp4".
        """
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{prefix}_{timestamp}.{self.config.default_video_format}"
        return os.path.join(self.config.output_dir, filename)

    def convert_format(
        self, input_path: str, output_format: str
    ) -> str:
        """
        Convert video to a different format.

        Args:
            input_path: Path to input video.
            output_format: Target format (mp4, webm, avi).

        Returns:
            Path to converted video.
        """
        self._check_ffmpeg()

        base = os.path.splitext(input_path)[0]
        output_path = f"{base}.{output_format}"

        cmd = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-c:v", "libx264" if output_format == "mp4" else "libvpx-vp9",
            "-c:a", "aac" if output_format == "mp4" else "libopus",
            output_path,
        ]

        result = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=self.config.subprocess_timeout_sec,
        )

        if result.returncode != 0:
            raise OutputError(
                f"Format conversion failed: {result.stderr[:500]}"
            )

        return output_path

    def _check_ffmpeg(self) -> None:
        """Verify FFmpeg is installed."""
        if shutil.which("ffmpeg") is None:
            raise OutputError(
                "FFmpeg not found. Install it:\n"
                "  Linux: sudo apt install ffmpeg\n"
                "  macOS: brew install ffmpeg\n"
                "  Windows: conda install ffmpeg"
            )
