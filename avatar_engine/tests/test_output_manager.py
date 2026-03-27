"""Tests for OutputManager module."""

import os
import shutil
import tempfile

import numpy as np
import pytest

from avatar_engine.src.config import Config
from avatar_engine.src.output_manager import OutputError, OutputManager


@pytest.fixture
def output_mgr(tmp_path):
    config = Config(output_dir=str(tmp_path / "output"))
    config.ensure_directories()
    return OutputManager(config)


@pytest.fixture
def test_video_path():
    """Create a minimal test video using ffmpeg if available."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg not installed")

    import subprocess
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    # Generate 2 seconds of black video with silent audio
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=256x256:d=2:r=25",
        "-f", "lavfi", "-i", "anullsrc=r=22050:cl=mono",
        "-t", "2",
        "-c:v", "libx264", "-c:a", "aac",
        "-shortest",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        os.unlink(path)
        pytest.skip(f"Could not create test video: {result.stderr[:200]}")

    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def test_audio_path():
    """Create a test WAV file."""
    import soundfile as sf
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sr = 22050
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration))
    audio = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)
    sf.write(path, audio, sr)
    yield path
    if os.path.exists(path):
        os.unlink(path)


class TestAutoName:
    def test_auto_name_has_timestamp(self, output_mgr):
        name = output_mgr.auto_name("avatar")
        assert "avatar_" in name
        assert name.endswith(".mp4")

    def test_auto_name_custom_prefix(self, output_mgr):
        name = output_mgr.auto_name("test_video")
        assert "test_video_" in name


class TestGetVideoInfo:
    def test_info_returns_dict(self, output_mgr, test_video_path):
        info = output_mgr.get_video_info(test_video_path)
        assert isinstance(info, dict)
        assert "duration_sec" in info
        assert "file_size_mb" in info
        assert info["duration_sec"] > 0

    def test_info_has_resolution(self, output_mgr, test_video_path):
        info = output_mgr.get_video_info(test_video_path)
        assert info.get("width") == 256
        assert info.get("height") == 256

    def test_info_missing_file_raises(self, output_mgr):
        with pytest.raises(OutputError, match="not found"):
            output_mgr.get_video_info("/nonexistent/video.mp4")


class TestEncode:
    def test_encode_video_audio(self, output_mgr, test_video_path, test_audio_path, tmp_path):
        output = str(tmp_path / "encoded.mp4")
        result = output_mgr.encode(test_video_path, test_audio_path, output)
        assert os.path.isfile(result)
        assert os.path.getsize(result) > 0


class TestCheckFfmpeg:
    def test_check_ffmpeg_passes(self, output_mgr):
        if shutil.which("ffmpeg"):
            output_mgr._check_ffmpeg()  # Should not raise
        else:
            with pytest.raises(OutputError, match="FFmpeg not found"):
                output_mgr._check_ffmpeg()
