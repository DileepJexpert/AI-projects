"""Tests for Config module."""

import pytest

from avatar_engine.src.config import Config


class TestConfig:
    def test_default_values(self):
        config = Config()
        assert config.device == "cuda"
        assert config.max_vram_gb == 8.0
        assert config.min_face_size_px == 256
        assert config.default_output_size == 512
        assert config.default_fps == 25
        assert config.default_crf == 18
        assert config.sadtalker_still_mode is True

    def test_custom_values(self):
        config = Config(device="cpu", default_fps=30, default_output_size=256)
        assert config.device == "cpu"
        assert config.default_fps == 30
        assert config.default_output_size == 256

    def test_get_format_resolution(self):
        config = Config()
        assert config.get_format_resolution("youtube_landscape") == (1920, 1080)
        assert config.get_format_resolution("youtube_shorts") == (1080, 1920)
        assert config.get_format_resolution("instagram_square") == (1080, 1080)

    def test_unknown_format_raises(self):
        config = Config()
        with pytest.raises(ValueError, match="Unknown format"):
            config.get_format_resolution("tiktok")

    def test_ensure_directories(self, tmp_path):
        config = Config(
            photos_dir=str(tmp_path / "photos"),
            backgrounds_dir=str(tmp_path / "backgrounds"),
            output_dir=str(tmp_path / "output"),
            models_dir=str(tmp_path / "models"),
            sadtalker_checkpoint_dir=str(tmp_path / "models" / "sadtalker"),
            wav2lip_checkpoint=str(tmp_path / "models" / "wav2lip" / "model.pth"),
            gfpgan_model_path=str(tmp_path / "models" / "gfpgan" / "model.pth"),
        )
        config.ensure_directories()
        assert (tmp_path / "photos").exists()
        assert (tmp_path / "output").exists()
        assert (tmp_path / "models" / "sadtalker").exists()

    def test_get_output_path(self):
        config = Config(output_dir="output/")
        path = config.get_output_path("test.mp4")
        assert path == "output/test.mp4"

    def test_wav2lip_face_padding_default(self):
        config = Config()
        assert config.wav2lip_face_padding == [0, 10, 0, 0]
