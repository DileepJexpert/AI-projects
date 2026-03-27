"""Tests for SadTalker engine (without actual model)."""

import pytest

from avatar_engine.src.animation.sadtalker import SadTalkerEngine
from avatar_engine.src.config import Config


class TestSadTalkerEngine:
    def test_check_installation_missing(self):
        """SadTalker not installed should return False."""
        config = Config(sadtalker_checkpoint_dir="/nonexistent/checkpoints")
        engine = SadTalkerEngine(config)
        ok, msg = engine.check_installation()
        assert ok is False
        assert len(msg) > 0

    def test_vram_usage(self):
        config = Config()
        engine = SadTalkerEngine(config)
        assert engine.get_vram_usage_gb() == 3.5

    def test_generate_missing_photo_raises(self):
        config = Config()
        engine = SadTalkerEngine(config)
        with pytest.raises(Exception):
            engine.generate(
                photo_path="/nonexistent/photo.png",
                audio_path="/nonexistent/audio.wav",
                output_path="/tmp/output.mp4",
            )

    def test_required_checkpoints_list(self):
        assert len(SadTalkerEngine.REQUIRED_CHECKPOINTS) > 0
        for ckpt in SadTalkerEngine.REQUIRED_CHECKPOINTS:
            assert ckpt.endswith((".pth", ".pth.tar", ".safetensors"))
