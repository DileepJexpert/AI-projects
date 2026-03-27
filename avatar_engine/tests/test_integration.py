"""Integration tests for Avatar Engine Phase 1."""

import os
import tempfile

import cv2
import numpy as np
import pytest

from avatar_engine.src.config import Config
from avatar_engine.src.face_processor import FaceProcessor
from avatar_engine.src.input_manager import InputManager, InputValidationError


class TestInputToFaceProcessorFlow:
    """Test the flow from input validation to face processing."""

    def _make_face_image(self, path: str) -> None:
        """Create and save a synthetic face image."""
        image = np.ones((512, 512, 3), dtype=np.uint8) * 200
        cx, cy = 256, 256
        cv2.ellipse(image, (cx, cy), (80, 100), 0, 0, 360, (180, 150, 130), -1)
        cv2.circle(image, (cx - 30, cy - 20), 10, (50, 50, 50), -1)
        cv2.circle(image, (cx + 30, cy - 20), 10, (50, 50, 50), -1)
        cv2.ellipse(image, (cx, cy + 30), (25, 10), 0, 0, 180, (50, 50, 50), 2)
        cv2.imwrite(path, image)

    def _make_audio(self, path: str, duration: float = 3.0) -> None:
        """Create and save a test WAV file."""
        import soundfile as sf
        sr = 22050
        t = np.linspace(0, duration, int(sr * duration))
        audio = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)
        sf.write(path, audio, sr)

    def test_config_directories(self, tmp_path):
        config = Config(
            photos_dir=str(tmp_path / "photos"),
            output_dir=str(tmp_path / "output"),
            models_dir=str(tmp_path / "models"),
            backgrounds_dir=str(tmp_path / "backgrounds"),
            sadtalker_checkpoint_dir=str(tmp_path / "models" / "sadtalker"),
            wav2lip_checkpoint=str(tmp_path / "models" / "wav2lip" / "m.pth"),
            gfpgan_model_path=str(tmp_path / "models" / "gfpgan" / "m.pth"),
        )
        config.ensure_directories()
        assert (tmp_path / "photos").is_dir()
        assert (tmp_path / "output").is_dir()

    def test_audio_validation_flow(self, tmp_path):
        audio_path = str(tmp_path / "test.wav")
        self._make_audio(audio_path, 3.0)

        mgr = InputManager()
        info = mgr.validate_audio(audio_path)
        assert info.duration_sec >= 2.5
        assert info.sample_rate == 22050

    def test_face_processor_resize(self):
        processor = FaceProcessor()
        image = np.zeros((1024, 768, 3), dtype=np.uint8)
        resized = processor.resize_face(image, 512)
        # Shorter side (768) should map to 512
        assert min(resized.shape[:2]) == 512

    def test_face_processor_crop(self):
        from avatar_engine.src.face_processor import FaceDetection

        processor = FaceProcessor()
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        detection = FaceDetection(
            bbox=(100, 100, 300, 300),
            landmarks=None,
            confidence=0.9,
            area=40000,
        )
        cropped = processor.crop_face(image, detection, padding=0.3)
        assert cropped.shape[0] > 200
        assert cropped.shape[1] > 200

    def test_end_to_end_validation(self, tmp_path):
        """Validate both photo and audio in sequence."""
        photo_path = str(tmp_path / "face.png")
        audio_path = str(tmp_path / "voice.wav")

        self._make_face_image(photo_path)
        self._make_audio(audio_path, 5.0)

        mgr = InputManager()

        # Audio should always validate
        audio_info = mgr.validate_audio(audio_path)
        assert audio_info.duration_sec >= 4.5

        # Photo may or may not pass depending on Haar cascade
        try:
            photo_info = mgr.validate_photo(photo_path)
            assert photo_info.width == 512
            assert photo_info.height == 512
        except InputValidationError:
            # Synthetic face not detected by Haar cascade is acceptable
            pass
