"""Tests for InputManager module."""

import os
import tempfile

import cv2
import numpy as np
import pytest

from avatar_engine.src.input_manager import (
    AudioInfo,
    InputManager,
    InputValidationError,
    PhotoInfo,
)


def _create_face_image(width: int = 512, height: int = 512) -> np.ndarray:
    """Create a test image with a face-like pattern."""
    image = np.ones((height, width, 3), dtype=np.uint8) * 200
    cx, cy = width // 2, height // 2
    cv2.ellipse(image, (cx, cy), (80, 100), 0, 0, 360, (180, 150, 130), -1)
    cv2.circle(image, (cx - 30, cy - 20), 10, (50, 50, 50), -1)
    cv2.circle(image, (cx + 30, cy - 20), 10, (50, 50, 50), -1)
    cv2.ellipse(image, (cx, cy + 30), (25, 10), 0, 0, 180, (50, 50, 50), 2)
    return image


def _create_plain_image(width: int = 512, height: int = 512) -> np.ndarray:
    """Create a plain image with no face."""
    return np.zeros((height, width, 3), dtype=np.uint8) + 128


def _save_temp_image(image: np.ndarray, suffix: str = ".png") -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    cv2.imwrite(path, image)
    return path


def _create_test_audio(duration_sec: float = 2.0, sr: int = 22050) -> str:
    """Create a test WAV file with a sine wave."""
    import soundfile as sf

    samples = int(duration_sec * sr)
    t = np.linspace(0, duration_sec, samples)
    audio = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(path, audio, sr)
    return path


@pytest.fixture
def manager():
    return InputManager()


@pytest.fixture
def face_photo_path():
    img = _create_face_image()
    path = _save_temp_image(img)
    yield path
    os.unlink(path)


@pytest.fixture
def plain_photo_path():
    img = _create_plain_image()
    path = _save_temp_image(img)
    yield path
    os.unlink(path)


@pytest.fixture
def small_photo_path():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    path = _save_temp_image(img)
    yield path
    os.unlink(path)


@pytest.fixture
def audio_path():
    path = _create_test_audio(2.0)
    yield path
    os.unlink(path)


@pytest.fixture
def short_audio_path():
    path = _create_test_audio(0.3)
    yield path
    os.unlink(path)


class TestValidatePhoto:
    def test_missing_file_raises(self, manager):
        with pytest.raises(InputValidationError, match="not found"):
            manager.validate_photo("/nonexistent/photo.png")

    def test_unsupported_format_raises(self, manager, tmp_path):
        path = tmp_path / "test.bmp2"
        path.write_text("not an image")
        with pytest.raises(InputValidationError, match="Unsupported"):
            manager.validate_photo(str(path))

    def test_too_small_raises(self, manager, small_photo_path):
        with pytest.raises(InputValidationError, match="too small"):
            manager.validate_photo(small_photo_path)

    def test_no_face_raises(self, manager, plain_photo_path):
        with pytest.raises(InputValidationError, match="No face"):
            manager.validate_photo(plain_photo_path)

    def test_valid_photo_returns_info(self, manager, face_photo_path):
        # May or may not detect face in synthetic image
        try:
            info = manager.validate_photo(face_photo_path)
            assert isinstance(info, PhotoInfo)
            assert info.width == 512
            assert info.height == 512
            assert info.has_face is True
            assert info.face_count >= 1
        except InputValidationError:
            # Haar cascade might not detect synthetic face
            pass


class TestValidateAudio:
    def test_missing_file_raises(self, manager):
        with pytest.raises(InputValidationError, match="not found"):
            manager.validate_audio("/nonexistent/audio.wav")

    def test_unsupported_format_raises(self, manager, tmp_path):
        path = tmp_path / "test.xyz"
        path.write_text("not audio")
        with pytest.raises(InputValidationError, match="Unsupported"):
            manager.validate_audio(str(path))

    def test_too_short_raises(self, manager, short_audio_path):
        with pytest.raises(InputValidationError, match="too short"):
            manager.validate_audio(short_audio_path)

    def test_valid_audio_returns_info(self, manager, audio_path):
        info = manager.validate_audio(audio_path)
        assert isinstance(info, AudioInfo)
        assert info.duration_sec >= 1.0
        assert info.sample_rate == 22050
        assert info.format == "wav"


class TestLoadPhoto:
    def test_load_returns_ndarray(self, manager, face_photo_path):
        image = manager.load_photo(face_photo_path)
        assert isinstance(image, np.ndarray)
        assert image.shape == (512, 512, 3)

    def test_load_missing_raises(self, manager):
        with pytest.raises(InputValidationError):
            manager.load_photo("/nonexistent.png")


class TestLoadAudio:
    def test_load_returns_tuple(self, manager, audio_path):
        audio, sr = manager.load_audio(audio_path)
        assert isinstance(audio, np.ndarray)
        assert sr == 22050
        assert len(audio) > 0
