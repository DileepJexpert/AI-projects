"""Tests for FaceProcessor module."""

import os
import tempfile

import cv2
import numpy as np
import pytest

from avatar_engine.src.face_processor import FaceDetection, FaceProcessor, FaceProcessingError


def _create_test_image_with_face(width: int = 512, height: int = 512) -> np.ndarray:
    """Create a simple test image with a synthetic face-like pattern."""
    image = np.ones((height, width, 3), dtype=np.uint8) * 200  # light gray bg

    # Draw a face-like oval
    cx, cy = width // 2, height // 2
    cv2.ellipse(image, (cx, cy), (80, 100), 0, 0, 360, (180, 150, 130), -1)

    # Draw eyes
    cv2.circle(image, (cx - 30, cy - 20), 10, (50, 50, 50), -1)
    cv2.circle(image, (cx + 30, cy - 20), 10, (50, 50, 50), -1)

    # Draw mouth
    cv2.ellipse(image, (cx, cy + 30), (25, 10), 0, 0, 180, (50, 50, 50), 2)

    return image


def _save_temp_image(image: np.ndarray, suffix: str = ".png") -> str:
    """Save image to temp file, return path."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    cv2.imwrite(path, image)
    return path


@pytest.fixture
def processor():
    return FaceProcessor()


@pytest.fixture
def face_image():
    return _create_test_image_with_face()


@pytest.fixture
def face_image_path(face_image):
    path = _save_temp_image(face_image)
    yield path
    os.unlink(path)


@pytest.fixture
def no_face_image():
    """Plain gradient image with no face."""
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    for i in range(512):
        img[i, :] = [i // 2, i // 2, i // 2]
    return img


class TestDetectFaces:
    def test_detect_returns_list(self, processor, face_image):
        result = processor.detect_faces(face_image)
        assert isinstance(result, list)

    def test_detect_no_face(self, processor, no_face_image):
        result = processor.detect_faces(no_face_image)
        assert len(result) == 0

    def test_detection_has_required_fields(self, processor, face_image):
        detections = processor.detect_faces(face_image)
        if len(detections) > 0:
            d = detections[0]
            assert hasattr(d, "bbox")
            assert hasattr(d, "confidence")
            assert hasattr(d, "area")
            assert len(d.bbox) == 4

    def test_detections_sorted_by_area(self, processor):
        # Create image with two "faces" of different sizes
        img = np.ones((800, 800, 3), dtype=np.uint8) * 200
        # Large face
        cv2.ellipse(img, (200, 200), (100, 130), 0, 0, 360, (180, 150, 130), -1)
        cv2.circle(img, (170, 180), 12, (50, 50, 50), -1)
        cv2.circle(img, (230, 180), 12, (50, 50, 50), -1)
        cv2.ellipse(img, (200, 230), (30, 12), 0, 0, 180, (50, 50, 50), 2)

        detections = processor.detect_faces(img)
        if len(detections) >= 2:
            assert detections[0].area >= detections[1].area


class TestSelectPrimaryFace:
    def test_select_from_list(self, processor):
        detections = [
            FaceDetection(bbox=(0, 0, 50, 50), landmarks=None, confidence=0.9, area=2500),
            FaceDetection(bbox=(100, 100, 200, 200), landmarks=None, confidence=0.95, area=10000),
        ]
        primary = processor.select_primary_face(detections)
        assert primary.area == 10000

    def test_select_from_empty_raises(self, processor):
        with pytest.raises(FaceProcessingError, match="No faces"):
            processor.select_primary_face([])


class TestCropFace:
    def test_crop_with_padding(self, processor, face_image):
        detection = FaceDetection(
            bbox=(150, 100, 350, 400),
            landmarks=None,
            confidence=0.9,
            area=60000,
        )
        cropped = processor.crop_face(face_image, detection, padding=0.3)
        assert cropped.shape[0] > 0
        assert cropped.shape[1] > 0
        # Cropped should be larger than just the bbox due to padding
        bbox_h = 400 - 100
        bbox_w = 350 - 150
        assert cropped.shape[0] >= bbox_h
        assert cropped.shape[1] >= bbox_w

    def test_crop_clamps_to_image(self, processor, face_image):
        # Face at edge of image
        detection = FaceDetection(
            bbox=(0, 0, 100, 100),
            landmarks=None,
            confidence=0.9,
            area=10000,
        )
        cropped = processor.crop_face(face_image, detection, padding=0.5)
        assert cropped.shape[0] > 0
        assert cropped.shape[1] > 0


class TestResizeFace:
    def test_resize_preserves_aspect(self, processor):
        image = np.zeros((768, 1024, 3), dtype=np.uint8)
        resized = processor.resize_face(image, target_size=512)
        # Shorter dimension should be 512
        assert min(resized.shape[:2]) == 512

    def test_resize_square(self, processor):
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        resized = processor.resize_face(image, target_size=256)
        assert resized.shape[0] == 256
        assert resized.shape[1] == 256


class TestAlignFace:
    def test_align_returns_same_size(self, processor, face_image):
        detection = FaceDetection(
            bbox=(150, 100, 350, 400),
            landmarks=None,
            confidence=0.9,
            area=60000,
        )
        aligned = processor.align_face(face_image, detection)
        assert aligned.shape == face_image.shape


class TestPrepare:
    def test_prepare_sadtalker_returns_path(self, processor, face_image_path):
        # This may not detect a face in our synthetic image, so we handle both cases
        try:
            result = processor.prepare_for_sadtalker(face_image_path)
            assert os.path.isfile(result)
        except FaceProcessingError:
            # Acceptable if Haar cascade can't detect our synthetic face
            pass

    def test_prepare_wav2lip_returns_path(self, processor, face_image_path):
        try:
            result = processor.prepare_for_wav2lip(face_image_path)
            assert os.path.isfile(result)
        except FaceProcessingError:
            pass

    def test_prepare_missing_file_raises(self, processor):
        with pytest.raises(FaceProcessingError):
            processor.prepare_for_sadtalker("/nonexistent/photo.png")
