"""Face detection, alignment, cropping for avatar generation."""

import logging
import os
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FaceDetection:
    """A detected face with bounding box and landmarks."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    landmarks: Optional[np.ndarray]  # 68 facial landmarks or None
    confidence: float
    area: int  # bbox area in pixels


class FaceProcessingError(Exception):
    """Raised when face processing fails."""
    pass


class FaceProcessor:
    """Face detection, alignment, cropping, and preparation for animation engines."""

    def __init__(
        self,
        min_face_size: int = 256,
        detection_confidence: float = 0.9,
    ) -> None:
        self.min_face_size = min_face_size
        self.detection_confidence = detection_confidence
        self._cascade: Optional[cv2.CascadeClassifier] = None

    def detect_faces(self, image: np.ndarray) -> List[FaceDetection]:
        """
        Detect all faces in an image using OpenCV Haar cascade.

        Args:
            image: BGR image array.

        Returns:
            List of FaceDetection objects sorted by area (largest first).
        """
        if self._cascade is None:
            cascade_path = (
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self._cascade = cv2.CascadeClassifier(cascade_path)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        raw_faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        detections: List[FaceDetection] = []

        if isinstance(raw_faces, np.ndarray) and len(raw_faces) > 0:
            for x, y, w, h in raw_faces:
                detection = FaceDetection(
                    bbox=(int(x), int(y), int(x + w), int(y + h)),
                    landmarks=None,
                    confidence=self.detection_confidence,
                    area=int(w * h),
                )
                detections.append(detection)

        # Sort by area, largest first
        detections.sort(key=lambda d: d.area, reverse=True)

        logger.info("Detected %d face(s)", len(detections))
        return detections

    def select_primary_face(
        self, detections: List[FaceDetection]
    ) -> FaceDetection:
        """
        Select the primary (largest) face from detections.

        Args:
            detections: List of FaceDetection objects.

        Returns:
            The largest face detection.

        Raises:
            FaceProcessingError: If no faces detected.
        """
        if not detections:
            raise FaceProcessingError(
                "No faces detected. Use a clear, front-facing photo."
            )

        primary = max(detections, key=lambda d: d.area)
        logger.info(
            "Selected primary face: bbox=%s, area=%d",
            primary.bbox,
            primary.area,
        )
        return primary

    def crop_face(
        self,
        image: np.ndarray,
        detection: FaceDetection,
        padding: float = 0.3,
    ) -> np.ndarray:
        """
        Crop face from image with padding around the bounding box.

        Args:
            image: BGR image array.
            detection: FaceDetection with bbox.
            padding: Fraction of face size to add as padding (0.3 = 30%).

        Returns:
            Cropped face image.
        """
        h, w = image.shape[:2]
        x1, y1, x2, y2 = detection.bbox
        face_w = x2 - x1
        face_h = y2 - y1

        # Add padding
        pad_x = int(face_w * padding)
        pad_y = int(face_h * padding)

        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(w, x2 + pad_x)
        crop_y2 = min(h, y2 + pad_y)

        cropped = image[crop_y1:crop_y2, crop_x1:crop_x2]

        logger.debug(
            "Cropped face: (%d,%d)-(%d,%d) with padding=%.1f",
            crop_x1, crop_y1, crop_x2, crop_y2, padding,
        )
        return cropped

    def align_face(
        self, image: np.ndarray, detection: FaceDetection
    ) -> np.ndarray:
        """
        Align face so eyes are horizontal.

        Uses eye detection to determine rotation angle. If eye detection
        fails, returns the original image unchanged.

        Args:
            image: BGR image array.
            detection: FaceDetection with bbox.

        Returns:
            Rotated image with eyes aligned horizontally.
        """
        x1, y1, x2, y2 = detection.bbox

        # Use eye cascade for alignment
        eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

        face_roi = image[y1:y2, x1:x2]
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

        eyes = eye_cascade.detectMultiScale(
            gray_face, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20)
        )

        if len(eyes) < 2:
            logger.debug("Could not detect both eyes, skipping alignment")
            return image

        # Sort eyes by x-coordinate (left to right)
        eyes_sorted = sorted(eyes, key=lambda e: e[0])
        left_eye = eyes_sorted[0]
        right_eye = eyes_sorted[1]

        # Calculate center of each eye
        left_center = (
            x1 + left_eye[0] + left_eye[2] // 2,
            y1 + left_eye[1] + left_eye[3] // 2,
        )
        right_center = (
            x1 + right_eye[0] + right_eye[2] // 2,
            y1 + right_eye[1] + right_eye[3] // 2,
        )

        # Calculate angle
        dy = right_center[1] - left_center[1]
        dx = right_center[0] - left_center[0]
        angle = np.degrees(np.arctan2(dy, dx))

        if abs(angle) < 1.0:
            logger.debug("Face already aligned (angle=%.1f°)", angle)
            return image

        # Rotate around center of face
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        aligned = cv2.warpAffine(
            image, rotation_matrix, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        logger.info("Aligned face by %.1f degrees", angle)
        return aligned

    def resize_face(
        self, image: np.ndarray, target_size: int = 512
    ) -> np.ndarray:
        """
        Resize image maintaining aspect ratio so the shorter side = target_size.

        Args:
            image: BGR image array.
            target_size: Target size for shorter dimension.

        Returns:
            Resized image.
        """
        h, w = image.shape[:2]

        if w <= h:
            new_w = target_size
            new_h = int(h * target_size / w)
        else:
            new_h = target_size
            new_w = int(w * target_size / h)

        resized = cv2.resize(
            image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4
        )

        logger.debug("Resized: %dx%d -> %dx%d", w, h, new_w, new_h)
        return resized

    def prepare_for_sadtalker(
        self, image_path: str, output_size: int = 512
    ) -> str:
        """
        Full preparation pipeline for SadTalker: detect -> align -> resize -> save.

        Args:
            image_path: Path to source image.
            output_size: Target output size.

        Returns:
            Path to prepared temporary image file.

        Raises:
            FaceProcessingError: If no face detected.
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FaceProcessingError(f"Could not load image: {image_path}")

        detections = self.detect_faces(image)
        primary = self.select_primary_face(detections)

        aligned = self.align_face(image, primary)
        resized = self.resize_face(aligned, output_size)

        # Save to temp file
        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, "prepared_sadtalker.png")
        cv2.imwrite(temp_path, resized)

        logger.info("Prepared for SadTalker: %s", temp_path)
        return temp_path

    def prepare_for_wav2lip(
        self, image_path: str, output_size: int = 512
    ) -> str:
        """
        Full preparation pipeline for Wav2Lip: detect -> crop -> resize -> save.

        Args:
            image_path: Path to source image.
            output_size: Target output size.

        Returns:
            Path to prepared temporary image file.

        Raises:
            FaceProcessingError: If no face detected.
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FaceProcessingError(f"Could not load image: {image_path}")

        detections = self.detect_faces(image)
        primary = self.select_primary_face(detections)

        cropped = self.crop_face(image, primary, padding=0.3)
        resized = self.resize_face(cropped, output_size)

        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, "prepared_wav2lip.png")
        cv2.imwrite(temp_path, resized)

        logger.info("Prepared for Wav2Lip: %s", temp_path)
        return temp_path
