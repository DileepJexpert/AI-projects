"""Photo/audio validation, format handling for Avatar Engine."""

import logging
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PhotoInfo:
    """Metadata about a validated photo."""

    path: str
    width: int
    height: int
    has_face: bool
    face_count: int
    face_bbox: Optional[Tuple[int, int, int, int]]  # (x, y, w, h)
    is_front_facing: bool


@dataclass
class AudioInfo:
    """Metadata about a validated audio file."""

    path: str
    duration_sec: float
    sample_rate: int
    channels: int
    format: str


class InputValidationError(Exception):
    """Raised when input validation fails."""
    pass


class InputManager:
    """Validate and load photo/audio inputs for avatar generation."""

    SUPPORTED_IMAGE_FORMATS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    SUPPORTED_AUDIO_FORMATS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}

    def __init__(self, min_face_size: int = 256) -> None:
        self.min_face_size = min_face_size
        self._face_cascade: Optional[cv2.CascadeClassifier] = None

    def validate_photo(self, path: str) -> PhotoInfo:
        """
        Validate a photo file for avatar generation.

        Checks:
        - File exists and is a supported image format
        - Image is loadable
        - Contains at least one face
        - Meets minimum resolution

        Args:
            path: Path to the image file.

        Returns:
            PhotoInfo with validation results.

        Raises:
            InputValidationError: If the photo fails validation.
        """
        # Check file exists
        if not os.path.isfile(path):
            raise InputValidationError(f"Photo not found: {path}")

        # Check format
        ext = os.path.splitext(path)[1].lower()
        if ext not in self.SUPPORTED_IMAGE_FORMATS:
            raise InputValidationError(
                f"Unsupported image format '{ext}'. "
                f"Supported: {', '.join(self.SUPPORTED_IMAGE_FORMATS)}"
            )

        # Load image
        image = cv2.imread(path)
        if image is None:
            raise InputValidationError(f"Could not load image: {path}")

        height, width = image.shape[:2]

        # Check minimum resolution
        if width < self.min_face_size or height < self.min_face_size:
            raise InputValidationError(
                f"Image too small ({width}x{height}). "
                f"Minimum: {self.min_face_size}x{self.min_face_size} pixels."
            )

        # Detect faces
        faces = self._detect_faces_cascade(image)
        face_count = len(faces)
        has_face = face_count > 0

        if not has_face:
            raise InputValidationError(
                "No face detected in photo. Use a clear, front-facing photo."
            )

        if face_count > 1:
            logger.warning(
                "Multiple faces (%d) detected. Using the largest face.",
                face_count,
            )

        # Pick largest face
        primary = max(faces, key=lambda f: f[2] * f[3])
        face_bbox = tuple(primary)

        # Basic front-facing check (face width vs height ratio)
        fx, fy, fw, fh = primary
        is_front = 0.6 < (fw / fh) < 1.5

        if not is_front:
            logger.warning(
                "Face may not be front-facing. Front-facing photos work best."
            )

        info = PhotoInfo(
            path=os.path.abspath(path),
            width=width,
            height=height,
            has_face=has_face,
            face_count=face_count,
            face_bbox=face_bbox,
            is_front_facing=is_front,
        )

        logger.info(
            "Photo validated: %dx%d, %d face(s), front-facing=%s",
            width, height, face_count, is_front,
        )
        return info

    def validate_audio(self, path: str) -> AudioInfo:
        """
        Validate an audio file for avatar generation.

        Checks:
        - File exists and is a supported audio format
        - Audio is loadable and >= 1 second

        Args:
            path: Path to the audio file.

        Returns:
            AudioInfo with validation results.

        Raises:
            InputValidationError: If audio fails validation.
        """
        if not os.path.isfile(path):
            raise InputValidationError(f"Audio not found: {path}")

        ext = os.path.splitext(path)[1].lower()
        if ext not in self.SUPPORTED_AUDIO_FORMATS:
            raise InputValidationError(
                f"Unsupported audio format '{ext}'. "
                f"Supported: {', '.join(self.SUPPORTED_AUDIO_FORMATS)}"
            )

        try:
            import soundfile as sf

            sf_info = sf.info(path)
            duration = sf_info.duration
            sample_rate = sf_info.samplerate
            channels = sf_info.channels
        except Exception:
            # Fallback for formats soundfile can't handle (mp3, etc.)
            try:
                import librosa

                audio, sr = librosa.load(path, sr=None, mono=False)
                if audio.ndim == 1:
                    channels = 1
                else:
                    channels = audio.shape[0]
                duration = len(audio) / sr if audio.ndim == 1 else audio.shape[1] / sr
                sample_rate = sr
            except Exception as e:
                raise InputValidationError(
                    f"Could not load audio: {path}. Error: {e}"
                ) from e

        if duration < 1.0:
            raise InputValidationError(
                f"Audio too short ({duration:.1f}s). Minimum: 1 second."
            )

        info = AudioInfo(
            path=os.path.abspath(path),
            duration_sec=round(duration, 2),
            sample_rate=sample_rate,
            channels=channels,
            format=ext.lstrip("."),
        )

        logger.info(
            "Audio validated: %.1fs, %dHz, %d channel(s), %s",
            duration, sample_rate, channels, info.format,
        )
        return info

    def load_photo(self, path: str) -> np.ndarray:
        """
        Load a photo as a BGR numpy array.

        Args:
            path: Path to image file.

        Returns:
            BGR image as numpy array.

        Raises:
            InputValidationError: If image cannot be loaded.
        """
        image = cv2.imread(path)
        if image is None:
            raise InputValidationError(f"Could not load image: {path}")
        return image

    def load_audio(self, path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio as numpy array with sample rate.

        Args:
            path: Path to audio file.

        Returns:
            Tuple of (audio_array, sample_rate).

        Raises:
            InputValidationError: If audio cannot be loaded.
        """
        try:
            import soundfile as sf

            audio, sr = sf.read(path)
            return audio.astype(np.float32), sr
        except Exception:
            pass

        try:
            import librosa

            audio, sr = librosa.load(path, sr=None, mono=True)
            return audio.astype(np.float32), sr
        except Exception as e:
            raise InputValidationError(
                f"Could not load audio: {path}. Error: {e}"
            ) from e

    def _detect_faces_cascade(self, image: np.ndarray) -> list:
        """
        Detect faces using OpenCV Haar cascade.

        Args:
            image: BGR image array.

        Returns:
            List of (x, y, w, h) tuples for each detected face.
        """
        if self._face_cascade is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._face_cascade = cv2.CascadeClassifier(cascade_path)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        if isinstance(faces, np.ndarray):
            return [tuple(f) for f in faces.tolist()]
        return []
