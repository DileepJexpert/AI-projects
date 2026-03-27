"""Crossfade between audio chunks for seamless transitions."""

import numpy as np


class Crossfader:
    """
    Crossfade between audio chunks using raised cosine (Hann) window.
    """

    def crossfade(
        self, audio_a: np.ndarray, audio_b: np.ndarray, crossfade_samples: int
    ) -> np.ndarray:
        """
        Blend tail of audio_a with head of audio_b.

        Args:
            audio_a: First audio segment.
            audio_b: Second audio segment.
            crossfade_samples: Number of samples to overlap.

        Returns:
            Merged audio with smooth crossfade transition.
        """
        if crossfade_samples <= 0:
            return np.concatenate([audio_a, audio_b])

        # Clamp crossfade to available samples
        crossfade_samples = min(
            crossfade_samples, len(audio_a), len(audio_b)
        )

        if crossfade_samples == 0:
            return np.concatenate([audio_a, audio_b])

        # Create fade curves using raised cosine
        t = np.linspace(0, np.pi / 2, crossfade_samples)
        fade_out = np.cos(t) ** 2  # audio_a fades out
        fade_in = np.sin(t) ** 2  # audio_b fades in

        # Non-overlapping parts
        head = audio_a[:-crossfade_samples]
        tail = audio_b[crossfade_samples:]

        # Overlapping region
        overlap = (
            audio_a[-crossfade_samples:] * fade_out
            + audio_b[:crossfade_samples] * fade_in
        )

        return np.concatenate([head, overlap, tail])

    def insert_silence(
        self, duration_seconds: float, sr: int = 22050
    ) -> np.ndarray:
        """
        Create a silence buffer.

        Args:
            duration_seconds: Duration of silence in seconds.
            sr: Sample rate.

        Returns:
            numpy array of zeros.
        """
        num_samples = int(duration_seconds * sr)
        return np.zeros(num_samples, dtype=np.float32)
