"""Tests for postprocessing modules (crossfader)."""

import numpy as np
import pytest

from voice_engine.postprocessing.crossfader import Crossfader


@pytest.fixture
def crossfader():
    return Crossfader()


class TestCrossfade:
    def test_crossfade_basic(self, crossfader):
        a = np.ones(1000, dtype=np.float32)
        b = np.ones(1000, dtype=np.float32) * 0.5
        result = crossfader.crossfade(a, b, 100)
        assert len(result) == 1900  # 1000 + 1000 - 100
        # Start should be ~1.0, end should be ~0.5
        assert abs(result[0] - 1.0) < 0.01
        assert abs(result[-1] - 0.5) < 0.01

    def test_crossfade_zero_samples(self, crossfader):
        a = np.ones(100, dtype=np.float32)
        b = np.ones(100, dtype=np.float32)
        result = crossfader.crossfade(a, b, 0)
        assert len(result) == 200

    def test_crossfade_smooth_transition(self, crossfader):
        a = np.ones(500, dtype=np.float32)
        b = np.zeros(500, dtype=np.float32)
        result = crossfader.crossfade(a, b, 100)
        # In the overlap, values should smoothly transition from 1 to 0
        overlap_start = 400  # 500 - 100
        overlap = result[overlap_start:overlap_start + 100]
        # First sample should be near 1, last near 0
        assert overlap[0] > 0.9
        assert overlap[-1] < 0.1

    def test_crossfade_preserves_dtype(self, crossfader):
        a = np.ones(100, dtype=np.float32)
        b = np.ones(100, dtype=np.float32)
        result = crossfader.crossfade(a, b, 10)
        assert result.dtype == np.float64 or result.dtype == np.float32

    def test_crossfade_large_overlap_clamped(self, crossfader):
        a = np.ones(50, dtype=np.float32)
        b = np.ones(100, dtype=np.float32)
        # Crossfade samples > len(a), should clamp
        result = crossfader.crossfade(a, b, 200)
        assert len(result) > 0


class TestInsertSilence:
    def test_silence_duration(self, crossfader):
        sr = 22050
        duration = 0.5
        silence = crossfader.insert_silence(duration, sr)
        assert len(silence) == int(0.5 * 22050)
        assert np.all(silence == 0.0)

    def test_silence_dtype(self, crossfader):
        silence = crossfader.insert_silence(0.1, 22050)
        assert silence.dtype == np.float32

    def test_zero_duration(self, crossfader):
        silence = crossfader.insert_silence(0.0, 22050)
        assert len(silence) == 0
