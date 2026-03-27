"""Tests for synthesis modules (requires GPU for full tests)."""

import numpy as np
import pytest

from voice_engine.core.config import Config
from voice_engine.postprocessing.crossfader import Crossfader
from voice_engine.synthesis.chunk_synthesizer import ChunkSynthesizer
from voice_engine.synthesis.tts_engine import ModelNotLoadedError, TTSEngine


class TestTTSEngineWithoutGPU:
    """Tests that don't require GPU/model loading."""

    def test_supported_languages(self):
        # TTSEngine needs a model_manager, but get_supported_languages is static
        class FakeModelManager:
            def is_model_loaded(self):
                return False
            model = None

        engine = TTSEngine(FakeModelManager())
        langs = engine.get_supported_languages()
        assert "hi" in langs
        assert "en" in langs
        assert len(langs) >= 10

    def test_synthesize_without_model_raises(self):
        class FakeModelManager:
            def is_model_loaded(self):
                return False
            model = None

        engine = TTSEngine(FakeModelManager())
        with pytest.raises(ModelNotLoadedError):
            engine.synthesize("hello", "en")

    def test_initialize_without_model_raises(self):
        class FakeModelManager:
            def is_model_loaded(self):
                return False
            model = None

        engine = TTSEngine(FakeModelManager())
        with pytest.raises(ModelNotLoadedError):
            engine.initialize()


class TestChunkSynthesizerWithoutGPU:
    """Tests that use mocked TTS engine."""

    def _make_fake_tts_engine(self):
        """Create a fake TTS engine that returns sine waves."""
        class FakeTTSEngine:
            def synthesize(self, text, language, speaker_wav=None, speed=1.0):
                # Return a short sine wave proportional to text length
                sr = 22050
                duration = max(0.1, len(text) / 50)
                t = np.linspace(0, duration, int(sr * duration))
                return np.sin(2 * np.pi * 440 * t).astype(np.float32)

            def synthesize_with_multi_ref(self, text, language, reference_wavs, num_refs=3):
                return self.synthesize(text, language)

        return FakeTTSEngine()

    def test_synthesize_all_empty(self):
        config = Config()
        fake_engine = self._make_fake_tts_engine()
        synth = ChunkSynthesizer(fake_engine, config)
        result = synth.synthesize_all([])
        assert len(result) == 0

    def test_synthesize_all_single_chunk(self):
        config = Config()
        fake_engine = self._make_fake_tts_engine()
        synth = ChunkSynthesizer(fake_engine, config)
        chunks = [{"text": "Hello world", "language": "en", "pause_after": 0.3}]
        result = synth.synthesize_all(chunks)
        assert len(result) > 0

    def test_synthesize_all_multiple_chunks(self):
        config = Config()
        fake_engine = self._make_fake_tts_engine()
        synth = ChunkSynthesizer(fake_engine, config)
        chunks = [
            {"text": "First sentence.", "language": "en", "pause_after": 0.3},
            {"text": "Second sentence.", "language": "en", "pause_after": 0.3},
            {"text": "Third sentence.", "language": "en", "pause_after": 0.3},
        ]
        result = synth.synthesize_all(chunks)
        assert len(result) > 0

    def test_synthesize_all_with_progress_callback(self):
        config = Config()
        fake_engine = self._make_fake_tts_engine()
        synth = ChunkSynthesizer(fake_engine, config)
        chunks = [
            {"text": "First.", "language": "en", "pause_after": 0.3},
            {"text": "Second.", "language": "en", "pause_after": 0.3},
        ]
        progress_calls = []

        def callback(current, total, elapsed):
            progress_calls.append((current, total))

        synth.synthesize_all(chunks, progress_callback=callback)
        assert len(progress_calls) == 2
        assert progress_calls[0] == (1, 2)
        assert progress_calls[1] == (2, 2)

    def test_trim_silence(self):
        config = Config()
        fake_engine = self._make_fake_tts_engine()
        synth = ChunkSynthesizer(fake_engine, config)
        # Create audio with large silence at start and end (> margin)
        silence = np.zeros(5000, dtype=np.float32)
        signal = np.ones(500, dtype=np.float32) * 0.5
        audio = np.concatenate([silence, signal, silence])
        trimmed = synth.trim_silence(audio)
        assert len(trimmed) < len(audio)
        assert len(trimmed) > 0

    def test_trim_silence_empty(self):
        config = Config()
        fake_engine = self._make_fake_tts_engine()
        synth = ChunkSynthesizer(fake_engine, config)
        audio = np.array([], dtype=np.float32)
        result = synth.trim_silence(audio)
        assert len(result) == 0

    def test_merge_chunks_single(self):
        config = Config()
        fake_engine = self._make_fake_tts_engine()
        synth = ChunkSynthesizer(fake_engine, config)
        chunks = [np.ones(1000, dtype=np.float32)]
        result = synth.merge_chunks(chunks, [0.3])
        assert len(result) == 1000

    def test_chunk_failure_returns_silence(self):
        """Test that failed synthesis returns silence instead of crashing."""
        class FailingTTSEngine:
            def synthesize(self, text, language, speaker_wav=None, speed=1.0):
                raise Exception("GPU error")
            def synthesize_with_multi_ref(self, text, language, reference_wavs, num_refs=3):
                raise Exception("GPU error")

        config = Config()
        synth = ChunkSynthesizer(FailingTTSEngine(), config)
        chunk = {"text": "This will fail", "language": "en"}
        result = synth.synthesize_single_chunk(chunk, retry_count=3)
        # Should return silence, not raise
        assert len(result) > 0
        assert np.max(np.abs(result)) == 0.0  # All zeros = silence
