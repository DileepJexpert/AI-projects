"""Load and unload XTTS-v2 onto GPU with VRAM management."""

import gc
import logging
from typing import Any, Dict, Optional

from voice_engine.core.config import Config

logger = logging.getLogger(__name__)


class InsufficientVRAMError(Exception):
    """Raised when not enough VRAM is available to load the model."""
    pass


class ModelManager:
    """
    Responsible for loading and unloading XTTS-v2 onto GPU.

    VRAM budget: ~2-3 GB for XTTS-v2 on RTX 4060.
    First run auto-downloads model from HuggingFace (~1.8GB).
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.model: Optional[Any] = None
        self.device: Optional[str] = None

    def detect_device(self) -> str:
        """
        Auto-detect best device.

        Returns:
            "cuda" if NVIDIA GPU available with sufficient VRAM, else "cpu".
        """
        import torch

        if self.config.device != "auto":
            logger.info("Using configured device: %s", self.config.device)
            return self.config.device

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            total_vram = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
            logger.info("Detected GPU: %s (%.1f GB VRAM)", gpu_name, total_vram)
            return "cuda"

        logger.warning("No CUDA GPU detected, falling back to CPU (slow)")
        return "cpu"

    def load_model(self) -> Any:
        """
        Load XTTS-v2 model onto the detected device.

        First run downloads ~1.8GB from HuggingFace.

        Returns:
            TTS model object ready for inference.

        Raises:
            InsufficientVRAMError: If not enough GPU memory is available.
        """
        import torch
        from TTS.api import TTS

        if self.model is not None:
            logger.info("Model already loaded")
            return self.model

        self.device = self.detect_device()

        if self.device == "cuda":
            free_vram = self._get_free_vram_gb()
            if free_vram < 2.0:
                raise InsufficientVRAMError(
                    f"Need at least 2 GB free VRAM, only {free_vram:.1f} GB available. "
                    "Close other GPU applications and try again."
                )

        logger.info("Loading XTTS-v2 model onto %s...", self.device)
        use_gpu = self.device == "cuda"
        self.model = TTS(model_name=self.config.model_name, gpu=use_gpu)

        if self.device == "cuda":
            vram_used = torch.cuda.memory_allocated(0) / (1024 ** 3)
            logger.info("Model loaded. VRAM used: %.2f GB", vram_used)

            if vram_used > self.config.max_vram_gb:
                logger.warning(
                    "VRAM usage (%.2f GB) exceeds budget (%.1f GB)",
                    vram_used,
                    self.config.max_vram_gb,
                )

        return self.model

    def unload_model(self) -> None:
        """
        Completely free GPU memory.

        Call before handing off GPU to avatar engine.
        """
        import torch

        if self.model is None:
            logger.info("No model to unload")
            return

        logger.info("Unloading model and freeing GPU memory...")
        del self.model
        self.model = None

        if self.device == "cuda":
            torch.cuda.empty_cache()

        gc.collect()

        if self.device == "cuda":
            vram_used = torch.cuda.memory_allocated(0) / (1024 ** 3)
            logger.info("GPU memory after unload: %.2f GB", vram_used)

        self.device = None

    def get_vram_stats(self) -> Dict[str, Any]:
        """
        Get current GPU memory statistics.

        Returns:
            Dict with gpu_name, total/used/free VRAM, and model_loaded status.
        """
        import torch

        if not torch.cuda.is_available():
            return {
                "gpu_name": "N/A (CPU mode)",
                "total_vram_gb": 0.0,
                "used_vram_gb": 0.0,
                "free_vram_gb": 0.0,
                "model_loaded": self.is_model_loaded(),
            }

        props = torch.cuda.get_device_properties(0)
        total = props.total_mem / (1024 ** 3)
        used = torch.cuda.memory_allocated(0) / (1024 ** 3)
        free = total - used

        return {
            "gpu_name": props.name,
            "total_vram_gb": round(total, 2),
            "used_vram_gb": round(used, 2),
            "free_vram_gb": round(free, 2),
            "model_loaded": self.is_model_loaded(),
        }

    def is_model_loaded(self) -> bool:
        """Check whether the XTTS-v2 model is currently loaded."""
        return self.model is not None

    def _get_free_vram_gb(self) -> float:
        """Get free VRAM in GB."""
        import torch

        if not torch.cuda.is_available():
            return 0.0
        props = torch.cuda.get_device_properties(0)
        total = props.total_mem / (1024 ** 3)
        used = torch.cuda.memory_allocated(0) / (1024 ** 3)
        return total - used
