"""SadTalker animation engine wrapper."""

import glob
import logging
import os
import shutil
import subprocess
import sys
from typing import Optional, Tuple

from avatar_engine.src.animation.base import AnimationEngine
from avatar_engine.src.config import Config

logger = logging.getLogger(__name__)


class SadTalkerError(Exception):
    """Raised when SadTalker generation fails."""
    pass


class SadTalkerEngine(AnimationEngine):
    """
    SadTalker wrapper for generating talking head videos.

    Produces natural head movement + lip-sync from a single photo + audio.
    VRAM usage: ~3.5 GB on RTX 4060.
    """

    # Required checkpoint files
    REQUIRED_CHECKPOINTS = [
        "mapping_00109-model.pth.tar",
        "mapping_00229-model.pth.tar",
        "SadTalker_V0.0.2_256.safetensors",
        "SadTalker_V0.0.2_512.safetensors",
    ]

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or Config()
        self._sadtalker_dir = self._find_sadtalker_dir()

    def check_installation(self) -> Tuple[bool, str]:
        """
        Check if SadTalker repo and checkpoints are available.

        Returns:
            (True, "ready") if installed, (False, error_message) otherwise.
        """
        # Check SadTalker directory
        if not self._sadtalker_dir:
            return (
                False,
                "SadTalker directory not found. "
                "Clone it: git clone https://github.com/OpenTalker/SadTalker.git",
            )

        inference_script = os.path.join(self._sadtalker_dir, "inference.py")
        if not os.path.isfile(inference_script):
            return (False, f"inference.py not found in {self._sadtalker_dir}")

        # Check checkpoints
        checkpoint_dir = self.config.sadtalker_checkpoint_dir
        if not os.path.isdir(checkpoint_dir):
            return (
                False,
                f"Checkpoint directory not found: {checkpoint_dir}. "
                "Run 'python cli.py setup' to download models.",
            )

        missing = []
        for ckpt in self.REQUIRED_CHECKPOINTS:
            path = os.path.join(checkpoint_dir, ckpt)
            if not os.path.isfile(path):
                missing.append(ckpt)

        if missing:
            return (
                False,
                f"Missing checkpoints in {checkpoint_dir}: {', '.join(missing)}. "
                "Run 'python cli.py setup' to download.",
            )

        return (True, "SadTalker ready")

    def generate(
        self,
        photo_path: str,
        audio_path: str,
        output_path: str,
        **kwargs,
    ) -> str:
        """
        Generate talking head video using SadTalker.

        Args:
            photo_path: Path to face photo.
            audio_path: Path to audio file.
            output_path: Path to save output video.
            **kwargs: Optional overrides:
                expression_scale (float): 0.0-1.5, expression intensity
                still_mode (bool): Minimal head movement
                preprocess (str): crop | resize | full
                size (int): Output face size (256 or 512)
                pose_style (int): 0-45, head pose pattern
                batch_size (int): Lower = less VRAM

        Returns:
            Path to generated video file.

        Raises:
            SadTalkerError: If generation fails.
        """
        # Validate inputs
        if not os.path.isfile(photo_path):
            raise SadTalkerError(f"Photo not found: {photo_path}")
        if not os.path.isfile(audio_path):
            raise SadTalkerError(f"Audio not found: {audio_path}")

        # Check installation
        ok, msg = self.check_installation()
        if not ok:
            raise SadTalkerError(f"SadTalker not ready: {msg}")

        # Extract parameters with defaults from config
        expression_scale = kwargs.get(
            "expression_scale", self.config.sadtalker_expression_scale
        )
        still_mode = kwargs.get("still_mode", self.config.sadtalker_still_mode)
        preprocess = kwargs.get("preprocess", self.config.sadtalker_preprocess)
        size = kwargs.get("size", self.config.default_output_size)
        pose_style = kwargs.get("pose_style", self.config.sadtalker_pose_style)
        batch_size = kwargs.get("batch_size", self.config.sadtalker_batch_size)

        # Build output directory
        result_dir = os.path.join(
            os.path.dirname(output_path) or ".", "_sadtalker_temp"
        )
        os.makedirs(result_dir, exist_ok=True)

        # Build command
        cmd = [
            sys.executable,
            os.path.join(self._sadtalker_dir, "inference.py"),
            "--driven_audio", os.path.abspath(audio_path),
            "--source_image", os.path.abspath(photo_path),
            "--result_dir", os.path.abspath(result_dir),
            "--checkpoint_dir", os.path.abspath(self.config.sadtalker_checkpoint_dir),
            "--size", str(size),
            "--expression_scale", str(expression_scale),
            "--preprocess", preprocess,
            "--pose_style", str(pose_style),
            "--batch_size", str(batch_size),
        ]

        if still_mode:
            cmd.append("--still")

        logger.info("Running SadTalker: %s", " ".join(cmd))

        # Run subprocess
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.subprocess_timeout_sec,
                cwd=self._sadtalker_dir,
            )
        except subprocess.TimeoutExpired:
            raise SadTalkerError(
                f"SadTalker timed out after {self.config.subprocess_timeout_sec}s. "
                "Try shorter audio or smaller size."
            )

        if result.returncode != 0:
            stderr = result.stderr or ""
            if "CUDA out of memory" in stderr or "OutOfMemoryError" in stderr:
                raise SadTalkerError(
                    "CUDA out of memory. Try: --size 256 or reduce batch_size. "
                    "Also ensure Voice Engine model is unloaded."
                )
            raise SadTalkerError(
                f"SadTalker failed (exit code {result.returncode}).\n"
                f"stderr: {stderr[:500]}"
            )

        # Find output video
        generated = self._find_output_video(result_dir)
        if not generated:
            raise SadTalkerError(
                f"No output video found in {result_dir}. "
                f"Contents: {os.listdir(result_dir)}"
            )

        # Move to requested output path
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        shutil.move(generated, output_path)

        # Cleanup temp dir
        try:
            shutil.rmtree(result_dir)
        except OSError:
            logger.warning("Could not clean up temp dir: %s", result_dir)

        logger.info("SadTalker output: %s", output_path)
        return output_path

    def get_vram_usage_gb(self) -> float:
        """Estimated VRAM usage: ~3.5 GB."""
        return 3.5

    def _find_sadtalker_dir(self) -> Optional[str]:
        """Look for SadTalker installation in common locations."""
        search_paths = [
            os.path.join(os.path.dirname(__file__), "..", "..", "SadTalker"),
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "SadTalker"),
            os.path.expanduser("~/SadTalker"),
            "SadTalker",
        ]

        for path in search_paths:
            abs_path = os.path.abspath(path)
            if os.path.isdir(abs_path) and os.path.isfile(
                os.path.join(abs_path, "inference.py")
            ):
                logger.info("Found SadTalker at: %s", abs_path)
                return abs_path

        return None

    def _find_output_video(self, result_dir: str) -> Optional[str]:
        """Find the generated .mp4 file in the result directory."""
        patterns = [
            os.path.join(result_dir, "**", "*.mp4"),
            os.path.join(result_dir, "*.mp4"),
        ]

        for pattern in patterns:
            matches = glob.glob(pattern, recursive=True)
            if matches:
                # Return the most recently modified file
                return max(matches, key=os.path.getmtime)

        return None
