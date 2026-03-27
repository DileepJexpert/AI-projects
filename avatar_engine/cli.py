"""Command-line interface for Avatar Engine."""

import logging
import sys

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from avatar_engine.src.config import Config

console = Console()


def setup_logging(verbose: bool = False) -> None:
    """Configure logging with rich handler."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging")
def cli(verbose: bool) -> None:
    """Avatar Engine - Local AI Avatar Video Generation."""
    setup_logging(verbose)


@cli.command()
@click.option("--photo", "-p", required=True, type=click.Path(exists=True),
              help="Face photo path")
@click.option("--audio", "-a", required=True, type=click.Path(exists=True),
              help="Audio file path")
@click.option("--engine", "-e", default="sadtalker",
              type=click.Choice(["sadtalker", "wav2lip"]),
              help="Animation engine")
@click.option("--output", "-o", default=None, help="Output file path")
@click.option("--size", "-s", default=512, type=click.Choice([256, 512], case_sensitive=False),
              help="Output face size")
@click.option("--fps", default=25, type=int, help="Frames per second")
@click.option("--enhance", is_flag=True, help="Apply GFPGAN face enhancement")
@click.option("--background", "-bg", type=click.Path(exists=True),
              help="Background image for replacement")
@click.option("--subtitles", type=click.Path(exists=True),
              help="Script text file for subtitles")
@click.option("--subtitle-lang", default="hi", help="Subtitle language")
@click.option("--format", "output_format", default=None,
              type=click.Choice(["youtube_landscape", "youtube_shorts",
                                 "instagram_reel", "instagram_square"]),
              help="Platform output format")
@click.option("--expression-scale", default=1.0, type=float,
              help="Expression intensity (0.0-1.5)")
@click.option("--still", "still_mode", is_flag=True, default=True,
              help="Minimal head movement (stable)")
def generate(
    photo: str,
    audio: str,
    engine: str,
    output: str,
    size: int,
    fps: int,
    enhance: bool,
    background: str,
    subtitles: str,
    subtitle_lang: str,
    output_format: str,
    expression_scale: float,
    still_mode: bool,
) -> None:
    """Generate a talking head video from photo + audio."""
    from avatar_engine.src.face_processor import FaceProcessor
    from avatar_engine.src.input_manager import InputManager
    from avatar_engine.src.output_manager import OutputManager

    config = Config(default_fps=fps, default_output_size=int(size))
    config.ensure_directories()

    input_mgr = InputManager(min_face_size=config.min_face_size_px)
    face_proc = FaceProcessor(
        min_face_size=config.min_face_size_px,
        detection_confidence=config.face_detection_confidence,
    )
    output_mgr = OutputManager(config)

    # Auto-generate output path if not provided
    if output is None:
        output = output_mgr.auto_name("avatar")

    # Step 1: Validate inputs
    console.print("[bold]Validating inputs...[/bold]")
    try:
        photo_info = input_mgr.validate_photo(photo)
        audio_info = input_mgr.validate_audio(audio)
    except Exception as e:
        console.print(f"[red]Validation error: {e}[/red]")
        sys.exit(1)

    table = Table(title="Input Summary")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Photo", f"{photo_info.width}x{photo_info.height}, {photo_info.face_count} face(s)")
    table.add_row("Audio", f"{audio_info.duration_sec}s, {audio_info.sample_rate}Hz")
    table.add_row("Engine", engine)
    table.add_row("Output Size", str(size))
    console.print(table)

    # Step 2: Prepare face
    console.print("[bold]Preparing face...[/bold]")
    try:
        if engine == "sadtalker":
            prepared_photo = face_proc.prepare_for_sadtalker(photo, int(size))
        else:
            prepared_photo = face_proc.prepare_for_wav2lip(photo, int(size))
    except Exception as e:
        console.print(f"[red]Face processing error: {e}[/red]")
        sys.exit(1)

    console.print(f"  Prepared face: [green]{prepared_photo}[/green]")

    # Step 3: Generate animation
    console.print(f"[bold]Generating with {engine}...[/bold]")

    if engine == "sadtalker":
        from avatar_engine.src.animation.sadtalker import SadTalkerEngine

        anim_engine = SadTalkerEngine(config)
        ok, msg = anim_engine.check_installation()
        if not ok:
            console.print(f"[red]{msg}[/red]")
            sys.exit(1)

        try:
            with console.status(f"[bold green]Running SadTalker (~{audio_info.duration_sec:.0f}s video)..."):
                result_path = anim_engine.generate(
                    photo_path=prepared_photo,
                    audio_path=audio,
                    output_path=output,
                    expression_scale=expression_scale,
                    still_mode=still_mode,
                    size=int(size),
                )
        except Exception as e:
            console.print(f"[red]Generation failed: {e}[/red]")
            sys.exit(1)
    else:
        console.print("[yellow]Wav2Lip engine available in Phase 2[/yellow]")
        sys.exit(1)

    # Step 4: Show results
    console.print(f"\n[green]Video generated: {result_path}[/green]")

    try:
        info = output_mgr.get_video_info(result_path)
        table = Table(title="Output")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("File", info["path"])
        table.add_row("Duration", f"{info['duration_sec']}s")
        table.add_row("Resolution", f"{info.get('width', '?')}x{info.get('height', '?')}")
        table.add_row("FPS", str(info.get("fps", "?")))
        table.add_row("Size", f"{info['file_size_mb']} MB")
        console.print(table)
    except Exception:
        console.print(f"  Output: {result_path}")


@cli.command()
@click.option("--engine", default=None,
              type=click.Choice(["sadtalker", "wav2lip", "gfpgan"]),
              help="Check/download specific engine")
@click.option("--check", is_flag=True, help="Check installation only")
def setup(engine: str, check: bool) -> None:
    """Download models and verify installation."""
    config = Config()
    config.ensure_directories()

    console.print("[bold]Avatar Engine Setup[/bold]\n")

    # Check FFmpeg
    import shutil
    if shutil.which("ffmpeg"):
        console.print("  FFmpeg: [green]installed[/green]")
    else:
        console.print("  FFmpeg: [red]not found[/red] — install with: sudo apt install ffmpeg")

    # Check SadTalker
    if engine is None or engine == "sadtalker":
        from avatar_engine.src.animation.sadtalker import SadTalkerEngine
        sad = SadTalkerEngine(config)
        ok, msg = sad.check_installation()
        status = "[green]ready[/green]" if ok else f"[yellow]{msg}[/yellow]"
        console.print(f"  SadTalker: {status}")

    # Check GPU
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_mem / (1024**3)
            console.print(f"  GPU: [green]{name} ({total:.1f} GB)[/green]")
        else:
            console.print("  GPU: [yellow]No CUDA GPU (will be slow on CPU)[/yellow]")
    except ImportError:
        console.print("  GPU: [yellow]PyTorch not installed[/yellow]")


@cli.command(name="list")
def list_resources() -> None:
    """List available photos, backgrounds, and output files."""
    import os
    config = Config()

    for label, directory in [
        ("Photos", config.photos_dir),
        ("Backgrounds", config.backgrounds_dir),
        ("Output", config.output_dir),
    ]:
        console.print(f"\n[bold]{label}[/bold] ({directory})")
        if os.path.isdir(directory):
            files = os.listdir(directory)
            if files:
                for f in sorted(files):
                    size_mb = os.path.getsize(os.path.join(directory, f)) / (1024 * 1024)
                    console.print(f"  {f} ({size_mb:.1f} MB)")
            else:
                console.print("  (empty)")
        else:
            console.print("  (directory not found)")


@cli.command()
@click.option("--photo", required=True, type=click.Path(exists=True),
              help="Photo to analyze")
def analyze(photo: str) -> None:
    """Analyze a photo for avatar suitability."""
    from avatar_engine.src.face_processor import FaceProcessor
    from avatar_engine.src.input_manager import InputManager

    input_mgr = InputManager()

    try:
        info = input_mgr.validate_photo(photo)
    except Exception as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    table = Table(title="Photo Analysis")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Resolution", f"{info.width}x{info.height}")
    table.add_row("Faces Found", str(info.face_count))
    table.add_row("Has Face", str(info.has_face))
    table.add_row("Front Facing", str(info.is_front_facing))
    if info.face_bbox:
        x, y, w, h = info.face_bbox
        table.add_row("Face Size", f"{w}x{h} pixels")
    console.print(table)

    if info.has_face and info.is_front_facing:
        console.print("[green]Photo is suitable for avatar generation.[/green]")
    elif info.has_face:
        console.print("[yellow]Photo has a face but may not be front-facing. Results may vary.[/yellow]")


def main() -> None:
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
