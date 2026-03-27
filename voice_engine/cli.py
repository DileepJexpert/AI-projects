"""Command-line interface for Voice Engine."""

import logging
import sys

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from voice_engine.core.config import Config
from voice_engine.core.engine import VoiceEngine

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
    """Voice Engine - Local Hindi/English TTS with Voice Cloning."""
    setup_logging(verbose)


@cli.command()
@click.option("--text", "-t", type=str, help="Text to synthesize")
@click.option("--file", "-f", "script_file", type=click.Path(exists=True), help="Script file path")
@click.option("--lang", "-l", default="auto", help="Language: hi, en, auto")
@click.option("--voice", type=click.Path(exists=True), help="Voice sample WAV for cloning")
@click.option("--profile", "-p", type=click.Path(), help="Voice profile JSON path")
@click.option("--output", "-o", default="output/output.wav", help="Output file path")
@click.option("--speed", "-s", default=1.0, type=float, help="Speech speed (0.5-2.0)")
@click.option("--format", "output_format", default="wav", type=click.Choice(["wav", "mp3"]))
@click.option("--no-normalize", is_flag=True, help="Skip loudness normalization")
@click.option("--no-denoise", is_flag=True, help="Skip noise reduction")
def generate(
    text: str,
    script_file: str,
    lang: str,
    voice: str,
    profile: str,
    output: str,
    speed: float,
    output_format: str,
    no_normalize: bool,
    no_denoise: bool,
) -> None:
    """Generate speech from text or script file."""
    if not text and not script_file:
        console.print("[red]Error: Provide --text or --file[/red]")
        sys.exit(1)

    config = Config(output_format=output_format)
    engine = VoiceEngine(config)

    with console.status("[bold green]Loading XTTS-v2 model..."):
        engine.load_model()

    console.print("[green]Model loaded successfully[/green]")

    try:
        with console.status("[bold green]Generating speech..."):
            result = engine.generate(
                text=text,
                script_file=script_file,
                language=lang,
                voice_sample=voice,
                voice_profile=profile,
                output_path=output,
                speed=speed,
                normalize_loudness=not no_normalize,
                reduce_noise=not no_denoise,
            )

        # Display results
        table = Table(title="Generation Complete")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Output", result["output_path"])
        table.add_row("Duration", f"{result['duration_seconds']:.1f}s")
        table.add_row("Language", result["language_detected"])
        table.add_row("Chunks", str(result["chunks_processed"]))
        table.add_row("Processing Time", f"{result['processing_time_seconds']:.1f}s")
        console.print(table)

    finally:
        engine.unload_model()
        console.print("[dim]GPU memory freed[/dim]")


@cli.command()
def info() -> None:
    """Show system information and GPU status."""
    from voice_engine.core.model_manager import ModelManager

    config = Config()
    mm = ModelManager(config)

    console.print("[bold]Voice Engine Info[/bold]\n")

    # GPU info
    try:
        stats = mm.get_vram_stats()
        table = Table(title="GPU Status")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("GPU", stats["gpu_name"])
        table.add_row("Total VRAM", f"{stats['total_vram_gb']:.1f} GB")
        table.add_row("Used VRAM", f"{stats['used_vram_gb']:.1f} GB")
        table.add_row("Free VRAM", f"{stats['free_vram_gb']:.1f} GB")
        table.add_row("Model Loaded", str(stats["model_loaded"]))
        console.print(table)
    except Exception as e:
        console.print(f"[yellow]GPU info unavailable: {e}[/yellow]")

    # Config info
    table = Table(title="Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Model", config.model_name)
    table.add_row("Sample Rate", str(config.sample_rate))
    table.add_row("Max Chunk Chars", str(config.max_chunk_chars))
    table.add_row("Default Language", config.default_language)
    table.add_row("Target LUFS", str(config.target_lufs))
    table.add_row("Crossfade", f"{config.crossfade_ms}ms")
    console.print(table)


@cli.command()
def setup() -> None:
    """First-time setup: download model and verify GPU."""
    console.print("[bold]Running first-time setup...[/bold]\n")

    config = Config()
    config.ensure_directories()

    # Check GPU
    console.print("Checking GPU...")
    mm = ModelManager(config)
    device = mm.detect_device()
    console.print(f"  Device: [green]{device}[/green]")

    if device == "cuda":
        stats = mm.get_vram_stats()
        console.print(f"  GPU: [green]{stats['gpu_name']}[/green]")
        console.print(f"  VRAM: [green]{stats['total_vram_gb']:.1f} GB[/green]")

    # Download model
    console.print("\nDownloading XTTS-v2 model (~1.8GB)...")
    console.print("This may take a few minutes on first run.\n")

    try:
        with console.status("[bold green]Downloading and loading model..."):
            mm.load_model()
        console.print("[green]Model downloaded and loaded successfully![/green]")
        mm.unload_model()
        console.print("[green]Setup complete! You're ready to generate speech.[/green]")
    except Exception as e:
        console.print(f"[red]Setup failed: {e}[/red]")
        sys.exit(1)


def main() -> None:
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
