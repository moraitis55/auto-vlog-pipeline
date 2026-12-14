"""Typer CLI entrypoint for the Auto-Vlog Pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from auto_vlog import __version__
from auto_vlog.config import SecretsSettings, load_config
from auto_vlog.pipeline import STAGE_ORDER, run_pipeline
from auto_vlog.review import serve_review_ui
from auto_vlog.stages import ALL_STAGES, StageContext, WorkspacePaths

app = typer.Typer(
    name="auto-vlog",
    help="Local-first, cloud-ready geo-aware AI travel vlog editing pipeline.",
    no_args_is_help=True,
)
console = Console()


def _build_context(
    input_dir: Path,
    work_dir: Path | None,
    config_path: Path | None,
    force: bool,
    target_format: str | None = None,
) -> StageContext:
    resolved_input = input_dir.expanduser().resolve()
    if not resolved_input.exists() or not resolved_input.is_dir():
        console.print(f"[red]Input directory does not exist:[/red] {resolved_input}")
        raise typer.Exit(code=1)

    cfg = load_config(config_path)
    if target_format is not None:
        fmt = target_format.lower()
        if fmt not in {"shorts", "vlog"}:
            console.print(f"[red]Invalid --format '{target_format}'. Use 'shorts' or 'vlog'.[/red]")
            raise typer.Exit(code=1)
        cfg.director.target_format = fmt  # type: ignore[assignment]
        if fmt == "vlog" and cfg.director.target_duration_sec == 75:
            cfg.director.target_duration_sec = 180

    default_cache = (
        f".auto_vlog_cache_{cfg.director.target_format}"
        if target_format is not None
        else ".auto_vlog_cache"
    )
    resolved_work = (
        work_dir.expanduser().resolve()
        if work_dir is not None
        else resolved_input / default_cache
    )
    return StageContext(
        paths=WorkspacePaths(input_dir=resolved_input, work_dir=resolved_work),
        config=cfg,
        secrets=SecretsSettings(),
        force=force,
    )


def _log_status(stage_name: str, status: str, artifact: Path) -> None:
    color = {"cached": "yellow", "running": "cyan", "done": "green"}.get(status, "white")
    console.print(f"[{color}][{status.upper()}][/{color}] {stage_name} -> {artifact}")


@app.command()
def run(
    input_dir: Annotated[Path, typer.Argument(help="Folder containing raw clips for a single day.")],
    work_dir: Annotated[
        Path | None,
        typer.Option("--work-dir", "-w", help="Cache/output directory (default: <input>/.auto_vlog_cache)."),
    ] = None,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to YAML config file."),
    ] = None,
    target_format: Annotated[
        str | None,
        typer.Option(
            "--format",
            "-F",
            help="Override format ('shorts' or 'vlog') and auto-separate cache folder.",
        ),
    ] = None,
    from_stage: Annotated[
        str | None,
        typer.Option("--from", help=f"Start at stage ({', '.join(STAGE_ORDER)})."),
    ] = None,
    to_stage: Annotated[
        str | None,
        typer.Option("--to", help=f"Stop after stage ({', '.join(STAGE_ORDER)})."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Re-run stages even if cached JSON artifacts exist."),
    ] = False,
) -> None:
    """Run the full pipeline (or a slice of stages) on a day's footage folder."""
    ctx = _build_context(input_dir, work_dir, config_path, force, target_format=target_format)
    try:
        run_pipeline(ctx, from_stage=from_stage, to_stage=to_stage, on_status=_log_status)
    except (ValueError, NotImplementedError, FileNotFoundError) as exc:
        console.print(f"[red]Pipeline stopped:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def stage(
    stage_name: Annotated[str, typer.Argument(help=f"Single stage to run: {', '.join(STAGE_ORDER)}")],
    input_dir: Annotated[Path, typer.Argument(help="Folder containing raw clips for a single day.")],
    work_dir: Annotated[Path | None, typer.Option("--work-dir", "-w")] = None,
    config_path: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    target_format: Annotated[
        str | None,
        typer.Option("--format", "-F", help="Override format ('shorts' or 'vlog')."),
    ] = None,
    force: Annotated[bool, typer.Option("--force", "-f")] = False,
) -> None:
    """Run a single pipeline stage."""
    ctx = _build_context(input_dir, work_dir, config_path, force, target_format=target_format)
    try:
        run_pipeline(ctx, from_stage=stage_name, to_stage=stage_name, on_status=_log_status)
    except (ValueError, NotImplementedError, FileNotFoundError) as exc:
        console.print(f"[red]Stage failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def review(
    input_dir: Annotated[Path, typer.Argument(help="Folder containing raw clips for a single day.")],
    work_dir: Annotated[Path | None, typer.Option("--work-dir", "-w")] = None,
    config_path: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    target_format: Annotated[
        str | None,
        typer.Option("--format", "-F", help="Select cache folder ('shorts' or 'vlog')."),
    ] = None,
    port: Annotated[int, typer.Option("--port", "-p", help="Local web server port.")] = 8765,
    no_open: Annotated[bool, typer.Option("--no-open", help="Do not auto-open browser.")] = False,
) -> None:
    """Open a local visual storyboard editor (video previews, B-roll muting, text editing)."""
    ctx = _build_context(input_dir, work_dir, config_path, force=False, target_format=target_format)
    try:
        serve_review_ui(ctx.paths, port=port, open_browser=not no_open)
    except FileNotFoundError as exc:
        console.print(f"[red]Cannot open reviewer:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def stages() -> None:
    """List all pipeline stages in execution order."""
    table = Table(title=f"auto-vlog v{__version__} — Pipeline Stages")
    table.add_column("#", style="dim")
    table.add_column("Stage", style="cyan")
    table.add_column("Description")
    for idx, stage_cls in enumerate(ALL_STAGES, start=1):
        table.add_row(str(idx), stage_cls.name, stage_cls.description)
    console.print(table)


@app.command()
def doctor(
    config_path: Annotated[Path | None, typer.Option("--config", "-c")] = None,
) -> None:
    """Check local system binaries, hardware encoder, and configured environment keys."""
    cfg = load_config(config_path)
    secrets = SecretsSettings()

    table = Table(title="auto-vlog Environment Check")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Details")

    for binary, brew_pkg in (("ffmpeg", "ffmpeg"), ("ffprobe", "ffmpeg"), ("exiftool", "exiftool")):
        found = shutil.which(binary)
        status = "[green]OK[/green]" if found else "[yellow]MISSING[/yellow]"
        table.add_row(f"binary:{binary}", status, found or f"Install with: brew install {brew_pkg}")

    table.add_row("render:encoder", "[green]OK[/green]", cfg.render.resolved_encoder())

    for label, value in (
        ("env:GEMINI_API_KEY", secrets.gemini_api_key),
        ("env:GOOGLE_PLACES_API_KEY", secrets.google_places_api_key),
        ("env:NOTIFY_EMAIL_TO", secrets.notify_email_to),
    ):
        status = "[green]SET[/green]" if value else "[yellow]UNSET[/yellow]"
        table.add_row(label, status, "configured" if value else "set in .env")

    console.print(table)
