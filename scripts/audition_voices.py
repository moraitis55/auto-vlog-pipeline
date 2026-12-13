"""Generate short Kokoro 82M voice audition clips from a day's 03_storyboard.json.

Usage:
    uv run python scripts/audition_voices.py ~/Movies/iphone/stenpire-walk
    uv run python scripts/audition_voices.py ~/Movies/iphone/stenpire-walk --full
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from rich.console import Console
from rich.table import Table

from auto_vlog.schemas import Storyboard
from auto_vlog.stages.base import WorkspacePaths, read_artifact
from auto_vlog.stages.s04_narration import synthesize_kokoro_wav

DEFAULT_VOICES: list[tuple[str, str]] = [
    ("am_michael", "US Male (default)"),
    ("am_fenrir", "US Male (deep/energetic)"),
    ("am_adam", "US Male"),
    ("am_echo", "US Male"),
    ("am_eric", "US Male"),
    ("am_liam", "US Male"),
    ("am_onyx", "US Male"),
    ("am_puck", "US Male"),
    ("af_heart", "US Female (warm)"),
    ("af_bella", "US Female"),
    ("af_nova", "US Female"),
    ("bm_george", "UK Male (documentary)"),
    ("bm_daniel", "UK Male"),
    ("bm_fable", "UK Male"),
    ("bm_lewis", "UK Male"),
    ("bf_emma", "UK Female"),
    ("bf_isabella", "UK Female"),
]


def _pick_sample_text(full_script: str, max_sentences: int = 2) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", full_script.strip()) if s.strip()]
    return " ".join(sentences[:max_sentences]) if sentences else full_script.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Audition Kokoro 82M voices on a storyboard script.")
    parser.add_argument("input_dir", type=Path, help="Day folder containing .auto_vlog_cache/03_storyboard.json")
    parser.add_argument("--work-dir", "-w", type=Path, default=None)
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed multiplier (default: 1.0)")
    parser.add_argument("--full", action="store_true", help="Synthesize the full script instead of first 2 sentences")
    parser.add_argument("--voices", nargs="+", default=None, help="Specific voice IDs to audition")
    args = parser.parse_args()

    console = Console()
    resolved_input = args.input_dir.expanduser().resolve()
    resolved_work = (
        args.work_dir.expanduser().resolve()
        if args.work_dir
        else resolved_input / ".auto_vlog_cache"
    )
    paths = WorkspacePaths(input_dir=resolved_input, work_dir=resolved_work)
    storyboard = read_artifact(paths.storyboard_json, Storyboard)

    sample_text = (
        storyboard.full_narration_script.strip()
        if args.full
        else _pick_sample_text(storyboard.full_narration_script, max_sentences=2)
    )
    out_dir = paths.work_dir / "voice_auditions"
    out_dir.mkdir(parents=True, exist_ok=True)

    voice_list = (
        [(v, "custom") for v in args.voices]
        if args.voices
        else DEFAULT_VOICES
    )

    console.print(f"[cyan]Sample text ({len(sample_text)} chars):[/cyan] {sample_text}\n")
    console.print(f"[cyan]Output folder:[/cyan] {out_dir}\n")

    table = Table(title="Kokoro 82M Voice Auditions")
    table.add_column("Voice", style="cyan")
    table.add_column("Style")
    table.add_column("Duration")
    table.add_column("File")

    for voice_id, label in voice_list:
        out_wav = out_dir / f"{voice_id}.wav"
        console.print(f"  🎙️  Generating [bold]{voice_id}[/bold] ({label})...", end=" ")
        try:
            dur = synthesize_kokoro_wav(sample_text, out_wav, voice=voice_id, speed=args.speed)
            console.print(f"[green]{dur:.1f}s[/green]")
            table.add_row(voice_id, label, f"{dur:.1f}s", out_wav.name)
        except Exception as exc:
            console.print(f"[red]FAILED: {exc}[/red]")
            table.add_row(voice_id, label, "ERR", str(exc)[:40])

    console.print()
    console.print(table)
    console.print(
        f"\n[green]Tip:[/green] Open [bold]{out_dir}[/bold] in Finder, press Spacebar on the first file, "
        "and use Down Arrow to compare all voices!"
    )


if __name__ == "__main__":
    main()
