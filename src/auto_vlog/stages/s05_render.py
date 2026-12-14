"""Stage 5: Deterministic 2-pass FFmpeg render (hardware decode/encode, ducking, overlays, captions)."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from auto_vlog import media
from auto_vlog.config import RenderConfig
from auto_vlog.schemas import (
    IngestManifest,
    NarrationAsset,
    RenderManifest,
    Storyboard,
    StoryboardShot,
)
from auto_vlog.stages.base import (
    PipelineStage,
    StageContext,
    WorkspacePaths,
    read_artifact,
    write_artifact,
)


@dataclass(frozen=True)
class ResolvedShot:
    shot: StoryboardShot
    source_path: Path
    has_audio: bool


_PROGRESS_MESSAGES: list[tuple[float, str]] = [
    (0.25, "🎧  Mixing voiceover & ducking ambient sound..."),
    (0.60, "📍  Pinning locations & burning karaoke captions..."),
    (0.90, "🚀  Encoding final vlog with hardware acceleration..."),
    (1.01, "🍿  Almost ready—wrapping up your vlog!"),
]


def status_message_for_progress(fraction: float) -> str:
    """Return a friendly status message for the current final-mix completion fraction (0..1)."""
    clamped = max(0.0, min(1.0, fraction))
    for threshold, message in _PROGRESS_MESSAGES:
        if clamped < threshold:
            return message
    return _PROGRESS_MESSAGES[-1][1]


def target_resolution(
    target_format: Literal["shorts", "vlog"],
    resolution: Literal["1080p", "4k"] = "1080p",
) -> tuple[int, int]:
    if resolution == "4k":
        return (2160, 3840) if target_format == "shorts" else (3840, 2160)
    return (1080, 1920) if target_format == "shorts" else (1920, 1080)


def _db_to_linear(db: float) -> float:
    return max(0.001, min(1.0, 10.0 ** (db / 20.0)))


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape special characters for FFmpeg filtergraph file paths (e.g. ass='...')."""
    text = str(path.resolve())
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def _format_ass_time(seconds: float) -> str:
    cs_total = max(0, round(seconds * 100))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", r"\{").replace("}", r"\}")


def _encoder_args(cfg: RenderConfig) -> list[str]:
    encoder = cfg.resolved_encoder()
    if encoder == "h264_videotoolbox":
        bitrate = "28M" if cfg.resolution == "4k" else "8M"
        return ["-c:v", "h264_videotoolbox", "-b:v", bitrate, "-allow_sw", "1", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-crf", str(cfg.crf), "-preset", "medium", "-pix_fmt", "yuv420p"]


def build_combined_ass_overlay(
    *,
    shots: list[StoryboardShot],
    target_format: Literal["shorts", "vlog"],
    captions_ass_path: Path | None,
    burn_captions: bool,
    location_overlays: bool,
    out_ass_path: Path,
) -> Path | None:
    """Create a unified ASS file containing karaoke captions and/or top location badges."""
    if not burn_captions and not location_overlays:
        return None

    play_x, play_y = target_resolution(target_format)
    loc_font_size = 44 if target_format == "shorts" else 38
    loc_margin_v = 140 if target_format == "shorts" else 55
    location_style = (
        f"Style: LocationBadge,Arial,{loc_font_size},&H00FFFFFF,&H00FFFFFF,"
        f"&H00181818,&H90000000,-1,0,0,0,100,100,0,0,3,10,0,8,40,40,{loc_margin_v},1"
    )

    base_text = ""
    if burn_captions and captions_ass_path and captions_ass_path.is_file():
        base_text = captions_ass_path.read_text(encoding="utf-8")

    if not base_text:
        base_text = (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            f"PlayResX: {play_x}\n"
            f"PlayResY: {play_y}\n"
            "WrapStyle: 2\n"
            "ScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"{location_style}\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )
    elif location_overlays and "Style: LocationBadge," not in base_text:
        base_text = base_text.replace("\n[Events]\n", f"\n{location_style}\n\n[Events]\n", 1)

    extra_events: list[str] = []
    if location_overlays:
        cursor = 0.0
        for shot in shots:
            dur = max(0.0, shot.end_sec - shot.start_sec)
            if shot.location_label and dur > 0.0:
                label = _escape_ass_text(f"• {shot.location_label.strip()}")
                extra_events.append(
                    f"Dialogue: 1,{_format_ass_time(cursor)},{_format_ass_time(cursor + dur)},"
                    f"LocationBadge,,0,0,0,,{label}"
                )
            cursor += dur

    if not burn_captions and not extra_events:
        return None

    combined = base_text.rstrip() + "\n"
    if extra_events:
        combined += "\n".join(extra_events) + "\n"

    out_ass_path.parent.mkdir(parents=True, exist_ok=True)
    out_ass_path.write_text(combined, encoding="utf-8")
    return out_ass_path


def build_shot_prep_command(
    *,
    ffmpeg_bin: str,
    item: ResolvedShot,
    target_format: Literal["shorts", "vlog"],
    cfg: RenderConfig,
    out_shot_mp4: Path,
) -> list[str]:
    """Pass 1: Hardware-decode and normalize a single shot to the configured target resolution."""
    width, height = target_resolution(target_format, cfg.resolution)
    s = item.shot.start_sec
    dur = max(0.05, item.shot.end_sec - s)

    cmd: list[str] = [ffmpeg_bin, "-y"]
    if cfg.resolved_encoder() == "h264_videotoolbox":
        cmd.extend(["-hwaccel", "videotoolbox"])
    cmd.extend(["-ss", f"{s:.3f}", "-t", f"{dur:.3f}", "-i", str(item.source_path)])

    if not item.has_audio:
        cmd.extend(["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo"])

    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps={cfg.fps},format=yuv420p,setsar=1"
    )
    af = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"

    cmd.extend(
        [
            "-map",
            "0:v:0",
            "-map",
            "0:a:0" if item.has_audio else "1:a:0",
            "-vf",
            vf,
            "-af",
            af,
            *_encoder_args(cfg),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_shot_mp4),
        ]
    )
    return cmd


_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}


def _list_audio_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _AUDIO_EXTENSIONS
    )


def resolve_bgm_track(
    *,
    input_dir: Path,
    music_dir: Path | None,
    music_mood: str,
    day_id: str,
) -> Path | None:
    """Pick a BGM track: per-day bgm.* override -> music_dir/<mood> -> any track in music_dir."""
    for stem in ("bgm", "music"):
        for ext in sorted(_AUDIO_EXTENSIONS):
            candidate = input_dir / f"{stem}{ext}"
            if candidate.is_file():
                return candidate

    if music_dir is None:
        return None
    resolved_music_dir = music_dir.expanduser()
    if not resolved_music_dir.is_dir():
        return None

    mood_tracks = _list_audio_files(resolved_music_dir / music_mood)
    pool = mood_tracks
    if not pool:
        pool = sorted(
            p
            for p in resolved_music_dir.rglob("*")
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _AUDIO_EXTENSIONS
        )
    if not pool:
        return None

    # Deterministic rotation per day_id so re-renders are reproducible across runs
    digest = int(hashlib.sha256(day_id.encode("utf-8")).hexdigest(), 16)
    return pool[digest % len(pool)]


def build_final_mix_command(
    *,
    ffmpeg_bin: str,
    concat_list_path: Path,
    narration_wav: Path,
    total_video_dur: float,
    narration_duration_sec: float,
    cfg: RenderConfig,
    output_mp4: Path,
    overlay_ass: Path | None = None,
    bgm_path: Path | None = None,
) -> list[str]:
    """Pass 2: Concat normalized 1080p shots + optional BGM + sidechain ducking + ASS overlays."""
    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list_path),
        "-i",
        str(narration_wav),
    ]
    if bgm_path is not None:
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])

    filters: list[str] = []
    video_label = "0:v"

    # Freeze last frame slightly if narration extends past the final shot
    if narration_duration_sec > total_video_dur + 0.25:
        pad_sec = round(narration_duration_sec - total_video_dur + 0.2, 3)
        filters.append(f"[{video_label}]tpad=stop_mode=clone:stop_duration={pad_sec:.3f}[vpad]")
        video_label = "vpad"

    if overlay_ass is not None:
        escaped = _escape_ffmpeg_filter_path(overlay_ass)
        filters.append(f"[{video_label}]ass='{escaped}'[vout]")
        video_label = "vout"
    elif video_label == "0:v":
        filters.append("[0:v]null[vout]")
        video_label = "vout"

    # Pad both audio streams to the exact timeline length before asplit so sidechaincompress
    # + amix never deadlock when narration is shorter than the concatenated shots.
    final_dur = max(total_video_dur, narration_duration_sec)
    thresh = _db_to_linear(cfg.ducking_threshold_db)
    filters.append(
        f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
        f"apad=whole_dur={final_dur:.3f},atrim=duration={final_dur:.3f},"
        f"asetpts=PTS-STARTPTS,asplit=2[vo_sc][vo_mix]"
    )
    filters.append(
        f"[0:a]volume=0.45,apad=whole_dur={final_dur:.3f},"
        f"atrim=duration={final_dur:.3f},asetpts=PTS-STARTPTS[amb]"
    )

    bed_label = "amb"
    if bgm_path is not None:
        fade_out_start = max(0.0, final_dur - 2.5)
        fade_out_dur = min(2.5, final_dur)
        filters.append(
            f"[2:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"atrim=duration={final_dur:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out_start:.3f}:d={fade_out_dur:.3f},"
            f"volume={cfg.bgm_volume:.2f}[bgm]"
        )
        filters.append(
            "[amb][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[bed]"
        )
        bed_label = "bed"

    filters.append(
        f"[{bed_label}][vo_sc]sidechaincompress=threshold={thresh:.4f}:ratio={cfg.ducking_ratio:.1f}:"
        f"attack=20:release=350[bed_ducked]"
    )
    filters.append(
        "[bed_ducked][vo_mix]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
    )

    cmd.extend(["-filter_complex", ";".join(filters)])
    cmd.extend(["-map", f"[{video_label}]", "-map", "[aout]"])
    cmd.extend(_encoder_args(cfg))
    cmd.extend(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output_mp4)])
    return cmd


def _run_ffmpeg_quiet(cmd: list[str]) -> None:
    cp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if cp.returncode != 0:
        tail = (cp.stderr or "")[-2000:]
        raise RuntimeError(f"FFmpeg step failed (exit {cp.returncode}):\n{tail}")


def _run_ffmpeg_with_progress(cmd: list[str], total_duration_sec: float, console: Console) -> None:
    """Run final FFmpeg pass with a live Rich progress bar and rotating status messages."""
    progress_cmd = [cmd[0], "-nostats", "-progress", "pipe:1", *cmd[1:]]

    # Write stderr to a temp file instead of subprocess.PIPE so verbose FFmpeg/libass
    # warnings can never fill the 64 KB OS pipe buffer and deadlock the process.
    with (
        tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as stderr_file,
        subprocess.Popen(
            progress_cmd,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
        ) as proc,
    ):
        total = max(0.1, total_duration_sec)
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}[/bold cyan]"),
            BarColumn(bar_width=28),
            TaskProgressColumn(),
            TextColumn("[dim]{task.fields[speed]}[/dim]"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task(
                status_message_for_progress(0.0),
                total=total,
                speed="",
            )
            current_speed = ""
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if line.startswith("speed="):
                    val = line.split("=", 1)[1].strip()
                    if val and val != "N/A":
                        current_speed = f"({val})"
                elif line.startswith("out_time_us="):
                    raw_us = line.split("=", 1)[1].strip()
                    if raw_us.isdigit():
                        sec = int(raw_us) / 1_000_000.0
                        frac = min(1.0, sec / total)
                        progress.update(
                            task_id,
                            completed=min(sec, total),
                            description=status_message_for_progress(frac),
                            speed=current_speed,
                        )
                elif line == "progress=end":
                    progress.update(
                        task_id,
                        completed=total,
                        description="✨  Finalizing MP4 container...",
                        speed=current_speed,
                    )

        returncode = proc.wait()
        if returncode != 0:
            stderr_file.seek(0)
            tail = stderr_file.read()[-2000:]
            raise RuntimeError(f"FFmpeg final render failed (exit {returncode}):\n{tail}")


def run_render(
    *,
    ingest: IngestManifest,
    storyboard: Storyboard,
    narration: NarrationAsset,
    paths: WorkspacePaths,
    cfg: RenderConfig,
    ffmpeg_bin: str | None = None,
    has_libass: bool | None = None,
    probe_audio_fn: Callable[[Path], bool] | None = None,
    exec_fn: Callable[[list[str]], None] | None = None,
) -> RenderManifest:
    """Assemble the final MP4 in 2 fast passes and return RenderManifest."""
    paths.ensure_dirs()
    ffmpeg = ffmpeg_bin or media.find_ffmpeg()
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg not found. Install with: brew install ffmpeg-full")

    if not storyboard.shots:
        raise ValueError("Cannot render video: storyboard contains no shots.")

    clips_by_id = {c.clip_id: c for c in ingest.clips}
    audio_check = probe_audio_fn or (lambda p: media.has_audio_stream(media.ffprobe_json(p)))

    resolved_shots: list[ResolvedShot] = []
    for shot in storyboard.shots:
        clip = clips_by_id.get(shot.clip_id)
        if clip is None:
            raise FileNotFoundError(f"Clip '{shot.clip_id}' not found in 01_ingest.json.")
        src = paths.input_dir / clip.relative_path
        if not src.is_file():
            raise FileNotFoundError(f"Source video file missing: {src}")
        resolved_shots.append(
            ResolvedShot(shot=shot, source_path=src, has_audio=audio_check(src))
        )

    narration_wav = paths.work_dir / narration.audio_path
    if not narration_wav.is_file():
        raise FileNotFoundError(f"Narration audio file missing: {narration_wav}")

    libass_available = media.ffmpeg_has_libass() if has_libass is None else has_libass
    overlay_ass: Path | None = None
    if libass_available:
        captions_ass = paths.work_dir / narration.ass_path if narration.ass_path else None
        overlay_ass = build_combined_ass_overlay(
            shots=storyboard.shots,
            target_format=storyboard.target_format,
            captions_ass_path=captions_ass,
            burn_captions=cfg.burn_captions,
            location_overlays=cfg.location_overlays,
            out_ass_path=paths.audio_dir / "overlays.ass",
        )

    shots_dir = paths.work_dir / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    total_video_dur = sum(max(0.05, s.shot.end_sec - s.shot.start_sec) for s in resolved_shots)
    final_dur = round(max(total_video_dur, narration.duration_sec), 3)

    console = Console()
    shot_files: list[Path] = []

    # Pass 1: Hardware-decode & normalize 1 shot at a time (avoids 4K multi-input swap)
    if exec_fn is not None:
        for idx, item in enumerate(resolved_shots):
            shot_mp4 = shots_dir / f"shot_{idx:03d}.mp4"
            prep_cmd = build_shot_prep_command(
                ffmpeg_bin=ffmpeg,
                item=item,
                target_format=storyboard.target_format,
                cfg=cfg,
                out_shot_mp4=shot_mp4,
            )
            exec_fn(prep_cmd)
            shot_files.append(shot_mp4)
    else:
        console.print(
            f"[cyan]🎬 Preparing {len(resolved_shots)} shots (~{final_dur:.1f}s) "
            f"using [bold]{cfg.resolved_encoder()}[/bold]...[/cyan]"
        )
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}[/bold cyan]"),
            BarColumn(bar_width=28),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task("🎞️  Preparing shots...", total=len(resolved_shots))
            for idx, item in enumerate(resolved_shots):
                label = item.shot.location_label or item.shot.clip_id
                progress.update(
                    task_id,
                    description=f"🎞️  Shot {idx + 1}/{len(resolved_shots)}: {label[:32]}",
                )
                shot_mp4 = shots_dir / f"shot_{idx:03d}.mp4"
                prep_cmd = build_shot_prep_command(
                    ffmpeg_bin=ffmpeg,
                    item=item,
                    target_format=storyboard.target_format,
                    cfg=cfg,
                    out_shot_mp4=shot_mp4,
                )
                _run_ffmpeg_quiet(prep_cmd)
                shot_files.append(shot_mp4)
                progress.advance(task_id)

    concat_list = shots_dir / "concat.txt"
    concat_lines = [
        f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
        for p in shot_files
    ]
    concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    # Pass 2: Fast concat + optional mood-matched BGM + sidechain audio ducking + ASS overlays
    bgm_path = resolve_bgm_track(
        input_dir=paths.input_dir,
        music_dir=cfg.music_dir,
        music_mood=storyboard.music_mood,
        day_id=storyboard.day_id,
    )
    if bgm_path is not None and exec_fn is None:
        console.print(
            f"[cyan]🎵 Background music ({storyboard.music_mood}):[/cyan] {bgm_path.name}"
        )

    output_mp4 = paths.output_dir / f"{storyboard.day_id}.mp4"
    final_cmd = build_final_mix_command(
        ffmpeg_bin=ffmpeg,
        concat_list_path=concat_list,
        narration_wav=narration_wav,
        total_video_dur=total_video_dur,
        narration_duration_sec=narration.duration_sec,
        cfg=cfg,
        output_mp4=output_mp4,
        overlay_ass=overlay_ass,
        bgm_path=bgm_path,
    )

    if exec_fn is not None:
        exec_fn(final_cmd)
    else:
        _run_ffmpeg_with_progress(final_cmd, total_duration_sec=final_dur, console=console)

    size_bytes = output_mp4.stat().st_size if output_mp4.exists() else 0
    if exec_fn is None:
        size_mb = size_bytes / (1024 * 1024)
        console.print(f"[green]🎉 Vlog ready:[/green] {output_mp4} ({size_mb:.1f} MB)")

    return RenderManifest(
        day_id=storyboard.day_id,
        output_video_path=str(output_mp4.relative_to(paths.work_dir)),
        encoder_used=cfg.resolved_encoder(),
        duration_sec=final_dur,
        file_size_bytes=size_bytes,
    )


class RenderStage(PipelineStage):
    name = "render"
    description = "Assemble final video via deterministic FFmpeg filtergraph"

    def artifact_path(self, paths: WorkspacePaths) -> Path:
        return paths.render_json

    def run(self, ctx: StageContext) -> Path:
        ctx.paths.ensure_dirs()
        ingest = read_artifact(ctx.paths.ingest_json, IngestManifest)
        storyboard = read_artifact(ctx.paths.storyboard_json, Storyboard)
        narration = read_artifact(ctx.paths.narration_json, NarrationAsset)

        manifest = run_render(
            ingest=ingest,
            storyboard=storyboard,
            narration=narration,
            paths=ctx.paths,
            cfg=ctx.config.render,
        )
        return write_artifact(ctx.paths.render_json, manifest)
