"""Tests for Stage 5 render: ASS location overlays, 2-pass FFmpeg commands, and mocked render run."""

from __future__ import annotations

from pathlib import Path

from auto_vlog.config import RenderConfig
from auto_vlog.schemas import (
    ClipAsset,
    IngestManifest,
    NarrationAsset,
    Storyboard,
    StoryboardShot,
    YouTubeMetadata,
)
from auto_vlog.stages.base import WorkspacePaths
from auto_vlog.stages.s05_render import (
    ResolvedShot,
    build_combined_ass_overlay,
    build_final_mix_command,
    build_shot_prep_command,
    resolve_bgm_track,
    run_render,
    status_message_for_progress,
)


def test_build_combined_ass_overlay_merges_captions_and_locations(tmp_path: Path) -> None:
    captions = tmp_path / "captions.ass"
    captions.write_text(
        "[Script Info]\nPlayResX: 1080\nPlayResY: 1920\n\n"
        "[V4+ Styles]\nStyle: Default,Arial,68,&H0000E5FF,&H00FFFFFF,&H00101010,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,4,2,2,60,60,340,1\n\n"
        "[Events]\nDialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,Hello Gothenburg\n",
        encoding="utf-8",
    )
    shots = [
        StoryboardShot(
            shot_index=0,
            clip_id="c1",
            start_sec=0.0,
            end_sec=3.0,
            location_label="Stenpiren, Gothenburg",
        ),
        StoryboardShot(
            shot_index=1,
            clip_id="c2",
            start_sec=1.0,
            end_sec=5.0,
            location_label="Clarion Hotel Draken",
        ),
    ]
    out_ass = tmp_path / "overlays.ass"
    result = build_combined_ass_overlay(
        shots=shots,
        target_format="shorts",
        captions_ass_path=captions,
        burn_captions=True,
        location_overlays=True,
        out_ass_path=out_ass,
    )
    assert result == out_ass
    content = out_ass.read_text(encoding="utf-8")
    assert "Style: LocationBadge," in content
    assert "Hello Gothenburg" in content
    assert "• Stenpiren, Gothenburg" in content
    assert "0:00:03.00,0:00:07.00,LocationBadge,,0,0,0,,• Clarion Hotel Draken" in content


def test_build_shot_prep_command_uses_hwaccel_and_handles_silent_clip(tmp_path: Path) -> None:
    item = ResolvedShot(
        shot=StoryboardShot(shot_index=0, clip_id="c1", start_sec=1.5, end_sec=4.5),
        source_path=tmp_path / "c1.mov",
        has_audio=False,
    )
    cmd = build_shot_prep_command(
        ffmpeg_bin="/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
        item=item,
        target_format="shorts",
        cfg=RenderConfig(encoder="h264_videotoolbox"),
        out_shot_mp4=tmp_path / "shot_000.mp4",
    )
    assert "-hwaccel" in cmd
    assert "videotoolbox" in cmd
    assert "-ss" in cmd
    assert "-t" in cmd
    assert "anullsrc=r=48000:cl=stereo" in cmd
    assert "h264_videotoolbox" in cmd


def test_build_shot_prep_command_4k_resolution_and_bitrate(tmp_path: Path) -> None:
    item = ResolvedShot(
        shot=StoryboardShot(shot_index=0, clip_id="c1", start_sec=0.0, end_sec=3.0),
        source_path=tmp_path / "c1.mov",
        has_audio=True,
    )
    cmd = build_shot_prep_command(
        ffmpeg_bin="/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
        item=item,
        target_format="vlog",
        cfg=RenderConfig(encoder="h264_videotoolbox", resolution="4k"),
        out_shot_mp4=tmp_path / "shot_000.mp4",
    )
    vf = cmd[cmd.index("-vf") + 1]
    assert "scale=3840:2160:force_original_aspect_ratio=increase,crop=3840:2160" in vf
    assert "28M" in cmd


def test_build_final_mix_command_includes_ducking_apad_and_tpad(tmp_path: Path) -> None:
    cmd = build_final_mix_command(
        ffmpeg_bin="/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
        concat_list_path=tmp_path / "concat.txt",
        narration_wav=tmp_path / "narration.wav",
        total_video_dur=6.0,
        narration_duration_sec=8.5,
        cfg=RenderConfig(encoder="h264_videotoolbox"),
        output_mp4=tmp_path / "out.mp4",
        overlay_ass=tmp_path / "overlays.ass",
    )
    assert "-f" in cmd
    assert "concat" in cmd
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "tpad=stop_mode=clone" in fc
    assert "ass='" in fc
    assert "apad=whole_dur=8.500" in fc
    assert "sidechaincompress=" in fc
    assert "amix=inputs=2:duration=first" in fc


def test_resolve_bgm_track_priority(tmp_path: Path) -> None:
    day_dir = tmp_path / "day_01"
    music_dir = tmp_path / "music"
    (music_dir / "lofi").mkdir(parents=True)
    (music_dir / "chill").mkdir(parents=True)
    day_dir.mkdir()

    lofi_track = music_dir / "lofi" / "night_walk.mp3"
    chill_track = music_dir / "chill" / "sunset.mp3"
    lofi_track.write_bytes(b"mp3")
    chill_track.write_bytes(b"mp3")

    # Picks matching mood subfolder
    assert resolve_bgm_track(
        input_dir=day_dir, music_dir=music_dir, music_mood="lofi", day_id="day_01"
    ) == lofi_track

    # Falls back to any track in music_dir if mood folder is empty
    assert resolve_bgm_track(
        input_dir=day_dir, music_dir=music_dir, music_mood="cinematic", day_id="day_01"
    ) in {lofi_track, chill_track}

    # Per-day bgm.mp3 override takes top priority
    override = day_dir / "bgm.mp3"
    override.write_bytes(b"mp3")
    assert resolve_bgm_track(
        input_dir=day_dir, music_dir=music_dir, music_mood="lofi", day_id="day_01"
    ) == override


def test_build_final_mix_command_with_bgm_fades_and_ducking(tmp_path: Path) -> None:
    cmd = build_final_mix_command(
        ffmpeg_bin="/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
        concat_list_path=tmp_path / "concat.txt",
        narration_wav=tmp_path / "narration.wav",
        total_video_dur=20.0,
        narration_duration_sec=18.0,
        cfg=RenderConfig(encoder="h264_videotoolbox", bgm_volume=0.20),
        output_mp4=tmp_path / "out.mp4",
        bgm_path=tmp_path / "night_walk.mp3",
    )
    assert "-stream_loop" in cmd
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "afade=t=in:st=0:d=1.5" in fc
    assert "afade=t=out:st=17.500:d=2.5" in fc
    assert "volume=0.20[bgm]" in fc
    assert "[bed][vo_sc]sidechaincompress=" in fc


def test_status_message_for_progress() -> None:
    assert "Mixing" in status_message_for_progress(0.10)
    assert "Pinning" in status_message_for_progress(0.40)
    assert "Encoding" in status_message_for_progress(0.75)
    assert "Almost ready" in status_message_for_progress(0.99)


def test_run_render_two_pass_mocked(tmp_path: Path) -> None:
    input_dir = tmp_path / "stenpire-walk"
    work_dir = tmp_path / "work"
    input_dir.mkdir()
    (input_dir / "c1.mp4").write_bytes(b"fake-mp4")

    paths = WorkspacePaths(input_dir=input_dir, work_dir=work_dir)
    paths.ensure_dirs()
    (paths.audio_dir / "narration.wav").write_bytes(b"RIFF....WAVE")
    (paths.audio_dir / "captions.ass").write_text("[Events]\n", encoding="utf-8")

    ingest = IngestManifest(
        day_id="stenpire-walk",
        input_dir=str(input_dir),
        clips=[
            ClipAsset(
                clip_id="c1",
                filename="c1.mp4",
                relative_path="c1.mp4",
                duration_sec=10.0,
                width=1080,
                height=1920,
                fps=30.0,
            )
        ],
    )
    storyboard = Storyboard(
        day_id="stenpire-walk",
        target_format="vlog",
        full_narration_script="Hello from Gothenburg.",
        shots=[
            StoryboardShot(
                shot_index=0,
                clip_id="c1",
                start_sec=0.5,
                end_sec=5.5,
                location_label="Stenpiren",
            )
        ],
        youtube=YouTubeMetadata(title="Test", description="Test"),
    )
    narration = NarrationAsset(
        day_id="stenpire-walk",
        voice="am_michael",
        audio_path="audio/narration.wav",
        duration_sec=4.2,
        ass_path="audio/captions.ass",
    )

    executed_cmds: list[list[str]] = []

    def _fake_exec(cmd: list[str]) -> None:
        executed_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"rendered-mp4-bytes")

    manifest = run_render(
        ingest=ingest,
        storyboard=storyboard,
        narration=narration,
        paths=paths,
        cfg=RenderConfig(encoder="libx264"),
        ffmpeg_bin="/usr/bin/ffmpeg",
        has_libass=True,
        probe_audio_fn=lambda _: True,
        exec_fn=_fake_exec,
    )

    # 1 shot prep pass + 1 final mix pass = 2 FFmpeg calls
    assert len(executed_cmds) == 2
    assert manifest.day_id == "stenpire-walk"
    assert manifest.output_video_path == "output/stenpire-walk.mp4"
    assert manifest.encoder_used == "libx264"
    assert manifest.duration_sec == 5.0
    assert manifest.file_size_bytes == len(b"rendered-mp4-bytes")
    assert (paths.work_dir / "shots" / "concat.txt").exists()
    assert (paths.audio_dir / "overlays.ass").exists()
