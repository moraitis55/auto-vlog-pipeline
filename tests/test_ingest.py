"""Tests for Stage 1 ingest: media metadata parsing, quality scoring, and end-to-end synthetic clips."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from auto_vlog import media
from auto_vlog.config import PipelineConfig, SecretsSettings
from auto_vlog.schemas import IngestManifest
from auto_vlog.stages.base import StageContext, WorkspacePaths, read_artifact
from auto_vlog.stages.s01_ingest import (
    IngestStage,
    compute_composite_quality,
    discover_video_files,
    parse_capture_time,
)


def _write_synthetic_video(path: Path, *, sharp: bool, frames: int = 45, fps: float = 15.0) -> None:
    """Create a 3-second synthetic MP4 (either crisp checkerboard or flat blurry gray)."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for i in range(frames):
            if sharp:
                # High-contrast moving checkerboard -> high Laplacian variance
                grid = np.indices((240, 320)).sum(axis=0) // 16
                frame = np.where((grid + i) % 2 == 0, 220, 35).astype(np.uint8)
                bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            else:
                # Uniform flat gray -> ~0 sharpness
                bgr = np.full((240, 320, 3), 120, dtype=np.uint8)
            writer.write(bgr)
    finally:
        writer.release()


def test_parse_iso6709_gps() -> None:
    coord = media.parse_iso6709("+37.5700+126.9990+045.20/")
    assert coord is not None
    assert coord.lat == 37.57
    assert coord.lon == 126.999
    assert coord.altitude_m == 45.2
    assert coord.source == "exif"

    assert media.parse_iso6709("invalid") is None
    assert media.parse_iso6709("+99.0000+126.0000/") is None


def test_display_dimensions_rotation() -> None:
    assert media.display_dimensions({"width": 1920, "height": 1080}) == (1920, 1080)
    assert media.display_dimensions(
        {"width": 1920, "height": 1080, "side_data_list": [{"rotation": -90}]}
    ) == (1080, 1920)
    assert media.display_dimensions(
        {"width": 1920, "height": 1080, "tags": {"rotate": "90"}}
    ) == (1080, 1920)


def test_parse_capture_time_dji_and_ffprobe(tmp_path: Path) -> None:
    dji_file = tmp_path / "DJI_20260613122106_0004_D.MP4"
    dji_file.write_bytes(b"")
    assert parse_capture_time(dji_file, None) == datetime(2026, 6, 13, 12, 21, 6, tzinfo=UTC)

    other = tmp_path / "clip.mp4"
    other.write_bytes(b"")
    meta = {"format": {"tags": {"creation_time": "2026-10-02T08:15:00.000000Z"}}}
    assert parse_capture_time(other, meta) == datetime(2026, 10, 2, 8, 15, 0, tzinfo=UTC)


def test_compute_composite_quality() -> None:
    high = compute_composite_quality(sharpness=200.0, brightness=125.0, sharpness_floor=50.0)
    low = compute_composite_quality(sharpness=5.0, brightness=20.0, sharpness_floor=50.0)
    assert high == 10.0
    assert low < 2.0


def test_ingest_stage_end_to_end_synthetic_clips(tmp_path: Path) -> None:
    input_dir = tmp_path / "day_01"
    work_dir = tmp_path / "work"
    input_dir.mkdir()

    sharp_clip = input_dir / "DJI_20261001090000_0001_D.MP4"
    blurry_clip = input_dir / "DJI_20261001090500_0002_D.MP4"
    (input_dir / "notes.txt").write_text("Seoul morning", encoding="utf-8")

    _write_synthetic_video(sharp_clip, sharp=True)
    _write_synthetic_video(blurry_clip, sharp=False)

    discovered = discover_video_files(input_dir, [".mp4", ".mov"])
    assert [p.name for p in discovered] == [sharp_clip.name, blurry_clip.name]

    ctx = StageContext(
        paths=WorkspacePaths(input_dir=input_dir, work_dir=work_dir),
        config=PipelineConfig(),
        secrets=SecretsSettings(),
    )
    artifact_path = IngestStage().run(ctx)
    assert artifact_path == ctx.paths.ingest_json

    manifest = read_artifact(artifact_path, IngestManifest)
    assert manifest.day_id == "day_01"
    assert len(manifest.clips) == 2

    # Chronological order preserved
    assert manifest.clips[0].filename == sharp_clip.name
    assert manifest.clips[1].filename == blurry_clip.name

    # Sharp clip accepted with keyframes saved; blurry clip rejected
    sharp_scene = manifest.clips[0].scenes[0]
    blurry_scene = manifest.clips[1].scenes[0]
    assert sharp_scene.accepted is True
    assert sharp_scene.sharpness_score > 50.0
    assert len(sharp_scene.keyframe_paths) == 2
    for rel_kf in sharp_scene.keyframe_paths:
        assert (work_dir / rel_kf).exists()

    assert blurry_scene.accepted is False
    assert blurry_scene.sharpness_score < 5.0
