"""Round-trip serialization tests for Pydantic stage contracts and pipeline caching."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from auto_vlog.config import PipelineConfig, SecretsSettings
from auto_vlog.pipeline import STAGE_ORDER, resolve_stage_slice, run_pipeline
from auto_vlog.schemas import (
    ClipAsset,
    GPSCoordinate,
    IngestManifest,
    LocationManifest,
    LocationStop,
    NarrationAsset,
    PublishReceipt,
    RenderManifest,
    SceneSegment,
    Storyboard,
    StoryboardShot,
    YouTubeMetadata,
)
from auto_vlog.stages.base import StageContext, WorkspacePaths, read_artifact, write_artifact


def test_stage_artifacts_round_trip(tmp_path: Path) -> None:
    ingest = IngestManifest(
        day_id="day_01",
        input_dir="/tmp/day_01",
        clips=[
            ClipAsset(
                clip_id="clip_001",
                filename="DJI_0001.MP4",
                relative_path="DJI_0001.MP4",
                duration_sec=12.5,
                width=3840,
                height=2160,
                fps=30.0,
                created_at=datetime(2026, 10, 1, 9, 30, tzinfo=UTC),
                gps=GPSCoordinate(lat=37.5700, lon=126.9990, source="exif"),
                scenes=[
                    SceneSegment(
                        scene_id="clip_001_s01",
                        start_sec=0.0,
                        end_sec=6.0,
                        sharpness_score=142.3,
                        keyframe_paths=["keyframes/clip_001_s01_0.jpg"],
                    )
                ],
            )
        ],
    )
    locations = LocationManifest(
        day_id="day_01",
        stops=[
            LocationStop(
                stop_id="stop_01",
                name="Gwangjang Market",
                city="Seoul",
                country="South Korea",
                google_maps_url="https://maps.google.com/?q=37.5700,126.9990",
                source="exif",
                clip_ids=["clip_001"],
            )
        ],
    )
    storyboard = Storyboard(
        day_id="day_01",
        target_format="shorts",
        full_narration_script="First stop in Seoul: street food at Gwangjang Market.",
        shots=[
            StoryboardShot(
                shot_index=0,
                clip_id="clip_001",
                start_sec=1.0,
                end_sec=5.5,
                stop_id="stop_01",
                location_label="Gwangjang Market, Seoul",
            )
        ],
        youtube=YouTubeMetadata(
            title="Day 1 in Seoul — Gwangjang Market Street Food",
            description="Exploring Gwangjang Market in Seoul.",
            tags=["seoul", "travel", "vlog"],
        ),
    )
    narration = NarrationAsset(
        day_id="day_01",
        voice="am_michael",
        audio_path="audio/narration.wav",
        duration_sec=4.2,
        srt_path="audio/captions.srt",
    )
    render = RenderManifest(
        day_id="day_01",
        output_video_path="output/day_01.mp4",
        encoder_used="h264_videotoolbox",
        duration_sec=4.5,
        file_size_bytes=12_345_678,
    )
    publish = PublishReceipt(day_id="day_01", dry_run=True)

    for model in (ingest, locations, storyboard, narration, render, publish):
        path = tmp_path / f"{type(model).__name__}.json"
        write_artifact(path, model)
        loaded = read_artifact(path, type(model))
        assert loaded == model


def test_resolve_stage_slice_validation() -> None:
    assert [s.name for s in resolve_stage_slice()] == STAGE_ORDER
    assert [s.name for s in resolve_stage_slice("geofence", "narration")] == [
        "geofence",
        "director",
        "narration",
    ]
    with pytest.raises(ValueError):
        resolve_stage_slice("unknown")
    with pytest.raises(ValueError):
        resolve_stage_slice("render", "ingest")


def test_pipeline_skips_cached_stage(tmp_path: Path) -> None:
    input_dir = tmp_path / "day_01"
    work_dir = tmp_path / "work"
    input_dir.mkdir()
    paths = WorkspacePaths(input_dir=input_dir, work_dir=work_dir)
    paths.ensure_dirs()

    write_artifact(
        paths.ingest_json,
        IngestManifest(day_id="day_01", input_dir=str(input_dir), clips=[]),
    )
    ctx = StageContext(paths=paths, config=PipelineConfig(), secrets=SecretsSettings(), force=False)
    statuses: list[tuple[str, str]] = []
    results = run_pipeline(
        ctx,
        from_stage="ingest",
        to_stage="ingest",
        on_status=lambda name, status, _: statuses.append((name, status)),
    )
    assert results["ingest"] == paths.ingest_json
    assert statuses == [("ingest", "cached")]
