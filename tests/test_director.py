"""Tests for Stage 3 director: payload building, keyframe collection, sanitization, and Gemini mock."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from auto_vlog.config import DirectorConfig
from auto_vlog.schemas import (
    ClipAsset,
    IngestManifest,
    LocationManifest,
    LocationStop,
    PlaceCandidate,
    SceneSegment,
    Storyboard,
    StoryboardShot,
    YouTubeMetadata,
)
from auto_vlog.stages.s03_director import (
    build_director_context_payload,
    collect_keyframe_attachments,
    filter_clips_for_format,
    generate_storyboard_gemini,
    validate_and_sanitize_storyboard,
)


def _sample_ingest_and_locations(work_dir: Path) -> tuple[IngestManifest, LocationManifest]:
    kf_dir = work_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    kf1 = kf_dir / "c1_s00_kf0.jpg"
    kf1.write_bytes(b"\xff\xd8\xff\xd9")  # minimal JPEG marker bytes

    ingest = IngestManifest(
        day_id="stenpire-walk",
        input_dir="/tmp/stenpire-walk",
        clips=[
            ClipAsset(
                clip_id="c1",
                filename="IMG_0001.MOV",
                relative_path="IMG_0001.MOV",
                duration_sec=10.0,
                width=1080,
                height=1920,
                fps=30.0,
                is_vertical=True,
                created_at=datetime(2026, 12, 13, 14, 0, tzinfo=UTC),
                scenes=[
                    SceneSegment(
                        scene_id="c1_s00",
                        start_sec=0.0,
                        end_sec=10.0,
                        sharpness_score=120.0,
                        quality_score=8.5,
                        keyframe_paths=["keyframes/c1_s00_kf0.jpg"],
                        accepted=True,
                    )
                ],
            )
        ],
    )
    locations = LocationManifest(
        day_id="stenpire-walk",
        raw_notes="Filmed Clarion Hotel from across the street.",
        stops=[
            LocationStop(
                stop_id="stop_01",
                name="Second-Hand Store",
                city="Gothenburg",
                country="Sweden",
                google_maps_url="https://maps.google.com/?q=57.705,11.958",
                source="exif",
                clip_ids=["c1"],
                nearby_candidates=[
                    PlaceCandidate(name="Second-Hand Store", primary_type="thrift_store"),
                    PlaceCandidate(
                        name="Clarion Hotel Draken",
                        primary_type="hotel",
                        google_maps_url="https://maps.google.com/?cid=999",
                    ),
                ],
            )
        ],
    )
    return ingest, locations


def test_filter_clips_for_format_mixed_and_fallback() -> None:
    vertical = ClipAsset(
        clip_id="v1",
        filename="v1.MOV",
        relative_path="v1.MOV",
        duration_sec=5.0,
        width=1080,
        height=1920,
        fps=30.0,
        is_vertical=True,
    )
    horizontal = ClipAsset(
        clip_id="h1",
        filename="h1.MOV",
        relative_path="h1.MOV",
        duration_sec=8.0,
        width=1920,
        height=1080,
        fps=30.0,
        is_vertical=False,
    )

    assert [c.clip_id for c in filter_clips_for_format([vertical, horizontal], "shorts")] == ["v1"]
    assert [c.clip_id for c in filter_clips_for_format([vertical, horizontal], "vlog")] == ["h1"]
    # Fallback when only one orientation exists
    assert [c.clip_id for c in filter_clips_for_format([horizontal], "shorts")] == ["h1"]
    assert [c.clip_id for c in filter_clips_for_format([vertical], "vlog")] == ["v1"]


def test_build_director_payload_and_keyframes(tmp_path: Path) -> None:
    ingest, locations = _sample_ingest_and_locations(tmp_path)
    cfg = DirectorConfig()

    payload = build_director_context_payload(ingest, locations, cfg)
    assert payload["notes_txt"] == "Filmed Clarion Hotel from across the street."
    assert len(payload["stops"][0]["nearby_candidates"]) == 2
    assert payload["clips"][0]["stop_id"] == "stop_01"

    attachments = collect_keyframe_attachments(ingest, tmp_path)
    assert len(attachments) == 1
    assert "clip_id=c1" in attachments[0][0]
    assert attachments[0][1].exists()


def test_validate_and_sanitize_storyboard_clamps_and_drops_invalid(tmp_path: Path) -> None:
    ingest, _ = _sample_ingest_and_locations(tmp_path)
    cfg = DirectorConfig(target_format="shorts")

    raw = Storyboard(
        day_id="wrong-day",
        target_format="vlog",
        full_narration_script="Walking along Stenpiren in Gothenburg.",
        shots=[
            # Hallucinated clip_id -> should be dropped
            StoryboardShot(shot_index=0, clip_id="ghost_clip", start_sec=0.0, end_sec=3.0),
            # Out-of-bounds timestamps -> should be clamped to [0.0, 10.0]
            StoryboardShot(
                shot_index=5,
                clip_id="c1",
                start_sec=-2.0,
                end_sec=14.5,
                stop_id="stop_01",
                location_label="Clarion Hotel Draken, Gothenburg",
            ),
        ],
        youtube=YouTubeMetadata(title="Gothenburg Walk", description="Test"),
    )

    cleaned = validate_and_sanitize_storyboard(raw, ingest, cfg)
    assert cleaned.day_id == "stenpire-walk"
    assert cleaned.target_format == "shorts"
    assert len(cleaned.shots) == 1
    assert cleaned.shots[0].shot_index == 0
    assert cleaned.shots[0].start_sec == 0.0
    assert cleaned.shots[0].end_sec == 10.0


def test_validate_raises_when_all_shots_invalid(tmp_path: Path) -> None:
    ingest, _ = _sample_ingest_and_locations(tmp_path)
    raw = Storyboard(
        day_id="stenpire-walk",
        full_narration_script="Empty",
        shots=[StoryboardShot(shot_index=0, clip_id="missing", start_sec=0.0, end_sec=2.0)],
        youtube=YouTubeMetadata(title="Test", description="Test"),
    )
    with pytest.raises(ValueError, match="zero valid shots"):
        validate_and_sanitize_storyboard(raw, ingest, DirectorConfig())


def test_generate_storyboard_gemini_mocked(tmp_path: Path) -> None:
    ingest, locations = _sample_ingest_and_locations(tmp_path)
    expected = Storyboard(
        day_id="stenpire-walk",
        target_format="shorts",
        full_narration_script="A crisp winter walk past Clarion Hotel in Gothenburg.",
        shots=[
            StoryboardShot(
                shot_index=0,
                clip_id="c1",
                start_sec=1.0,
                end_sec=7.0,
                stop_id="stop_01",
                location_label="Clarion Hotel Draken, Gothenburg",
                narration_text="A crisp winter walk past Clarion Hotel in Gothenburg.",
            )
        ],
        youtube=YouTubeMetadata(
            title="Gothenburg Waterfront Walk",
            description="Walk past Clarion Hotel Draken: https://maps.google.com/?cid=999",
            tags=["gothenburg", "travel"],
            chapters=["0:00 Clarion Hotel Draken"],
        ),
    )

    captured: dict[str, object] = {}

    class _FakeModels:
        def generate_content(self, *, model: str, contents: list[object], config: object) -> object:
            captured["model"] = model
            captured["contents"] = contents
            return SimpleNamespace(parsed=expected, text=expected.model_dump_json())

    fake_client = SimpleNamespace(models=_FakeModels())
    result = generate_storyboard_gemini(
        ingest=ingest,
        locations=locations,
        work_dir=tmp_path,
        cfg=DirectorConfig(),
        api_key="fake-key",
        client=fake_client,
    )

    assert captured["model"] == "gemini-3.5-flash-lite"
    assert len(captured["contents"]) == 4  # instructions + JSON + 1 keyframe label + 1 image Part
    assert result.shots[0].location_label == "Clarion Hotel Draken, Gothenburg"
    assert result.youtube.title == "Gothenburg Waterfront Walk"
