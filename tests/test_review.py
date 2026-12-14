"""Tests for visual storyboard reviewer (state assembly, B-roll muting, shot deletion, save)."""

from __future__ import annotations

from pathlib import Path

import pytest

from auto_vlog.review import apply_review_save, build_review_state
from auto_vlog.schemas import (
    ClipAsset,
    IngestManifest,
    SceneSegment,
    Storyboard,
    StoryboardShot,
    YouTubeMetadata,
)
from auto_vlog.stages.base import WorkspacePaths, read_artifact, write_artifact


def _setup_workspace(tmp_path: Path) -> WorkspacePaths:
    input_dir = tmp_path / "jarntorget-walk"
    work_dir = tmp_path / "work"
    input_dir.mkdir()
    (input_dir / "DSCF0001.MOV").write_bytes(b"raw-mov")
    (input_dir / "DSCF0002.MOV").write_bytes(b"raw-mov")

    paths = WorkspacePaths(input_dir=input_dir, work_dir=work_dir)
    paths.ensure_dirs()
    (paths.keyframes_dir / "DSCF0001_s00_kf0.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    shots_dir = paths.work_dir / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    (shots_dir / "shot_000.mp4").write_bytes(b"rendered-shot")

    ingest = IngestManifest(
        day_id="jarntorget-walk",
        input_dir=str(input_dir),
        clips=[
            ClipAsset(
                clip_id="DSCF0001",
                filename="DSCF0001.MOV",
                relative_path="DSCF0001.MOV",
                duration_sec=8.0,
                width=3840,
                height=2160,
                fps=30.0,
                scenes=[
                    SceneSegment(
                        scene_id="DSCF0001_s00",
                        start_sec=0.0,
                        end_sec=8.0,
                        keyframe_paths=["keyframes/DSCF0001_s00_kf0.jpg"],
                    )
                ],
            ),
            ClipAsset(
                clip_id="DSCF0002",
                filename="DSCF0002.MOV",
                relative_path="DSCF0002.MOV",
                duration_sec=6.0,
                width=3840,
                height=2160,
                fps=30.0,
            ),
        ],
    )
    storyboard = Storyboard(
        day_id="jarntorget-walk",
        target_format="vlog",
        music_mood="lofi",
        full_narration_script="First line. Second line.",
        shots=[
            StoryboardShot(
                shot_index=0,
                clip_id="DSCF0001",
                start_sec=0.0,
                end_sec=6.0,
                location_label="Järntorget",
                narration_text="First line.",
            ),
            StoryboardShot(
                shot_index=1,
                clip_id="DSCF0002",
                start_sec=0.0,
                end_sec=5.0,
                location_label="Järntorget",
                narration_text="Second line.",
            ),
        ],
        youtube=YouTubeMetadata(title="Evening Walk", description="Gothenburg"),
    )
    write_artifact(paths.ingest_json, ingest)
    write_artifact(paths.storyboard_json, storyboard)
    return paths


def test_build_review_state_prefers_rendered_shot_and_attaches_poster(tmp_path: Path) -> None:
    paths = _setup_workspace(tmp_path)
    state = build_review_state(paths)

    assert state["day_id"] == "jarntorget-walk"
    assert len(state["shots"]) == 2
    # Shot 0 has pretrimmed rendered mp4 + keyframe poster
    assert state["shots"][0]["video_url"] == "/work/shots/shot_000.mp4"
    assert state["shots"][0]["is_pretrimmed"] is True
    assert state["shots"][0]["poster_url"] == "/work/keyframes/DSCF0001_s00_kf0.jpg"
    # Shot 1 falls back to raw input clip
    assert state["shots"][1]["video_url"] == "/input/DSCF0002.MOV"
    assert state["shots"][1]["is_pretrimmed"] is False


def test_apply_review_save_mutes_broll_and_deletes_shot(tmp_path: Path) -> None:
    paths = _setup_workspace(tmp_path)
    payload = {
        "music_mood": "chill",
        "youtube": {"title": "Updated Title", "description": "Updated Desc", "tags": ["se"], "chapters": []},
        "shots": [
            {
                "clip_id": "DSCF0001",
                "start_sec": 0.5,
                "end_sec": 5.5,
                "location_label": "Järntorget",
                "narration_text": "  ",  # muted to silent B-roll
            },
            {
                "clip_id": "DSCF0002",
                "start_sec": 0.0,
                "end_sec": 4.0,
                "location_label": "Haga",
                "narration_text": "Only spoken line.",
            },
            {
                "clip_id": "DSCF0002",
                "start_sec": 4.0,
                "end_sec": 6.0,
                "_deleted": True,
            },
        ],
    }

    saved = apply_review_save(paths, payload)
    assert saved.music_mood == "chill"
    assert saved.youtube.title == "Updated Title"
    assert len(saved.shots) == 2
    assert saved.shots[0].narration_text is None
    assert saved.shots[1].narration_text == "Only spoken line."
    assert saved.full_narration_script == "Only spoken line."

    reloaded = read_artifact(paths.storyboard_json, Storyboard)
    assert reloaded == saved


def test_apply_review_save_rejects_empty_shots(tmp_path: Path) -> None:
    paths = _setup_workspace(tmp_path)
    with pytest.raises(ValueError, match="zero active shots"):
        apply_review_save(paths, {"shots": [{"clip_id": "DSCF0001", "_deleted": True}]})
