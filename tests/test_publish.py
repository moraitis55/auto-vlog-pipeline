"""Tests for Stage 6 publish: YouTube metadata, dry-run mode, mocked upload, and email."""

from __future__ import annotations

from email.message import EmailMessage
from pathlib import Path
from typing import Any

from auto_vlog.config import PublishConfig, SecretsSettings
from auto_vlog.schemas import RenderManifest, Storyboard, StoryboardShot, YouTubeMetadata
from auto_vlog.stages.base import WorkspacePaths
from auto_vlog.stages.s06_publish import (
    build_notification_email,
    build_youtube_request_body,
    run_publish,
)


def _sample_artifacts(tmp_path: Path) -> tuple[WorkspacePaths, Storyboard, RenderManifest]:
    input_dir = tmp_path / "stenpire-walk"
    work_dir = tmp_path / "work"
    input_dir.mkdir()
    paths = WorkspacePaths(input_dir=input_dir, work_dir=work_dir)
    paths.ensure_dirs()
    (paths.output_dir / "stenpire-walk.mp4").write_bytes(b"0" * 2048)

    storyboard = Storyboard(
        day_id="stenpire-walk",
        target_format="shorts",
        full_narration_script="Evening walk in Gothenburg.",
        shots=[StoryboardShot(shot_index=0, clip_id="c1", start_sec=0.0, end_sec=5.0)],
        youtube=YouTubeMetadata(
            title="Evening Walk in Gothenburg",
            description="Strolling past Hotel Riverton to Clarion Hotel Draken.",
            tags=["gothenburg", "travel"],
            chapters=["0:00 Hotel Riverton", "0:35 Clarion Hotel Draken"],
        ),
    )
    render = RenderManifest(
        day_id="stenpire-walk",
        output_video_path="output/stenpire-walk.mp4",
        encoder_used="h264_videotoolbox",
        duration_sec=62.5,
        file_size_bytes=2048,
    )
    return paths, storyboard, render


def test_build_youtube_request_body_includes_chapters() -> None:
    storyboard = Storyboard(
        day_id="day_01",
        full_narration_script="Hi",
        youtube=YouTubeMetadata(
            title="Day 1",
            description="Walk summary.",
            tags=["travel"],
            chapters=["0:00 Start", "0:30 Finish"],
        ),
    )
    body = build_youtube_request_body(storyboard, PublishConfig(privacy_status="unlisted"))
    assert body["snippet"]["title"] == "Day 1"
    assert "Chapters:\n0:00 Start\n0:30 Finish" in body["snippet"]["description"]
    assert body["snippet"]["categoryId"] == "19"
    assert body["status"]["privacyStatus"] == "unlisted"


def test_run_publish_dry_run_skips_upload_and_email(tmp_path: Path) -> None:
    paths, storyboard, render = _sample_artifacts(tmp_path)
    receipt = run_publish(
        storyboard=storyboard,
        render=render,
        paths=paths,
        cfg=PublishConfig(enabled=False),
        secrets=SecretsSettings(),
    )
    assert receipt.dry_run is True
    assert receipt.youtube_video_id is None
    assert receipt.notified is False


def test_run_publish_live_uploads_and_sends_email_mocked(tmp_path: Path) -> None:
    paths, storyboard, render = _sample_artifacts(tmp_path)
    sent_emails: list[EmailMessage] = []

    def _fake_upload(
        video_path: Path, body: dict[str, Any], secrets: SecretsSettings
    ) -> tuple[str, str]:
        assert video_path.exists()
        assert body["status"]["privacyStatus"] == "unlisted"
        return "abc123XYZ", "https://youtu.be/abc123XYZ"

    def _fake_email(msg: EmailMessage, secrets: SecretsSettings) -> None:
        sent_emails.append(msg)

    secrets = SecretsSettings(notify_email_to="me@gmail.com")
    receipt = run_publish(
        storyboard=storyboard,
        render=render,
        paths=paths,
        cfg=PublishConfig(enabled=True, privacy_status="unlisted", notify_email=True),
        secrets=secrets,
        upload_fn=_fake_upload,
        notify_fn=_fake_email,
    )

    assert receipt.dry_run is False
    assert receipt.youtube_video_id == "abc123XYZ"
    assert receipt.youtube_url == "https://youtu.be/abc123XYZ"
    assert receipt.notified is True
    assert len(sent_emails) == 1
    assert "https://youtu.be/abc123XYZ" in sent_emails[0].get_content()


def test_build_notification_email_fields(tmp_path: Path) -> None:
    _, storyboard, render = _sample_artifacts(tmp_path)
    msg = build_notification_email(
        storyboard=storyboard,
        render=render,
        youtube_url="https://youtu.be/test123",
        privacy_status="unlisted",
        recipient="me@gmail.com",
    )
    assert "Evening Walk in Gothenburg" in msg["Subject"]
    assert "https://youtu.be/test123" in msg.get_content()
    assert "0:00 Hotel Riverton" in msg.get_content()
