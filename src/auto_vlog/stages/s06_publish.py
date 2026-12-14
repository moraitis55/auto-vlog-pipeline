"""Stage 6: Upload unlisted video to YouTube Data API v3 and send review email via Gmail API."""

from __future__ import annotations

import base64
from collections.abc import Callable
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

from auto_vlog.config import PublishConfig, SecretsSettings
from auto_vlog.schemas import PublishReceipt, RenderManifest, Storyboard
from auto_vlog.stages.base import (
    PipelineStage,
    StageContext,
    WorkspacePaths,
    read_artifact,
    write_artifact,
)

YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"
UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MB chunks for resumable upload


def required_oauth_scopes(notify_email: bool) -> list[str]:
    scopes = [YOUTUBE_UPLOAD_SCOPE]
    if notify_email:
        scopes.append(GMAIL_SEND_SCOPE)
    return scopes


def build_youtube_request_body(
    storyboard: Storyboard,
    cfg: PublishConfig,
) -> dict[str, Any]:
    """Assemble the YouTube Data API v3 videos.insert metadata body."""
    description_parts = [storyboard.youtube.description.strip()]
    if storyboard.youtube.chapters:
        chapters_block = "\n".join(storyboard.youtube.chapters)
        if chapters_block not in description_parts[0]:
            description_parts.append(f"\nChapters:\n{chapters_block}")

    return {
        "snippet": {
            "title": storyboard.youtube.title[:100],
            "description": "\n".join(p for p in description_parts if p),
            "tags": storyboard.youtube.tags[:30],
            "categoryId": cfg.category_id,
        },
        "status": {
            "privacyStatus": cfg.privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }


def _load_google_credentials(secrets: SecretsSettings, scopes: list[str]) -> Any:
    """Load, refresh, or interactively authorize Google OAuth2 credentials for given scopes."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    token_path = secrets.youtube_token_path.expanduser()
    client_secrets_path = secrets.youtube_client_secrets_path.expanduser()

    creds: Any = None
    if token_path.is_file():
        # Load without passing `scopes` so creds retains the actual scopes saved in token.json
        creds = Credentials.from_authorized_user_file(str(token_path))
        if not creds.has_scopes(scopes):
            creds = None

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.write_text(creds.to_json(), encoding="utf-8")
        return creds

    if creds and creds.valid:
        return creds

    if not client_secrets_path.is_file():
        raise FileNotFoundError(
            f"Google OAuth client secrets file not found: {client_secrets_path}. "
            "Download it from Google Cloud Console (OAuth 2.0 Desktop App) and set "
            "YOUTUBE_CLIENT_SECRETS_PATH in .env."
        )

    flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets_path), scopes)
    creds = flow.run_local_server(port=0)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def upload_to_youtube(
    video_path: Path,
    body: dict[str, Any],
    secrets: SecretsSettings,
    scopes: list[str] | None = None,
) -> tuple[str, str]:
    """Upload video_path via resumable YouTube Data API v3 request; return (video_id, url)."""
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    creds = _load_google_credentials(secrets, scopes or [YOUTUBE_UPLOAD_SCOPE])
    youtube = build("youtube", "v3", credentials=creds)
    media_body = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=UPLOAD_CHUNK_BYTES,
        resumable=True,
    )
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media_body)

    console = Console()
    response: dict[str, Any] | None = None
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]☁️  Uploading to YouTube (unlisted)...[/bold cyan]"),
        BarColumn(bar_width=28),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("upload", total=100.0)
        while response is None:
            status, response = request.next_chunk()
            if status is not None:
                progress.update(task_id, completed=round(status.progress() * 100.0, 1))
        progress.update(task_id, completed=100.0)

    video_id = str(response["id"])
    return video_id, f"https://youtu.be/{video_id}"


def build_notification_email(
    *,
    storyboard: Storyboard,
    render: RenderManifest,
    youtube_url: str,
    privacy_status: str,
    recipient: str,
) -> EmailMessage:
    """Build a concise review email with the unlisted YouTube link and metadata."""
    size_mb = render.file_size_bytes / (1024 * 1024)
    msg = EmailMessage()
    msg["Subject"] = f"[Auto-Vlog] Ready to review: {storyboard.youtube.title}"
    msg["To"] = recipient

    lines = [
        f"Your travel vlog for '{storyboard.day_id}' has finished uploading!",
        "",
        f"Watch & Review ({privacy_status}): {youtube_url}",
        f"Title: {storyboard.youtube.title}",
        f"Duration: {render.duration_sec:.1f}s | Size: {size_mb:.1f} MB | Format: {storyboard.target_format}",
        "",
        "Description:",
        storyboard.youtube.description,
    ]
    if storyboard.youtube.chapters:
        lines.extend(["", "Chapters:", *storyboard.youtube.chapters])

    msg.set_content("\n".join(lines))
    return msg


def send_gmail_notification(
    msg: EmailMessage,
    secrets: SecretsSettings,
    scopes: list[str] | None = None,
) -> None:
    """Send EmailMessage via Gmail API over HTTPS (port 443, never blocked by SMTP firewalls)."""
    from googleapiclient.discovery import build

    creds = _load_google_credentials(secrets, scopes or [YOUTUBE_UPLOAD_SCOPE, GMAIL_SEND_SCOPE])
    gmail = build("gmail", "v1", credentials=creds)
    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")
    gmail.users().messages().send(userId="me", body={"raw": raw}).execute()


def run_publish(
    *,
    storyboard: Storyboard,
    render: RenderManifest,
    paths: WorkspacePaths,
    cfg: PublishConfig,
    secrets: SecretsSettings,
    upload_fn: Callable[[Path, dict[str, Any], SecretsSettings], tuple[str, str]] | None = None,
    notify_fn: Callable[[EmailMessage, SecretsSettings], None] | None = None,
) -> PublishReceipt:
    """Upload rendered MP4 to YouTube (or dry-run) and optionally send a Gmail API notification."""
    video_path = paths.work_dir / render.output_video_path
    if not video_path.is_file():
        raise FileNotFoundError(f"Rendered video file missing: {video_path}")

    body = build_youtube_request_body(storyboard, cfg)
    console = Console()

    if not cfg.enabled:
        console.print(
            f"[yellow][DRY-RUN][/yellow] publish.enabled is false. "
            f"Ready to upload '{body['snippet']['title']}' ({video_path.name}) "
            f"as [bold]{cfg.privacy_status}[/bold]."
        )
        return PublishReceipt(
            day_id=storyboard.day_id,
            privacy_status=cfg.privacy_status,
            notified=False,
            dry_run=True,
        )

    scopes = required_oauth_scopes(cfg.notify_email and bool(secrets.notify_email_to))
    if upload_fn is not None:
        video_id, youtube_url = upload_fn(video_path, body, secrets)
    else:
        video_id, youtube_url = upload_to_youtube(video_path, body, secrets, scopes=scopes)
    console.print(f"[green]✅ Uploaded ({cfg.privacy_status}):[/green] {youtube_url}")

    notified = False
    if cfg.notify_email and secrets.notify_email_to:
        email_msg = build_notification_email(
            storyboard=storyboard,
            render=render,
            youtube_url=youtube_url,
            privacy_status=cfg.privacy_status,
            recipient=secrets.notify_email_to,
        )
        try:
            if notify_fn is not None:
                notify_fn(email_msg, secrets)
            else:
                send_gmail_notification(email_msg, secrets, scopes=scopes)
            notified = True
            console.print(f"[cyan]📧 Review email sent to:[/cyan] {secrets.notify_email_to}")
        except Exception as exc:  # noqa: BLE001 — optional notification must not lose upload receipt
            console.print(
                f"[yellow]⚠️  Video uploaded, but email notification failed:[/yellow] {exc}"
            )

    return PublishReceipt(
        day_id=storyboard.day_id,
        youtube_video_id=video_id,
        youtube_url=youtube_url,
        privacy_status=cfg.privacy_status,
        notified=notified,
        dry_run=False,
    )


class PublishStage(PipelineStage):
    name = "publish"
    description = "Upload rendered video to YouTube (unlisted) and send review email via Gmail API"

    def artifact_path(self, paths: WorkspacePaths) -> Path:
        return paths.publish_json

    def run(self, ctx: StageContext) -> Path:
        ctx.paths.ensure_dirs()
        storyboard = read_artifact(ctx.paths.storyboard_json, Storyboard)
        render = read_artifact(ctx.paths.render_json, RenderManifest)

        receipt = run_publish(
            storyboard=storyboard,
            render=render,
            paths=ctx.paths,
            cfg=ctx.config.publish,
            secrets=ctx.secrets,
        )
        return write_artifact(ctx.paths.publish_json, receipt)
