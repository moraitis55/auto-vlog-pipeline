"""Configuration models and YAML/.env loader (local-first, cloud-ready)."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class IngestConfig(BaseModel):
    min_clip_duration_sec: float = 1.5
    min_sharpness_score: float = 50.0
    keyframes_per_scene: int = 2
    video_extensions: list[str] = Field(default_factory=lambda: [".mp4", ".mov", ".m4v"])


class GeofenceConfig(BaseModel):
    cluster_radius_meters: float = 150.0
    gpx_max_time_diff_sec: int = 300
    notes_filename: str = "notes.txt"


class DirectorConfig(BaseModel):
    provider: Literal["gemini", "openai"] = "gemini"
    model: str = "gemini-3.5-flash-lite"
    target_format: Literal["shorts", "vlog"] = "shorts"
    target_duration_sec: int = 75
    narration_density: Literal["sparse", "balanced", "full"] = "balanced"
    language: str = "en"


class NarrationConfig(BaseModel):
    engine: Literal["kokoro"] = "kokoro"
    voice: str = "am_michael"
    speed: float = 1.0
    whisper_model: str = "base"


class RenderConfig(BaseModel):
    encoder: Literal["auto", "h264_videotoolbox", "libx264"] = "auto"
    resolution: Literal["1080p", "4k"] = "1080p"
    fps: int = 30
    crf: int = 20
    ducking_threshold_db: float = -24.0
    ducking_ratio: float = 6.0
    music_dir: Path | None = Path("music")
    bgm_volume: float = 0.18
    burn_captions: bool = True
    location_overlays: bool = True

    def resolved_encoder(self) -> Literal["h264_videotoolbox", "libx264"]:
        """Pick hardware acceleration on Apple Silicon macOS, libx264 elsewhere."""
        if self.encoder != "auto":
            return self.encoder
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            return "h264_videotoolbox"
        return "libx264"


class PublishConfig(BaseModel):
    enabled: bool = False
    privacy_status: Literal["unlisted", "private", "public"] = "unlisted"
    category_id: str = "19"  # 19 = Travel & Events
    notify_email: bool = True


class PipelineConfig(BaseModel):
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    geofence: GeofenceConfig = Field(default_factory=GeofenceConfig)
    director: DirectorConfig = Field(default_factory=DirectorConfig)
    narration: NarrationConfig = Field(default_factory=NarrationConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    publish: PublishConfig = Field(default_factory=PublishConfig)


class SecretsSettings(BaseSettings):
    """Environment-driven secrets so nothing is hardcoded for local or cloud runs."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str | None = None
    google_places_api_key: str | None = None
    youtube_client_secrets_path: Path = Path("client_secret.json")
    youtube_token_path: Path = Path("token.json")
    notify_email_to: str | None = None


def load_config(config_path: Path | None = None) -> PipelineConfig:
    """Load pipeline config from YAML if provided/present, otherwise use defaults."""
    if config_path is None:
        default_path = Path("config.yaml")
        if not default_path.exists():
            return PipelineConfig()
        config_path = default_path

    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return PipelineConfig.model_validate(data)
