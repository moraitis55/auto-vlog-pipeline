"""Pydantic v2 stage contracts persisted as JSON between pipeline stages.

Every stage reads the upstream JSON artifact(s) and writes its own artifact,
enabling fast local iteration, deterministic rendering, and clean cloud migration.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

# --- Stage 1: Ingest & Quality Scoring ---


class GPSCoordinate(BaseModel):
    lat: float
    lon: float
    altitude_m: float | None = None
    source: Literal["exif", "gpx", "notes"] = "exif"


class SceneSegment(BaseModel):
    scene_id: str
    start_sec: float
    end_sec: float
    sharpness_score: float = 0.0
    brightness_score: float = 0.0
    quality_score: float = 0.0
    motion_score: float = 0.0
    keyframe_paths: list[str] = Field(default_factory=list)
    accepted: bool = True


class ClipAsset(BaseModel):
    clip_id: str
    filename: str
    relative_path: str
    duration_sec: float
    width: int
    height: int
    fps: float
    is_vertical: bool = False
    created_at: datetime | None = None
    gps: GPSCoordinate | None = None
    scenes: list[SceneSegment] = Field(default_factory=list)


class IngestManifest(BaseModel):
    schema_version: str = "1.0"
    day_id: str
    input_dir: str
    clips: list[ClipAsset] = Field(default_factory=list)


# --- Stage 2: Geofencing & Location Intelligence ---


class PlaceCandidate(BaseModel):
    name: str
    primary_type: str | None = None
    place_id: str | None = None
    google_maps_url: str | None = None


class LocationStop(BaseModel):
    stop_id: str
    name: str
    city: str | None = None
    country: str | None = None
    google_maps_url: str | None = None
    place_id: str | None = None
    center: GPSCoordinate | None = None
    source: Literal["exif", "gpx", "notes", "unknown"] = "unknown"
    clip_ids: list[str] = Field(default_factory=list)
    nearby_candidates: list[PlaceCandidate] = Field(default_factory=list)
    user_notes: str | None = None


class LocationManifest(BaseModel):
    schema_version: str = "1.0"
    day_id: str
    stops: list[LocationStop] = Field(default_factory=list)
    raw_notes: str | None = None


# --- Stage 3: Multimodal AI Director (Storyboard) ---


class StoryboardShot(BaseModel):
    shot_index: int
    clip_id: str
    start_sec: float
    end_sec: float
    stop_id: str | None = None
    location_label: str | None = None
    narration_text: str | None = None
    visual_rationale: str | None = None


class YouTubeMetadata(BaseModel):
    title: str
    description: str
    tags: list[str] = Field(default_factory=list)
    chapters: list[str] = Field(default_factory=list)


class Storyboard(BaseModel):
    schema_version: str = "1.0"
    day_id: str
    target_format: Literal["shorts", "vlog"] = "shorts"
    music_mood: Literal["chill", "upbeat", "cinematic", "lofi", "ambient"] = "chill"
    full_narration_script: str
    shots: list[StoryboardShot] = Field(default_factory=list)
    youtube: YouTubeMetadata


# --- Stage 4: Voiceover & Subtitles ---


class NarrationAsset(BaseModel):
    schema_version: str = "1.0"
    day_id: str
    voice: str
    audio_path: str
    duration_sec: float
    srt_path: str | None = None
    ass_path: str | None = None


# --- Stage 5: Deterministic FFmpeg Render ---


class RenderManifest(BaseModel):
    schema_version: str = "1.0"
    day_id: str
    output_video_path: str
    encoder_used: str
    duration_sec: float
    file_size_bytes: int


# --- Stage 6: Human-in-the-Loop Publish ---


class PublishReceipt(BaseModel):
    schema_version: str = "1.0"
    day_id: str
    youtube_video_id: str | None = None
    youtube_url: str | None = None
    privacy_status: str = "unlisted"
    notified: bool = False
    dry_run: bool = True
