"""Tests for Stage 2 geofencing: EXIF clustering, GPX sync, notes.txt fallback, and Places API."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx

from auto_vlog.config import GeofenceConfig, PipelineConfig, SecretsSettings
from auto_vlog.schemas import ClipAsset, GPSCoordinate, IngestManifest, LocationManifest
from auto_vlog.stages.base import StageContext, WorkspacePaths, read_artifact, write_artifact
from auto_vlog.stages.s02_geofence import (
    GeofenceStage,
    build_location_manifest,
    haversine_meters,
)

SAMPLE_GPX = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="test">
  <trk>
    <name>Seoul Walk</name>
    <trkseg>
      <trkpt lat="37.5700" lon="126.9990"><ele>42.0</ele><time>2026-10-01T09:00:00Z</time></trkpt>
      <trkpt lat="37.5702" lon="126.9991"><ele>43.0</ele><time>2026-10-01T09:02:00Z</time></trkpt>
      <trkpt lat="37.5796" lon="126.9770"><ele>55.0</ele><time>2026-10-01T10:00:00Z</time></trkpt>
    </trkseg>
  </trk>
</gpx>
"""


def _clip(
    clip_id: str,
    created_at: datetime,
    gps: GPSCoordinate | None = None,
) -> ClipAsset:
    return ClipAsset(
        clip_id=clip_id,
        filename=f"{clip_id}.MP4",
        relative_path=f"{clip_id}.MP4",
        duration_sec=5.0,
        width=1920,
        height=1080,
        fps=30.0,
        created_at=created_at,
        gps=gps,
    )


def test_haversine_meters() -> None:
    # ~111 meters per 0.001 deg latitude
    dist = haversine_meters(37.5700, 126.9990, 37.5710, 126.9990)
    assert 105.0 < dist < 118.0
    assert haversine_meters(37.5700, 126.9990, 37.5700, 126.9990) == 0.0


def test_plan_a_exif_spatial_clustering(tmp_path: Path) -> None:
    ingest = IngestManifest(
        day_id="day_01",
        input_dir=str(tmp_path),
        clips=[
            _clip("c1", datetime(2026, 10, 1, 9, 0, tzinfo=UTC), GPSCoordinate(lat=37.5700, lon=126.9990)),
            # ~25m away -> same stop
            _clip("c2", datetime(2026, 10, 1, 9, 5, tzinfo=UTC), GPSCoordinate(lat=37.5702, lon=126.9991)),
            # ~2.2km away -> new stop
            _clip("c3", datetime(2026, 10, 1, 10, 0, tzinfo=UTC), GPSCoordinate(lat=37.5796, lon=126.9770)),
        ],
    )

    manifest = build_location_manifest(ingest, tmp_path, GeofenceConfig())
    assert len(manifest.stops) == 2
    assert manifest.stops[0].clip_ids == ["c1", "c2"]
    assert manifest.stops[0].source == "exif"
    assert manifest.stops[0].google_maps_url is not None
    assert manifest.stops[1].clip_ids == ["c3"]


def test_plan_b_gpx_timestamp_sync(tmp_path: Path) -> None:
    (tmp_path / "track.gpx").write_text(SAMPLE_GPX, encoding="utf-8")

    ingest = IngestManifest(
        day_id="day_01",
        input_dir=str(tmp_path),
        clips=[
            # 30s after first GPX point -> matched
            _clip("c1", datetime(2026, 10, 1, 9, 0, 30, tzinfo=UTC)),
            # 45s after third GPX point -> matched (separate stop ~2.2km away)
            _clip("c2", datetime(2026, 10, 1, 10, 0, 45, tzinfo=UTC)),
            # 3 hours later -> outside 300s window -> unlocated
            _clip("c3", datetime(2026, 10, 1, 13, 0, 0, tzinfo=UTC)),
        ],
    )

    manifest = build_location_manifest(ingest, tmp_path, GeofenceConfig())
    assert len(manifest.stops) == 3
    assert manifest.stops[0].source == "gpx"
    assert manifest.stops[0].clip_ids == ["c1"]
    assert manifest.stops[1].source == "gpx"
    assert manifest.stops[1].clip_ids == ["c2"]
    assert manifest.stops[2].stop_id == "stop_unlocated"
    assert manifest.stops[2].clip_ids == ["c3"]


def test_plan_c_notes_fallback_when_no_gps(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text(
        "- Hanoi Old Quarter\n- Train Street coffee\n",
        encoding="utf-8",
    )
    ingest = IngestManifest(
        day_id="Hanoi_Day_1",
        input_dir=str(tmp_path),
        clips=[_clip("c1", datetime(2026, 10, 1, 9, 0, tzinfo=UTC))],
    )

    manifest = build_location_manifest(ingest, tmp_path, GeofenceConfig())
    assert manifest.raw_notes is not None
    assert len(manifest.stops) == 1
    assert manifest.stops[0].source == "notes"
    assert manifest.stops[0].name == "Hanoi Old Quarter"
    assert manifest.stops[0].clip_ids == ["c1"]


def test_google_places_enrichment_mocked(tmp_path: Path) -> None:
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Goog-Api-Key"] == "test-key"
        return httpx.Response(
            200,
            json={
                "places": [
                    {
                        "id": "ChIJ-gwangjang",
                        "displayName": {"text": "Gwangjang Market"},
                        "primaryType": "market",
                        "googleMapsUri": "https://maps.google.com/?cid=12345",
                        "addressComponents": [
                            {"longText": "Seoul", "types": ["locality"]},
                            {"longText": "South Korea", "types": ["country"]},
                        ],
                    },
                    {
                        "id": "ChIJ-hotel",
                        "displayName": {"text": "Nearby Grand Hotel"},
                        "primaryType": "hotel",
                        "googleMapsUri": "https://maps.google.com/?cid=67890",
                    },
                ]
            },
        )

    ingest = IngestManifest(
        day_id="day_01",
        input_dir=str(tmp_path),
        clips=[
            _clip("c1", datetime(2026, 10, 1, 9, 0, tzinfo=UTC), GPSCoordinate(lat=37.5700, lon=126.9990))
        ],
    )
    client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    manifest = build_location_manifest(
        ingest,
        tmp_path,
        GeofenceConfig(),
        google_places_api_key="test-key",
        http_client=client,
    )
    assert len(manifest.stops) == 1
    stop = manifest.stops[0]
    assert stop.name == "Gwangjang Market"
    assert stop.city == "Seoul"
    assert stop.country == "South Korea"
    assert stop.place_id == "ChIJ-gwangjang"
    assert stop.google_maps_url == "https://maps.google.com/?cid=12345"
    assert [c.name for c in stop.nearby_candidates] == ["Gwangjang Market", "Nearby Grand Hotel"]
    assert stop.nearby_candidates[1].primary_type == "hotel"


def test_geofence_stage_reads_and_writes_artifacts(tmp_path: Path) -> None:
    input_dir = tmp_path / "day_01"
    work_dir = tmp_path / "work"
    input_dir.mkdir()
    paths = WorkspacePaths(input_dir=input_dir, work_dir=work_dir)
    paths.ensure_dirs()

    ingest = IngestManifest(
        day_id="day_01",
        input_dir=str(input_dir),
        clips=[
            _clip("c1", datetime(2026, 10, 1, 9, 0, tzinfo=UTC), GPSCoordinate(lat=37.5700, lon=126.9990))
        ],
    )
    write_artifact(paths.ingest_json, ingest)

    ctx = StageContext(paths=paths, config=PipelineConfig(), secrets=SecretsSettings())
    out = GeofenceStage().run(ctx)
    assert out == paths.locations_json
    loaded = read_artifact(out, LocationManifest)
    assert len(loaded.stops) == 1
    assert loaded.stops[0].clip_ids == ["c1"]
