"""Stage 2: 3-tier GPS fallback (EXIF -> GPX sync -> notes.txt), spatial clustering, Places API."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx

from auto_vlog.config import GeofenceConfig
from auto_vlog.schemas import (
    ClipAsset,
    GPSCoordinate,
    IngestManifest,
    LocationManifest,
    LocationStop,
    PlaceCandidate,
)
from auto_vlog.stages.base import (
    PipelineStage,
    StageContext,
    WorkspacePaths,
    read_artifact,
    write_artifact,
)

EARTH_RADIUS_M = 6_371_000.0
PLACES_NEARBY_URL = "https://places.googleapis.com/v1/places:searchNearby"
GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"


@dataclass(frozen=True)
class GPXPoint:
    timestamp: datetime
    lat: float
    lon: float
    altitude_m: float | None = None


@dataclass
class _StopCluster:
    coords: list[GPSCoordinate] = field(default_factory=list)
    clip_ids: list[str] = field(default_factory=list)
    sources: set[str] = field(default_factory=set)

    @property
    def centroid(self) -> GPSCoordinate:
        lat = sum(c.lat for c in self.coords) / len(self.coords)
        lon = sum(c.lon for c in self.coords) / len(self.coords)
        alts = [c.altitude_m for c in self.coords if c.altitude_m is not None]
        alt = round(sum(alts) / len(alts), 1) if alts else None
        primary_source: Literal["exif", "gpx", "notes"] = (
            "exif" if "exif" in self.sources else "gpx"
        )
        return GPSCoordinate(
            lat=round(lat, 6),
            lon=round(lon, 6),
            altitude_m=alt,
            source=primary_source,
        )


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def _ensure_utc(dt: datetime) -> datetime:
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def load_gpx_points(input_dir: Path) -> list[GPXPoint]:
    """Load and chronologically sort all timestamped track points from *.gpx files in input_dir."""
    import gpxpy

    gpx_files = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".gpx"
    )
    points: list[GPXPoint] = []
    for gpx_file in gpx_files:
        gpx = gpxpy.parse(gpx_file.read_text(encoding="utf-8"))
        for track in gpx.tracks:
            for segment in track.segments:
                for pt in segment.points:
                    if pt.time is None:
                        continue
                    points.append(
                        GPXPoint(
                            timestamp=_ensure_utc(pt.time),
                            lat=float(pt.latitude),
                            lon=float(pt.longitude),
                            altitude_m=float(pt.elevation) if pt.elevation is not None else None,
                        )
                    )
    points.sort(key=lambda p: p.timestamp)
    return points


def match_gpx_coordinate(
    capture_time: datetime | None,
    gpx_points: list[GPXPoint],
    max_time_diff_sec: int,
) -> GPSCoordinate | None:
    """Find the closest GPX track point within max_time_diff_sec of capture_time."""
    if capture_time is None or not gpx_points:
        return None

    target = _ensure_utc(capture_time)
    timestamps = [p.timestamp for p in gpx_points]
    idx = bisect.bisect_left(timestamps, target)

    candidates: list[GPXPoint] = []
    if idx < len(gpx_points):
        candidates.append(gpx_points[idx])
    if idx > 0:
        candidates.append(gpx_points[idx - 1])

    best = min(candidates, key=lambda p: abs((p.timestamp - target).total_seconds()))
    if abs((best.timestamp - target).total_seconds()) > max_time_diff_sec:
        return None

    return GPSCoordinate(
        lat=best.lat,
        lon=best.lon,
        altitude_m=best.altitude_m,
        source="gpx",
    )


def resolve_clip_coordinates(
    clips: list[ClipAsset],
    gpx_points: list[GPXPoint],
    max_time_diff_sec: int,
) -> dict[str, GPSCoordinate | None]:
    """Plan A (EXIF) -> Plan B (GPX timestamp sync) for each clip."""
    resolved: dict[str, GPSCoordinate | None] = {}
    for clip in clips:
        if clip.gps is not None:
            resolved[clip.clip_id] = clip.gps
        else:
            resolved[clip.clip_id] = match_gpx_coordinate(
                clip.created_at, gpx_points, max_time_diff_sec
            )
    return resolved


def cluster_clips_by_location(
    clips: list[ClipAsset],
    coords_by_clip: dict[str, GPSCoordinate | None],
    radius_meters: float,
) -> tuple[list[_StopCluster], list[str]]:
    """Chronologically cluster consecutive clips whose GPS falls within radius_meters."""
    clusters: list[_StopCluster] = []
    unlocated_clip_ids: list[str] = []

    for clip in clips:
        coord = coords_by_clip.get(clip.clip_id)
        if coord is None:
            unlocated_clip_ids.append(clip.clip_id)
            continue

        if clusters:
            last = clusters[-1]
            centroid = last.centroid
            dist = haversine_meters(centroid.lat, centroid.lon, coord.lat, coord.lon)
            if dist <= radius_meters:
                last.coords.append(coord)
                last.clip_ids.append(clip.clip_id)
                last.sources.add(coord.source)
                continue

        clusters.append(
            _StopCluster(
                coords=[coord],
                clip_ids=[clip.clip_id],
                sources={coord.source},
            )
        )

    return clusters, unlocated_clip_ids


def build_maps_url(lat: float, lon: float) -> str:
    return f"https://www.google.com/maps/search/?api=1&query={lat:.6f},{lon:.6f}"


def _extract_city_country(address_components: list[dict]) -> tuple[str | None, str | None]:
    city: str | None = None
    region: str | None = None
    country: str | None = None
    for comp in address_components:
        types = set(comp.get("types", []))
        text = comp.get("longText") or comp.get("long_name")
        if not text:
            continue
        if "locality" in types and city is None:
            city = str(text)
        elif "administrative_area_level_1" in types and region is None:
            region = str(text)
        if "country" in types and country is None:
            country = str(text)
    return city or region, country


def lookup_place_google(
    center: GPSCoordinate,
    radius_meters: float,
    api_key: str,
    client: httpx.Client | None = None,
    max_results: int = 5,
) -> dict[str, object] | None:
    """Enrich coordinates using Google Places API (New) with Geocoding API fallback."""
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        resp = http.post(
            PLACES_NEARBY_URL,
            headers={
                "X-Goog-Api-Key": api_key,
                "X-Goog-FieldMask": (
                    "places.id,places.displayName,places.primaryType,"
                    "places.googleMapsUri,places.addressComponents"
                ),
            },
            json={
                "maxResultCount": max(1, min(max_results, 10)),
                "locationRestriction": {
                    "circle": {
                        "center": {"latitude": center.lat, "longitude": center.lon},
                        "radius": max(25.0, min(radius_meters, 5000.0)),
                    }
                },
            },
        )
        resp.raise_for_status()
        places = resp.json().get("places") or []
        if places:
            candidates: list[PlaceCandidate] = []
            for p in places:
                pname = (p.get("displayName") or {}).get("text")
                if not pname:
                    continue
                candidates.append(
                    PlaceCandidate(
                        name=str(pname),
                        primary_type=p.get("primaryType"),
                        place_id=p.get("id"),
                        google_maps_url=p.get("googleMapsUri"),
                    )
                )
            top = places[0]
            display_name = (top.get("displayName") or {}).get("text")
            city, country = _extract_city_country(top.get("addressComponents") or [])
            return {
                "name": display_name,
                "city": city,
                "country": country,
                "place_id": top.get("id"),
                "google_maps_url": top.get("googleMapsUri")
                or build_maps_url(center.lat, center.lon),
                "nearby_candidates": candidates,
            }

        # Fallback: reverse geocode for street / neighborhood / city
        geo_resp = http.get(
            GEOCODE_URL,
            params={"latlng": f"{center.lat},{center.lon}", "key": api_key},
        )
        geo_resp.raise_for_status()
        results = geo_resp.json().get("results") or []
        if results:
            top = results[0]
            city, country = _extract_city_country(top.get("address_components") or [])
            name = top.get("formatted_address")
            return {
                "name": name,
                "city": city,
                "country": country,
                "place_id": top.get("place_id"),
                "google_maps_url": build_maps_url(center.lat, center.lon),
                "nearby_candidates": [],
            }
    except (httpx.HTTPError, ValueError):
        return None
    finally:
        if owns_client:
            http.close()

    return None


def read_notes_file(input_dir: Path, notes_filename: str) -> str | None:
    """Plan C: read optional ground-truth notes.txt if present."""
    notes_path = input_dir / notes_filename
    if not notes_path.is_file():
        return None
    text = notes_path.read_text(encoding="utf-8").strip()
    return text or None


def build_location_manifest(
    ingest: IngestManifest,
    input_dir: Path,
    cfg: GeofenceConfig,
    google_places_api_key: str | None = None,
    http_client: httpx.Client | None = None,
) -> LocationManifest:
    """Resolve GPS, cluster stops, enrich place names, and attach notes.txt."""
    gpx_points = load_gpx_points(input_dir)
    raw_notes = read_notes_file(input_dir, cfg.notes_filename)
    coords_by_clip = resolve_clip_coordinates(ingest.clips, gpx_points, cfg.gpx_max_time_diff_sec)
    clusters, unlocated_clip_ids = cluster_clips_by_location(
        ingest.clips, coords_by_clip, cfg.cluster_radius_meters
    )

    stops: list[LocationStop] = []
    for idx, cluster in enumerate(clusters, start=1):
        center = cluster.centroid
        stop_id = f"stop_{idx:02d}"
        name = f"Stop {idx:02d} ({center.lat:.4f}, {center.lon:.4f})"
        city: str | None = None
        country: str | None = None
        place_id: str | None = None
        maps_url = build_maps_url(center.lat, center.lon)
        nearby_candidates: list[PlaceCandidate] = []

        if google_places_api_key:
            enriched = lookup_place_google(
                center,
                cfg.cluster_radius_meters,
                google_places_api_key,
                client=http_client,
            )
            if enriched:
                name = str(enriched.get("name") or name)
                city = enriched.get("city") if isinstance(enriched.get("city"), str) else None
                country = (
                    enriched.get("country") if isinstance(enriched.get("country"), str) else None
                )
                place_id = (
                    enriched.get("place_id") if isinstance(enriched.get("place_id"), str) else None
                )
                maps_url = str(enriched.get("google_maps_url") or maps_url)
                raw_candidates = enriched.get("nearby_candidates")
                if isinstance(raw_candidates, list):
                    nearby_candidates = raw_candidates

        stops.append(
            LocationStop(
                stop_id=stop_id,
                name=name,
                city=city,
                country=country,
                google_maps_url=maps_url,
                place_id=place_id,
                center=center,
                source=center.source,
                clip_ids=cluster.clip_ids,
                nearby_candidates=nearby_candidates,
            )
        )

    if unlocated_clip_ids:
        if not stops and raw_notes:
            # Plan C fallback: no GPS at all, use notes.txt as primary stop context
            first_line = next((ln.strip("-*• ").strip() for ln in raw_notes.splitlines() if ln.strip()), ingest.day_id)
            stops.append(
                LocationStop(
                    stop_id="stop_01",
                    name=first_line,
                    source="notes",
                    clip_ids=unlocated_clip_ids,
                    user_notes=raw_notes,
                )
            )
        else:
            stops.append(
                LocationStop(
                    stop_id="stop_unlocated",
                    name="Unlocated Clips",
                    source="unknown",
                    clip_ids=unlocated_clip_ids,
                )
            )

    return LocationManifest(
        day_id=ingest.day_id,
        stops=stops,
        raw_notes=raw_notes,
    )


class GeofenceStage(PipelineStage):
    name = "geofence"
    description = "Resolve GPS (EXIF/GPX/notes.txt), cluster stops, enrich via Google Places API"

    def artifact_path(self, paths: WorkspacePaths) -> Path:
        return paths.locations_json

    def run(self, ctx: StageContext) -> Path:
        ctx.paths.ensure_dirs()
        ingest = read_artifact(ctx.paths.ingest_json, IngestManifest)
        manifest = build_location_manifest(
            ingest=ingest,
            input_dir=ctx.paths.input_dir,
            cfg=ctx.config.geofence,
            google_places_api_key=ctx.secrets.google_places_api_key,
        )
        return write_artifact(ctx.paths.locations_json, manifest)
