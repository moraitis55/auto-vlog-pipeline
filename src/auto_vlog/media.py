"""FFmpeg, ffprobe, and exiftool helpers (adapted from JosephDoUrden/reelweave, MIT)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from auto_vlog.schemas import GPSCoordinate

# ISO 6709 string written by iPhone/Android/DJI cameras, e.g. "+37.5700+126.9990+045.20/"
_ISO6709_RE = re.compile(
    r"^(?P<lat>[+-]\d+(?:\.\d+)?)(?P<lon>[+-]\d+(?:\.\d+)?)(?P<alt>[+-]\d+(?:\.\d+)?)?/?$"
)


def _has_ass_filter(ffmpeg: str) -> bool:
    try:
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        for line in out.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1] in ("ass", "subtitles"):
                return True
    except (OSError, subprocess.SubprocessError):
        return False
    return False


@lru_cache(maxsize=1)
def find_ffmpeg() -> str | None:
    """Locate an ffmpeg binary, preferring Homebrew ffmpeg-full with libass support."""
    candidates: list[str] = []
    if env_bin := os.environ.get("AUTO_VLOG_FFMPEG"):
        candidates.append(env_bin)
    candidates.append("/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg")
    if which := shutil.which("ffmpeg"):
        candidates.append(which)

    for candidate in candidates:
        if candidate and Path(candidate).exists() and _has_ass_filter(candidate):
            return candidate
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


@lru_cache(maxsize=1)
def find_ffprobe() -> str | None:
    """Locate ffprobe alongside ffmpeg or on PATH."""
    if ff := find_ffmpeg():
        sibling = Path(ff).with_name("ffprobe")
        if sibling.exists():
            return str(sibling)
    return shutil.which("ffprobe")


def ffprobe_json(path: Path) -> dict | None:
    """Run ffprobe and return parsed JSON metadata, or None if ffprobe is unavailable."""
    ffprobe = find_ffprobe()
    if not ffprobe:
        return None
    cp = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(cp.stdout)


def video_stream(meta: dict) -> dict | None:
    for stream in meta.get("streams", []):
        if stream.get("codec_type") == "video":
            return stream
    return None


def has_audio_stream(meta: dict | None) -> bool:
    """Return True if ffprobe metadata contains at least one audio stream."""
    if not meta:
        return False
    return any(stream.get("codec_type") == "audio" for stream in meta.get("streams", []))


def ffmpeg_has_libass() -> bool:
    """Return True if the discovered ffmpeg binary supports the `ass`/`subtitles` filter."""
    ffmpeg = find_ffmpeg()
    return bool(ffmpeg and _has_ass_filter(ffmpeg))


def display_dimensions(vstream: dict) -> tuple[int, int]:
    """Apply display matrix / legacy rotation metadata to return displayed (width, height)."""
    width = int(vstream.get("width", 0))
    height = int(vstream.get("height", 0))
    rotation = 0

    for side_data in vstream.get("side_data_list", []) or []:
        if "rotation" in side_data:
            with contextlib.suppress(Exception):
                rotation = int(float(side_data["rotation"]))

    tags = vstream.get("tags", {}) or {}
    if "rotate" in tags:
        with contextlib.suppress(Exception):
            rotation = int(float(tags["rotate"]))

    if abs(rotation) % 180 == 90:
        return height, width
    return width, height


def fps_of(vstream: dict) -> float:
    rate = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "0/1"
    try:
        num, den = rate.split("/")
        den_f = float(den)
        return float(num) / den_f if den_f else 0.0
    except (ValueError, TypeError, AttributeError):
        return 0.0


def parse_iso6709(raw: str) -> GPSCoordinate | None:
    """Parse an ISO 6709 coordinate string (e.g. '+37.5700+126.9990/') into GPSCoordinate."""
    match = _ISO6709_RE.match(raw.strip())
    if not match:
        return None
    lat = float(match.group("lat"))
    lon = float(match.group("lon"))
    alt = float(match.group("alt")) if match.group("alt") is not None else None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return GPSCoordinate(lat=lat, lon=lon, altitude_m=alt, source="exif")


def extract_gps_from_ffprobe(meta: dict) -> GPSCoordinate | None:
    """Look for ISO 6709 location tags in ffprobe format tags."""
    tags = (meta.get("format", {}) or {}).get("tags", {}) or {}
    for key in (
        "location",
        "location-eng",
        "com.apple.quicktime.location.ISO6709",
    ):
        if (raw := tags.get(key)) and (coord := parse_iso6709(str(raw))):
            return coord
    return None


def extract_gps_from_exiftool(path: Path) -> GPSCoordinate | None:
    """Fallback GPS extraction via exiftool when installed."""
    exiftool = shutil.which("exiftool")
    if not exiftool:
        return None
    try:
        cp = subprocess.run(
            [exiftool, "-n", "-j", "-GPSLatitude", "-GPSLongitude", "-GPSAltitude", str(path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        rows = json.loads(cp.stdout)
        if not rows:
            return None
        row = rows[0]
        lat = row.get("GPSLatitude")
        lon = row.get("GPSLongitude")
        if lat is None or lon is None:
            return None
        alt = row.get("GPSAltitude")
        return GPSCoordinate(
            lat=float(lat),
            lon=float(lon),
            altitude_m=float(alt) if alt is not None else None,
            source="exif",
        )
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError, TypeError):
        return None


def extract_frame_ffmpeg(src: Path, timestamp_sec: float, out_path: Path) -> bool:
    """Extract a single rotation-corrected JPEG frame at timestamp_sec using ffmpeg."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cp = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{max(0.0, timestamp_sec):.3f}",
            "-i",
            str(src),
            "-frames:v",
            "1",
            "-update",
            "1",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return cp.returncode == 0 and out_path.exists()
