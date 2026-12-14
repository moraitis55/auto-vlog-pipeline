"""Stage 1: Ingest raw clips, probe metadata, detect scenes, score quality, extract keyframes.

Probing, scene detection, and sharpness/exposure scoring patterns are adapted from
JosephDoUrden/reelweave (MIT License), extended with ISO 6709 / exiftool GPS extraction
and persistent keyframe saving for the multimodal Vision Director.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from auto_vlog import media
from auto_vlog.config import IngestConfig
from auto_vlog.schemas import ClipAsset, GPSCoordinate, IngestManifest, SceneSegment
from auto_vlog.stages.base import PipelineStage, StageContext, WorkspacePaths, write_artifact

# DJI_20260613122106_0004_D.MP4 -> YYYYMMDDHHMMSS
_DJI_TIMESTAMP_RE = re.compile(r"(\d{14})_(\d+)_", re.IGNORECASE)


def discover_video_files(input_dir: Path, extensions: list[str]) -> list[Path]:
    """Return sorted video files inside input_dir (recursively, skipping hidden dirs/files)."""
    allowed = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in allowed
        and not any(part.startswith(".") for part in path.relative_to(input_dir).parts)
    )


def parse_capture_time(path: Path, ffprobe_meta: dict | None) -> datetime:
    """Extract capture time from DJI filename, then ffprobe creation_time, then file mtime."""
    if match := _DJI_TIMESTAMP_RE.search(path.name):
        try:
            return datetime.strptime(match.group(1), "%Y%m%d%H%M%S").replace(tzinfo=UTC)
        except ValueError:
            pass

    if ffprobe_meta:
        ct = ((ffprobe_meta.get("format", {}) or {}).get("tags", {}) or {}).get("creation_time")
        if ct:
            try:
                dt = datetime.fromisoformat(str(ct))
                return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
            except ValueError:
                pass

    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def _probe_with_opencv(path: Path) -> tuple[int, int, float, float]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video with OpenCV: {path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0.0
        return width, height, fps, duration
    finally:
        cap.release()


def probe_clip(path: Path, input_dir: Path) -> ClipAsset:
    """Probe dimensions, fps, duration, capture time, and GPS for a single clip."""
    meta = media.ffprobe_json(path)
    gps: GPSCoordinate | None = None

    if meta is not None:
        vstream = media.video_stream(meta)
        if vstream is None:
            raise ValueError(f"No video stream found in {path.name}")
        width, height = media.display_dimensions(vstream)
        fps = media.fps_of(vstream) or 30.0
        duration = float((meta.get("format", {}) or {}).get("duration", 0.0))
        gps = media.extract_gps_from_ffprobe(meta)
    else:
        width, height, fps, duration = _probe_with_opencv(path)

    if gps is None:
        gps = media.extract_gps_from_exiftool(path)

    return ClipAsset(
        clip_id=path.stem,
        filename=path.name,
        relative_path=str(path.relative_to(input_dir)),
        duration_sec=round(duration, 3),
        width=width,
        height=height,
        fps=round(fps, 3),
        is_vertical=height >= width,
        created_at=parse_capture_time(path, meta),
        gps=gps,
    )


def detect_scenes(
    path: Path,
    duration_sec: float,
    fps: float,
    min_scene_len_sec: float,
) -> list[tuple[float, float]]:
    """Detect scene boundaries using PySceneDetect, falling back to the full clip."""
    from scenedetect import AdaptiveDetector, detect

    min_len_frames = max(1, int(min_scene_len_sec * (fps or 30.0)))
    try:
        scene_list = detect(str(path), AdaptiveDetector(min_scene_len=min_len_frames))
    except (OSError, RuntimeError, ValueError):
        scene_list = []

    if not scene_list:
        return [(0.0, round(duration_sec, 3))]

    return [
        (round(start_tc.get_seconds(), 3), round(end_tc.get_seconds(), 3))
        for start_tc, end_tc in scene_list
    ]


def _sample_timestamps(start_sec: float, end_sec: float, count: int) -> list[float]:
    dur = max(0.0, end_sec - start_sec)
    if dur < 0.4 or count <= 1:
        return [round(start_sec + dur / 2.0, 3)]
    return [round(start_sec + dur * ((i + 1) / (count + 1)), 3) for i in range(count)]


def _extract_frame_opencv(src: Path, timestamp_sec: float, out_path: Path) -> bool:
    import cv2

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return False
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_sec) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            return False
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(out_path), frame))
    finally:
        cap.release()


def score_image_quality(image_path: Path) -> tuple[float, float] | None:
    """Return (sharpness_laplacian_var, mean_brightness) normalized to 480px width."""
    import cv2

    img = cv2.imread(str(image_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > 480:
        scale = 480.0 / w
        img = cv2.resize(img, (480, max(1, int(h * scale))))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    return sharpness, brightness


def compute_composite_quality(sharpness: float, brightness: float, sharpness_floor: float) -> float:
    """Combine sharpness (70%) and exposure (30%) into a 0..10 quality score."""
    denom = max(1.0, sharpness_floor * 3.0)
    sharp_norm = min(1.0, sharpness / denom)
    expo_norm = 1.0 - min(1.0, abs(brightness - 125.0) / 125.0)
    return round(10.0 * (0.7 * sharp_norm + 0.3 * expo_norm), 2)


def analyze_clip_scenes(
    clip_path: Path,
    clip: ClipAsset,
    paths: WorkspacePaths,
    cfg: IngestConfig,
) -> list[SceneSegment]:
    """Split clip into scenes, extract keyframes, and score sharpness/exposure."""
    raw_scenes = detect_scenes(
        clip_path,
        duration_sec=clip.duration_sec,
        fps=clip.fps,
        min_scene_len_sec=cfg.min_clip_duration_sec,
    )

    segments: list[SceneSegment] = []
    for idx, (start_sec, end_sec) in enumerate(raw_scenes):
        scene_id = f"{clip.clip_id}_s{idx:02d}"
        dur = max(0.0, end_sec - start_sec)
        timestamps = _sample_timestamps(start_sec, end_sec, cfg.keyframes_per_scene)

        sharpness_vals: list[float] = []
        brightness_vals: list[float] = []
        saved_keyframes: list[str] = []

        for kf_idx, ts in enumerate(timestamps):
            kf_file = paths.keyframes_dir / f"{scene_id}_kf{kf_idx}.jpg"
            extracted = media.extract_frame_ffmpeg(clip_path, ts, kf_file)
            if not extracted:
                extracted = _extract_frame_opencv(clip_path, ts, kf_file)
            if not extracted:
                continue

            saved_keyframes.append(str(kf_file.relative_to(paths.work_dir)))
            if metrics := score_image_quality(kf_file):
                sharpness_vals.append(metrics[0])
                brightness_vals.append(metrics[1])

        avg_sharpness = round(sum(sharpness_vals) / len(sharpness_vals), 1) if sharpness_vals else 0.0
        avg_brightness = round(sum(brightness_vals) / len(brightness_vals), 1) if brightness_vals else 0.0
        quality = (
            compute_composite_quality(avg_sharpness, avg_brightness, cfg.min_sharpness_score)
            if sharpness_vals
            else 0.0
        )
        accepted = dur >= cfg.min_clip_duration_sec and avg_sharpness >= cfg.min_sharpness_score

        segments.append(
            SceneSegment(
                scene_id=scene_id,
                start_sec=start_sec,
                end_sec=end_sec,
                sharpness_score=avg_sharpness,
                brightness_score=avg_brightness,
                quality_score=quality,
                keyframe_paths=saved_keyframes,
                accepted=accepted,
            )
        )

    return segments


class IngestStage(PipelineStage):
    name = "ingest"
    description = "Probe clips (ffprobe/exiftool), detect scenes, score sharpness, extract keyframes"

    def artifact_path(self, paths: WorkspacePaths) -> Path:
        return paths.ingest_json

    def run(self, ctx: StageContext) -> Path:
        ctx.paths.ensure_dirs()
        cfg = ctx.config.ingest
        video_files = discover_video_files(ctx.paths.input_dir, cfg.video_extensions)

        clips: list[ClipAsset] = []
        for video_path in video_files:
            clip = probe_clip(video_path, ctx.paths.input_dir)
            clip.scenes = analyze_clip_scenes(video_path, clip, ctx.paths, cfg)
            clips.append(clip)

        # Deterministic chronological ordering (capture time, then filename)
        clips.sort(key=lambda c: (c.created_at or datetime.min.replace(tzinfo=UTC), c.filename))

        manifest = IngestManifest(
            day_id=ctx.paths.day_id,
            input_dir=str(ctx.paths.input_dir),
            clips=clips,
        )
        return write_artifact(ctx.paths.ingest_json, manifest)
