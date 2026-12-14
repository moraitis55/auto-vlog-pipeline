"""Stage 3: Multimodal Vision LLM Director -> Storyboard JSON + YouTube SEO metadata.

Sends representative keyframes alongside chronological clips, nearby place candidates,
and optional notes.txt to Gemini Flash using structured Pydantic output, then runs
deterministic validation/clamping against real clip boundaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from auto_vlog.config import DirectorConfig
from auto_vlog.schemas import (
    ClipAsset,
    IngestManifest,
    LocationManifest,
    LocationStop,
    SceneSegment,
    Storyboard,
    StoryboardShot,
)
from auto_vlog.stages.base import (
    PipelineStage,
    StageContext,
    WorkspacePaths,
    read_artifact,
    write_artifact,
)

MAX_KEYFRAMES_TO_SEND = 30
MIN_SHOT_DURATION_SEC = 0.5


def filter_clips_for_format(
    clips: list[ClipAsset],
    target_format: str,
) -> list[ClipAsset]:
    """Select vertical clips for Shorts and horizontal clips for Vlogs (fallback to all if none match)."""
    want_vertical = target_format == "shorts"
    matched = [c for c in clips if c.is_vertical == want_vertical]
    return matched if matched else clips


def select_clip_scenes(clip: ClipAsset) -> list[SceneSegment]:
    """Return accepted scenes for a clip, falling back to the highest-quality scene."""
    accepted = [s for s in clip.scenes if s.accepted]
    if accepted:
        return accepted
    if clip.scenes:
        return [max(clip.scenes, key=lambda s: s.quality_score)]
    return []


def _clip_to_stop_map(locations: LocationManifest) -> dict[str, LocationStop]:
    mapping: dict[str, LocationStop] = {}
    for stop in locations.stops:
        for cid in stop.clip_ids:
            mapping[cid] = stop
    return mapping


def build_director_context_payload(
    ingest: IngestManifest,
    locations: LocationManifest,
    cfg: DirectorConfig,
) -> dict[str, Any]:
    """Build a compact JSON summary of stops, candidates, clips, and scenes for the prompt."""
    stop_by_clip = _clip_to_stop_map(locations)

    stops_payload = []
    for stop in locations.stops:
        stops_payload.append(
            {
                "stop_id": stop.stop_id,
                "default_name": stop.name,
                "city": stop.city,
                "country": stop.country,
                "google_maps_url": stop.google_maps_url,
                "source": stop.source,
                "nearby_candidates": [
                    {
                        "name": c.name,
                        "type": c.primary_type,
                        "google_maps_url": c.google_maps_url,
                    }
                    for c in stop.nearby_candidates
                ],
                "clip_ids": stop.clip_ids,
            }
        )

    clips_payload = []
    selected_clips = filter_clips_for_format(ingest.clips, cfg.target_format)
    for clip in selected_clips:
        stop = stop_by_clip.get(clip.clip_id)
        scenes = select_clip_scenes(clip)
        clips_payload.append(
            {
                "clip_id": clip.clip_id,
                "filename": clip.filename,
                "duration_sec": clip.duration_sec,
                "is_vertical": clip.is_vertical,
                "created_at": clip.created_at.isoformat() if clip.created_at else None,
                "stop_id": stop.stop_id if stop else None,
                "scenes": [
                    {
                        "scene_id": s.scene_id,
                        "start_sec": s.start_sec,
                        "end_sec": s.end_sec,
                        "quality_score": s.quality_score,
                        "accepted": s.accepted,
                        "keyframe_count": len(s.keyframe_paths),
                    }
                    for s in scenes
                ],
            }
        )

    return {
        "day_id": ingest.day_id,
        "target_format": cfg.target_format,
        "target_duration_sec": cfg.target_duration_sec,
        "language": cfg.language,
        "notes_txt": locations.raw_notes,
        "stops": stops_payload,
        "clips": clips_payload,
    }


def collect_keyframe_attachments(
    ingest: IngestManifest,
    work_dir: Path,
    target_format: str | None = None,
    max_images: int = MAX_KEYFRAMES_TO_SEND,
) -> list[tuple[str, Path]]:
    """Collect (label, path) pairs for representative scene keyframes, capped at max_images."""
    clips = (
        filter_clips_for_format(ingest.clips, target_format)
        if target_format is not None
        else ingest.clips
    )
    items: list[tuple[str, Path]] = []
    for clip in clips:
        for scene in select_clip_scenes(clip):
            if not scene.keyframe_paths:
                continue
            # Pick the middle keyframe of each scene to keep token cost low
            mid_rel = scene.keyframe_paths[len(scene.keyframe_paths) // 2]
            kf_path = work_dir / mid_rel
            if kf_path.is_file():
                label = (
                    f"Keyframe for clip_id={clip.clip_id}, scene_id={scene.scene_id} "
                    f"({scene.start_sec:.1f}s-{scene.end_sec:.1f}s, quality={scene.quality_score})"
                )
                items.append((label, kf_path))

    if len(items) <= max_images:
        return items

    # Evenly sample across the day to preserve chronological coverage
    step = len(items) / max_images
    return [items[int(i * step)] for i in range(max_images)]


def build_director_instructions(cfg: DirectorConfig) -> str:
    """Return the system/editor instructions for the multimodal Vision Director."""
    word_budget = int(cfg.target_duration_sec * 2.4)
    density_guidance = {
        "sparse": (
            "Leave 55-70% of shots SILENT (narration_text: null) as pure cinematic B-roll "
            "so music and ambient audio lead. Speak only at major location changes or key story beats."
        ),
        "balanced": (
            "Do NOT narrate every single shot. Intentionally leave 35-50% of shots SILENT "
            "(narration_text: null) as visual B-roll breathers so music and ambient sound can swell. "
            "Speak mainly when introducing a new place, sharing a note from notes_txt, or highlighting "
            "a standout visual—avoid narrating obvious filler shots."
        ),
        "full": "Populate concise narration_text for most shots to maintain continuous storytelling.",
    }[cfg.narration_density]

    return (
        "You are an expert travel vlog editor and storyteller.\n"
        f"Create a cohesive {cfg.target_format.upper()} storyboard in {cfg.language} "
        f"targeting ~{cfg.target_duration_sec} seconds (~{word_budget} spoken words max).\n\n"
        "STRICT GROUNDING RULES:\n"
        "1. Only use clip_id values that exist in the provided clips list.\n"
        "2. Keep start_sec and end_sec strictly within [0, clip.duration_sec] and pick the "
        "strongest, sharpest moments (avoid shaky/low-quality scenes when better ones exist).\n"
        "3. Preserve chronological progression through the day's stops.\n"
        "4. LOCATION DISAMBIGUATION: GPS records where the camera stood, not always what it "
        "filmed. Compare the actual keyframe images against each stop's `nearby_candidates` "
        "(and city/country). If the image clearly shows a hotel, landmark, or waterfront from "
        "`nearby_candidates`, use that candidate's name as `location_label` instead of an "
        "unrelated nearby shop. If nothing specific matches, use the broader neighborhood/city.\n"
        "5. If `notes_txt` is provided, treat it as highest-priority ground truth.\n"
        "6. NARRATION PACING: Write natural, vivid, first-person spoken narration that matches "
        "what is visibly happening on screen—never invent sights not visible in the keyframes or "
        f"mentioned in `notes_txt`. {density_guidance} Combine all non-null shot narration lines "
        "into `full_narration_script`.\n"
        "7. Choose `music_mood` from ['chill', 'upbeat', 'cinematic', 'lofi', 'ambient'] to match "
        "the visual atmosphere and pacing of the footage (e.g., 'lofi'/'chill' for evening walks, "
        "'upbeat' for busy street markets, 'cinematic' for scenic landmarks).\n"
        "8. Populate `youtube` with a compelling title, SEO tags, timestamped chapters, and a "
        "description that includes the Google Maps URLs for the stops featured in the video.\n"
    )


def validate_and_sanitize_storyboard(
    storyboard: Storyboard,
    ingest: IngestManifest,
    cfg: DirectorConfig,
) -> Storyboard:
    """Deterministically enforce valid clip_ids, clamped timestamps, and sequential shot_index."""
    clips_by_id = {c.clip_id: c for c in ingest.clips}
    valid_shots: list[StoryboardShot] = []

    for shot in storyboard.shots:
        clip = clips_by_id.get(shot.clip_id)
        if clip is None or clip.duration_sec <= 0.0:
            continue

        start = max(0.0, min(shot.start_sec, clip.duration_sec))
        end = max(start, min(shot.end_sec, clip.duration_sec))
        if end - start < MIN_SHOT_DURATION_SEC:
            # Expand slightly if the clip itself is long enough, else skip degenerate shot
            if clip.duration_sec >= MIN_SHOT_DURATION_SEC:
                start = max(0.0, min(start, clip.duration_sec - MIN_SHOT_DURATION_SEC))
                end = min(clip.duration_sec, start + MIN_SHOT_DURATION_SEC)
            else:
                continue

        valid_shots.append(
            shot.model_copy(
                update={
                    "shot_index": len(valid_shots),
                    "start_sec": round(start, 3),
                    "end_sec": round(end, 3),
                }
            )
        )

    if not valid_shots:
        raise ValueError(
            "Director LLM returned zero valid shots matching clips in 01_ingest.json."
        )

    return storyboard.model_copy(
        update={
            "day_id": ingest.day_id,
            "target_format": cfg.target_format,
            "shots": valid_shots,
        }
    )


def generate_storyboard_gemini(
    ingest: IngestManifest,
    locations: LocationManifest,
    work_dir: Path,
    cfg: DirectorConfig,
    api_key: str,
    client: Any | None = None,
) -> Storyboard:
    """Call Gemini multimodal API with structured Storyboard output."""
    from google import genai
    from google.genai import types

    genai_client = client or genai.Client(api_key=api_key)
    payload = build_director_context_payload(ingest, locations, cfg)
    keyframes = collect_keyframe_attachments(ingest, work_dir, target_format=cfg.target_format)

    contents: list[Any] = [
        build_director_instructions(cfg),
        "PROJECT CONTEXT JSON:\n" + json.dumps(payload, indent=2, ensure_ascii=False),
    ]
    for label, kf_path in keyframes:
        contents.append(label)
        contents.append(
            types.Part.from_bytes(data=kf_path.read_bytes(), mime_type="image/jpeg")
        )

    response = genai_client.models.generate_content(
        model=cfg.model,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Storyboard,
            temperature=0.4,
        ),
    )

    if getattr(response, "parsed", None) is not None and isinstance(response.parsed, Storyboard):
        raw_storyboard = response.parsed
    else:
        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise RuntimeError("Gemini returned an empty response for storyboard generation.")
        raw_storyboard = Storyboard.model_validate_json(raw_text)

    return validate_and_sanitize_storyboard(raw_storyboard, ingest, cfg)


class DirectorStage(PipelineStage):
    name = "director"
    description = "Generate JSON storyboard, narration script, and YouTube SEO via Vision LLM"

    def artifact_path(self, paths: WorkspacePaths) -> Path:
        return paths.storyboard_json

    def run(self, ctx: StageContext) -> Path:
        ctx.paths.ensure_dirs()
        ingest = read_artifact(ctx.paths.ingest_json, IngestManifest)
        locations = read_artifact(ctx.paths.locations_json, LocationManifest)

        if not ingest.clips:
            raise ValueError("Cannot direct storyboard: 01_ingest.json contains no clips.")

        if ctx.config.director.provider != "gemini":
            raise NotImplementedError(
                f"Director provider '{ctx.config.director.provider}' is not implemented yet. "
                "Set director.provider: gemini."
            )

        api_key = ctx.secrets.gemini_api_key
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add it to .env before running Stage 3 (director)."
            )

        storyboard = generate_storyboard_gemini(
            ingest=ingest,
            locations=locations,
            work_dir=ctx.paths.work_dir,
            cfg=ctx.config.director,
            api_key=api_key,
        )
        return write_artifact(ctx.paths.storyboard_json, storyboard)
