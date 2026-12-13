"""Stage 2: 3-tier GPS fallback (EXIF -> GPX sync -> notes.txt), spatial clustering, Places API."""

from __future__ import annotations

from pathlib import Path

from auto_vlog.stages.base import PipelineStage, StageContext, WorkspacePaths


class GeofenceStage(PipelineStage):
    name = "geofence"
    description = "Resolve GPS (EXIF/GPX/notes.txt), cluster stops, enrich via Google Places API"

    def artifact_path(self, paths: WorkspacePaths) -> Path:
        return paths.locations_json

    def run(self, ctx: StageContext) -> Path:
        raise NotImplementedError(
            "GeofenceStage is scaffolded but not yet implemented. "
            "Next: implement 3-tier GPS fallback, haversine clustering, and Places lookup."
        )
