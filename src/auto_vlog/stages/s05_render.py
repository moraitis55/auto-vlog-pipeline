"""Stage 5: Deterministic FFmpeg render (trims, sidechain audio ducking, overlays, captions)."""

from __future__ import annotations

from pathlib import Path

from auto_vlog.stages.base import PipelineStage, StageContext, WorkspacePaths


class RenderStage(PipelineStage):
    name = "render"
    description = "Assemble final video via deterministic FFmpeg filtergraph"

    def artifact_path(self, paths: WorkspacePaths) -> Path:
        return paths.render_json

    def run(self, ctx: StageContext) -> Path:
        raise NotImplementedError(
            "RenderStage is scaffolded but not yet implemented. "
            "Next: build deterministic FFmpeg filtergraph with hardware encoder abstraction."
        )
