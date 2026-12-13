"""Stage 3: Multimodal Vision LLM Director -> Storyboard JSON + YouTube SEO metadata."""

from __future__ import annotations

from pathlib import Path

from auto_vlog.stages.base import PipelineStage, StageContext, WorkspacePaths


class DirectorStage(PipelineStage):
    name = "director"
    description = "Generate JSON storyboard, narration script, and YouTube SEO via Vision LLM"

    def artifact_path(self, paths: WorkspacePaths) -> Path:
        return paths.storyboard_json

    def run(self, ctx: StageContext) -> Path:
        raise NotImplementedError(
            "DirectorStage is scaffolded but not yet implemented. "
            "Next: send keyframes + location stops + notes.txt to Gemini Flash for structured JSON."
        )
