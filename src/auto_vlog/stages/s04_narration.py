"""Stage 4: Local CPU voiceover (Kokoro 82M) + word-level captions (faster-whisper)."""

from __future__ import annotations

from pathlib import Path

from auto_vlog.stages.base import PipelineStage, StageContext, WorkspacePaths


class NarrationStage(PipelineStage):
    name = "narration"
    description = "Synthesize English voiceover (Kokoro 82M) and word-level captions (faster-whisper)"

    def artifact_path(self, paths: WorkspacePaths) -> Path:
        return paths.narration_json

    def run(self, ctx: StageContext) -> Path:
        raise NotImplementedError(
            "NarrationStage is scaffolded but not yet implemented. "
            "Next: synthesize storyboard script with Kokoro 82M and align captions with faster-whisper."
        )
