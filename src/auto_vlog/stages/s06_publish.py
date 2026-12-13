"""Stage 6: Upload unlisted video to YouTube Data API v3 and send Telegram notification."""

from __future__ import annotations

from pathlib import Path

from auto_vlog.stages.base import PipelineStage, StageContext, WorkspacePaths


class PublishStage(PipelineStage):
    name = "publish"
    description = "Upload rendered video to YouTube (unlisted) and notify via Telegram"

    def artifact_path(self, paths: WorkspacePaths) -> Path:
        return paths.publish_json

    def run(self, ctx: StageContext) -> Path:
        raise NotImplementedError(
            "PublishStage is scaffolded but not yet implemented. "
            "Next: implement YouTube Data API v3 OAuth2 upload and Telegram notification."
        )
