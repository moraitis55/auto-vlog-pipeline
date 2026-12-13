"""Pipeline stages (01_ingest through 06_publish)."""

from auto_vlog.stages.base import PipelineStage, StageContext, WorkspacePaths
from auto_vlog.stages.s01_ingest import IngestStage
from auto_vlog.stages.s02_geofence import GeofenceStage
from auto_vlog.stages.s03_director import DirectorStage
from auto_vlog.stages.s04_narration import NarrationStage
from auto_vlog.stages.s05_render import RenderStage
from auto_vlog.stages.s06_publish import PublishStage

ALL_STAGES: list[type[PipelineStage]] = [
    IngestStage,
    GeofenceStage,
    DirectorStage,
    NarrationStage,
    RenderStage,
    PublishStage,
]

__all__ = [
    "ALL_STAGES",
    "DirectorStage",
    "GeofenceStage",
    "IngestStage",
    "NarrationStage",
    "PipelineStage",
    "PublishStage",
    "RenderStage",
    "StageContext",
    "WorkspacePaths",
]
