"""Base stage contract and workspace path abstraction (zero hardcoded paths)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from auto_vlog.config import PipelineConfig, SecretsSettings

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class WorkspacePaths:
    """All artifact locations for a single day's run, derived from input/work dirs."""

    input_dir: Path
    work_dir: Path

    @property
    def day_id(self) -> str:
        return self.input_dir.name

    @property
    def keyframes_dir(self) -> Path:
        return self.work_dir / "keyframes"

    @property
    def audio_dir(self) -> Path:
        return self.work_dir / "audio"

    @property
    def output_dir(self) -> Path:
        return self.work_dir / "output"

    @property
    def ingest_json(self) -> Path:
        return self.work_dir / "01_ingest.json"

    @property
    def locations_json(self) -> Path:
        return self.work_dir / "02_locations.json"

    @property
    def storyboard_json(self) -> Path:
        return self.work_dir / "03_storyboard.json"

    @property
    def narration_json(self) -> Path:
        return self.work_dir / "04_narration.json"

    @property
    def render_json(self) -> Path:
        return self.work_dir / "05_render.json"

    @property
    def publish_json(self) -> Path:
        return self.work_dir / "06_publish.json"

    def ensure_dirs(self) -> None:
        for directory in (self.work_dir, self.keyframes_dir, self.audio_dir, self.output_dir):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass
class StageContext:
    paths: WorkspacePaths
    config: PipelineConfig
    secrets: SecretsSettings
    force: bool = False


def write_artifact(path: Path, model: BaseModel) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def read_artifact(path: Path, model_cls: type[T]) -> T:
    if not path.exists():
        raise FileNotFoundError(f"Required upstream artifact not found: {path}")
    return model_cls.model_validate_json(path.read_text(encoding="utf-8"))


class PipelineStage(ABC):
    """Base class for every stage in the pipeline."""

    name: str
    description: str

    @abstractmethod
    def artifact_path(self, paths: WorkspacePaths) -> Path:
        """Primary JSON artifact produced by this stage."""

    @abstractmethod
    def run(self, ctx: StageContext) -> Path:
        """Execute the stage and write its output artifact."""
