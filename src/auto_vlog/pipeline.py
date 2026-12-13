"""Pipeline orchestrator with disk-cached stage execution."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from auto_vlog.stages import ALL_STAGES, PipelineStage, StageContext

STAGE_ORDER: list[str] = [stage_cls.name for stage_cls in ALL_STAGES]
STAGE_REGISTRY: dict[str, type[PipelineStage]] = {
    stage_cls.name: stage_cls for stage_cls in ALL_STAGES
}


def resolve_stage_slice(
    from_stage: str | None = None,
    to_stage: str | None = None,
) -> list[PipelineStage]:
    """Return instantiated stages between from_stage and to_stage (inclusive)."""
    start_idx = 0
    end_idx = len(STAGE_ORDER) - 1

    if from_stage is not None:
        if from_stage not in STAGE_REGISTRY:
            raise ValueError(f"Unknown stage '{from_stage}'. Valid: {', '.join(STAGE_ORDER)}")
        start_idx = STAGE_ORDER.index(from_stage)

    if to_stage is not None:
        if to_stage not in STAGE_REGISTRY:
            raise ValueError(f"Unknown stage '{to_stage}'. Valid: {', '.join(STAGE_ORDER)}")
        end_idx = STAGE_ORDER.index(to_stage)

    if start_idx > end_idx:
        raise ValueError(f"from_stage '{from_stage}' comes after to_stage '{to_stage}'.")

    return [STAGE_REGISTRY[name]() for name in STAGE_ORDER[start_idx : end_idx + 1]]


def run_pipeline(
    ctx: StageContext,
    *,
    from_stage: str | None = None,
    to_stage: str | None = None,
    on_status: Callable[[str, str, Path], None] | None = None,
) -> dict[str, Path]:
    """Execute selected stages in order, skipping cached artifacts unless ctx.force is True."""
    ctx.paths.ensure_dirs()
    stages = resolve_stage_slice(from_stage=from_stage, to_stage=to_stage)
    results: dict[str, Path] = {}

    for stage in stages:
        artifact = stage.artifact_path(ctx.paths)
        if artifact.exists() and not ctx.force:
            results[stage.name] = artifact
            if on_status:
                on_status(stage.name, "cached", artifact)
            continue

        if on_status:
            on_status(stage.name, "running", artifact)
        output_path = stage.run(ctx)
        results[stage.name] = output_path
        if on_status:
            on_status(stage.name, "done", output_path)

    return results
