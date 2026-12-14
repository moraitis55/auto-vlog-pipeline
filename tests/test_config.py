"""Tests for configuration loading and encoder resolution."""

from pathlib import Path

from auto_vlog.config import PipelineConfig, RenderConfig, load_config


def test_default_config_loads(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = load_config(None)
    assert isinstance(cfg, PipelineConfig)
    assert cfg.director.target_format == "shorts"
    assert cfg.narration.voice == "am_michael"
    assert cfg.publish.enabled is False


def test_yaml_config_override(tmp_path: Path) -> None:
    yaml_file = tmp_path / "custom.yaml"
    yaml_file.write_text(
        "director:\n  target_format: vlog\n  target_duration_sec: 180\nrender:\n  encoder: libx264\n",
        encoding="utf-8",
    )
    cfg = load_config(yaml_file)
    assert cfg.director.target_format == "vlog"
    assert cfg.director.target_duration_sec == 180
    assert cfg.render.resolved_encoder() == "libx264"


def test_explicit_encoder_respected() -> None:
    assert RenderConfig(encoder="h264_videotoolbox").resolved_encoder() == "h264_videotoolbox"
    assert RenderConfig(encoder="libx264").resolved_encoder() == "libx264"
    assert RenderConfig(encoder="auto").resolved_encoder() in {"h264_videotoolbox", "libx264"}
