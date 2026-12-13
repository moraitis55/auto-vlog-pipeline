"""Tests for Stage 4 narration: caption grouping, SRT/ASS formatting, and mocked pipeline run."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from auto_vlog.config import NarrationConfig
from auto_vlog.schemas import Storyboard, StoryboardShot, YouTubeMetadata
from auto_vlog.stages.base import WorkspacePaths
from auto_vlog.stages.s04_narration import (
    KOKORO_SAMPLE_RATE,
    CaptionWord,
    group_caption_words,
    lang_code_for_voice,
    render_ass,
    render_srt,
    run_narration,
)


def _sample_words() -> list[CaptionWord]:
    return [
        CaptionWord("Walking", 0.0, 0.4),
        CaptionWord("along", 0.42, 0.7),
        CaptionWord("Stenpiren", 0.72, 1.25),
        CaptionWord("today.", 1.28, 1.65),
        CaptionWord("Look", 2.3, 2.55),
        CaptionWord("at", 2.56, 2.7),
        CaptionWord("that", 2.72, 2.95),
        CaptionWord("view!", 2.98, 3.4),
    ]


def test_lang_code_for_voice() -> None:
    assert lang_code_for_voice("am_michael") == "a"
    assert lang_code_for_voice("bm_george") == "b"
    assert lang_code_for_voice("unknown") == "a"


def test_group_caption_words_breaks_on_sentence_and_limit() -> None:
    lines = group_caption_words(_sample_words(), max_words_per_line=4)
    assert len(lines) == 2
    assert lines[0].text == "Walking along Stenpiren today."
    assert lines[1].text == "Look at that view!"

    short_lines = group_caption_words(_sample_words(), max_words_per_line=2)
    assert len(short_lines) == 4


def test_render_srt_and_ass() -> None:
    lines = group_caption_words(_sample_words(), max_words_per_line=4)
    srt = render_srt(lines)
    assert "00:00:00,000 --> 00:00:01,650" in srt
    assert "Walking along Stenpiren today." in srt
    assert "00:00:02,300 --> 00:00:03,400" in srt

    ass_shorts = render_ass(lines, target_format="shorts")
    assert "PlayResX: 1080" in ass_shorts
    assert "PlayResY: 1920" in ass_shorts
    assert r"{\kf40}Walking" in ass_shorts

    ass_vlog = render_ass(lines, target_format="vlog")
    assert "PlayResX: 1920" in ass_vlog
    assert "PlayResY: 1080" in ass_vlog


def test_run_narration_writes_artifacts_with_mocks(tmp_path: Path) -> None:
    input_dir = tmp_path / "stenpire-walk"
    work_dir = tmp_path / "work"
    input_dir.mkdir()
    paths = WorkspacePaths(input_dir=input_dir, work_dir=work_dir)

    storyboard = Storyboard(
        day_id="stenpire-walk",
        target_format="shorts",
        full_narration_script="Walking along Stenpiren today. Look at that view!",
        shots=[StoryboardShot(shot_index=0, clip_id="c1", start_sec=0.0, end_sec=4.0)],
        youtube=YouTubeMetadata(title="Stenpiren Walk", description="Gothenburg"),
    )

    def _fake_synth(script: str, out_wav: Path, voice: str, speed: float) -> float:
        assert voice == "am_michael"
        assert speed == 1.0
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(b"RIFF....WAVE")
        return 3.45

    def _fake_transcribe(wav_path: Path, model: str, language: str) -> list[CaptionWord]:
        assert wav_path.exists()
        assert model == "base"
        assert language == "en"
        return _sample_words()

    asset = run_narration(
        storyboard=storyboard,
        paths=paths,
        cfg=NarrationConfig(),
        synthesize_fn=_fake_synth,
        transcribe_fn=_fake_transcribe,
    )

    assert asset.day_id == "stenpire-walk"
    assert asset.duration_sec == 3.45
    assert asset.audio_path == "audio/narration.wav"
    assert asset.srt_path == "audio/captions.srt"
    assert asset.ass_path == "audio/captions.ass"
    assert (work_dir / asset.audio_path).exists()
    assert (work_dir / asset.srt_path).exists()
    assert (work_dir / asset.ass_path).exists()


def test_run_narration_per_shot_synced_offsets_audio_and_captions(tmp_path: Path) -> None:
    input_dir = tmp_path / "stenpire-walk"
    work_dir = tmp_path / "work"
    input_dir.mkdir()
    paths = WorkspacePaths(input_dir=input_dir, work_dir=work_dir)

    storyboard = Storyboard(
        day_id="stenpire-walk",
        target_format="shorts",
        full_narration_script="Hotel Riverton. Clarion Hotel Draken.",
        shots=[
            StoryboardShot(
                shot_index=0,
                clip_id="c1",
                start_sec=0.0,
                end_sec=6.0,
                narration_text="Hotel Riverton.",
            ),
            StoryboardShot(
                shot_index=1,
                clip_id="c2",
                start_sec=0.0,
                end_sec=5.0,
                narration_text="Clarion Hotel Draken.",
            ),
        ],
        youtube=YouTubeMetadata(title="Stenpiren Walk", description="Gothenburg"),
    )

    def _fake_shot_synth(text: str) -> np.ndarray:
        # 1.5s tone per shot at 24kHz
        return np.full(int(1.5 * KOKORO_SAMPLE_RATE), 0.25, dtype=np.float32)

    def _fake_shot_transcribe(arr: np.ndarray) -> list[CaptionWord]:
        return [CaptionWord("Shot", 0.0, 0.5), CaptionWord("line.", 0.5, 1.2)]

    asset = run_narration(
        storyboard=storyboard,
        paths=paths,
        cfg=NarrationConfig(),
        synthesize_shot_fn=_fake_shot_synth,
        transcribe_shot_fn=_fake_shot_transcribe,
    )

    # Full timeline canvas spans both shots (6.0 + 5.0 = 11.0s)
    assert asset.duration_sec == 11.0
    srt_text = (work_dir / asset.srt_path).read_text(encoding="utf-8")
    # Shot 0 starts around 0.20s, Shot 1 starts around 6.20s (synced to second scene!)
    assert "00:00:00,200 --> 00:00:01,400" in srt_text
    assert "00:00:06,200 --> 00:00:07,400" in srt_text

