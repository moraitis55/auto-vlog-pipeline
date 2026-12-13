"""Stage 4: Local CPU voiceover (Kokoro 82M) + word-level captions (faster-whisper).

Supports per-shot synced narration when StoryboardShot.narration_text is populated,
placing each shot's voiceover and word-level captions onto the exact timeline offset
where that scene plays (with graceful fallback to full_narration_script).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from auto_vlog.config import NarrationConfig
from auto_vlog.schemas import NarrationAsset, Storyboard
from auto_vlog.stages.base import (
    PipelineStage,
    StageContext,
    WorkspacePaths,
    read_artifact,
    write_artifact,
)

KOKORO_SAMPLE_RATE = 24_000
CHUNK_PAUSE_SEC = 0.15
SHOT_LEAD_IN_SEC = 0.20
MIN_INTER_SHOT_GAP_SEC = 0.25


@dataclass(frozen=True)
class CaptionWord:
    text: str
    start_sec: float
    end_sec: float


@dataclass(frozen=True)
class CaptionLine:
    words: list[CaptionWord]

    @property
    def start_sec(self) -> float:
        return self.words[0].start_sec

    @property
    def end_sec(self) -> float:
        return self.words[-1].end_sec

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def lang_code_for_voice(voice: str) -> str:
    """Infer Kokoro lang_code from voice prefix ('a' American EN, 'b' British EN)."""
    if voice and voice[0].lower() in {"a", "b", "e", "f", "h", "i", "j", "p", "z"}:
        return voice[0].lower()
    return "a"


def _synthesize_with_pipeline(
    pipeline: Any,
    text: str,
    voice: str,
    speed: float,
) -> np.ndarray:
    pause = np.zeros(int(KOKORO_SAMPLE_RATE * CHUNK_PAUSE_SEC), dtype=np.float32)
    chunks: list[np.ndarray] = []
    for _graphemes, _phonemes, audio in pipeline(text.strip(), voice=voice, speed=speed):
        if audio is None:
            continue
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            chunks.append(arr)
            chunks.append(pause)
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks[:-1])


def synthesize_kokoro_wav(
    script: str,
    out_wav: Path,
    voice: str = "am_michael",
    speed: float = 1.0,
) -> float:
    """Synthesize script to a 24kHz mono WAV using Kokoro 82M on CPU; return duration_sec."""
    import soundfile as sf
    from kokoro import KPipeline

    text = script.strip()
    if not text:
        raise ValueError("Cannot synthesize empty narration script.")

    pipeline = KPipeline(lang_code=lang_code_for_voice(voice), repo_id="hexgrad/Kokoro-82M")
    full_audio = _synthesize_with_pipeline(pipeline, text, voice=voice, speed=speed)
    if full_audio.size == 0:
        raise RuntimeError("Kokoro produced no audio chunks for the narration script.")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), full_audio, KOKORO_SAMPLE_RATE)
    return round(float(full_audio.size) / KOKORO_SAMPLE_RATE, 3)


def _resample_to_16k_mono(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate == 16_000 or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    target_len = max(1, round(audio.size * 16_000 / sample_rate))
    src_x = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(dst_x, src_x, audio).astype(np.float32)


def _load_wav_16k_mono(wav_path: Path) -> np.ndarray:
    """Read a WAV file with soundfile and resample to 16 kHz float32 mono for Whisper."""
    import soundfile as sf

    audio, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
    return _resample_to_16k_mono(np.asarray(audio, dtype=np.float32), int(sample_rate))


def _transcribe_array_with_model(
    model: Any,
    audio_16k: np.ndarray,
    language: str,
) -> list[CaptionWord]:
    if audio_16k.size == 0:
        return []
    segments, _info = model.transcribe(
        audio_16k,
        language=language,
        word_timestamps=True,
        vad_filter=False,
    )
    words: list[CaptionWord] = []
    for seg in segments:
        for w in seg.words or []:
            token = (w.word or "").strip()
            if not token:
                continue
            start = max(0.0, float(w.start))
            end = max(start + 0.04, float(w.end))
            words.append(CaptionWord(text=token, start_sec=round(start, 3), end_sec=round(end, 3)))
    return words


def transcribe_word_timestamps(
    wav_path: Path,
    whisper_model: str = "base",
    language: str = "en",
) -> list[CaptionWord]:
    """Align narration WAV to word-level timestamps using faster-whisper on CPU."""
    from faster_whisper import WhisperModel

    model = WhisperModel(whisper_model, device="cpu", compute_type="int8")
    return _transcribe_array_with_model(model, _load_wav_16k_mono(wav_path), language=language)


def assemble_synced_audio_canvas(
    placements: list[tuple[float, np.ndarray]],
    total_video_dur: float,
    sample_rate: int = KOKORO_SAMPLE_RATE,
) -> tuple[np.ndarray, float]:
    """Place (start_sec, audio_array) clips onto a single silent timeline canvas."""
    max_end = max(
        [total_video_dur]
        + [start + (arr.size / sample_rate) for start, arr in placements if arr.size > 0]
    )
    total_samples = max(1, math.ceil(max_end * sample_rate))
    canvas = np.zeros(total_samples, dtype=np.float32)

    for start_sec, arr in placements:
        if arr.size == 0:
            continue
        idx = max(0, round(start_sec * sample_rate))
        end_idx = idx + arr.size
        if end_idx > canvas.size:
            canvas = np.pad(canvas, (0, end_idx - canvas.size))
        canvas[idx:end_idx] += arr

    peak = float(np.max(np.abs(canvas))) if canvas.size else 0.0
    if peak > 1.0:
        canvas = canvas / peak
    return canvas, round(float(canvas.size) / sample_rate, 3)


def _run_per_shot_synced(
    storyboard: Storyboard,
    wav_path: Path,
    cfg: NarrationConfig,
    language: str,
    synthesize_shot_fn: Callable[[str], np.ndarray] | None = None,
    transcribe_shot_fn: Callable[[np.ndarray], list[CaptionWord]] | None = None,
) -> tuple[float, list[CaptionWord]]:
    """Synthesize each shot's narration_text and align it to that shot's exact timeline start."""
    import soundfile as sf

    if synthesize_shot_fn is None:
        from kokoro import KPipeline

        pipeline = KPipeline(lang_code=lang_code_for_voice(cfg.voice), repo_id="hexgrad/Kokoro-82M")

        def _synth(text: str) -> np.ndarray:
            return _synthesize_with_pipeline(pipeline, text, voice=cfg.voice, speed=cfg.speed)

        synthesize_shot_fn = _synth

    if transcribe_shot_fn is None:
        from faster_whisper import WhisperModel

        whisper = WhisperModel(cfg.whisper_model, device="cpu", compute_type="int8")

        def _trans(arr_24k: np.ndarray) -> list[CaptionWord]:
            return _transcribe_array_with_model(
                whisper,
                _resample_to_16k_mono(arr_24k, KOKORO_SAMPLE_RATE),
                language=language,
            )

        transcribe_shot_fn = _trans

    placements: list[tuple[float, np.ndarray]] = []
    all_words: list[CaptionWord] = []
    shot_cursor = 0.0
    prev_audio_end = -MIN_INTER_SHOT_GAP_SEC

    for shot in storyboard.shots:
        shot_dur = max(0.05, shot.end_sec - shot.start_sec)
        text = (shot.narration_text or "").strip()

        if text:
            arr = synthesize_shot_fn(text)
            if arr.size > 0:
                lead = min(SHOT_LEAD_IN_SEC, shot_dur * 0.15)
                place_start = max(shot_cursor + lead, prev_audio_end + MIN_INTER_SHOT_GAP_SEC)
                placements.append((place_start, arr))

                for w in transcribe_shot_fn(arr):
                    all_words.append(
                        CaptionWord(
                            text=w.text,
                            start_sec=round(place_start + w.start_sec, 3),
                            end_sec=round(place_start + w.end_sec, 3),
                        )
                    )
                prev_audio_end = place_start + (arr.size / KOKORO_SAMPLE_RATE)

        shot_cursor += shot_dur

    canvas, duration_sec = assemble_synced_audio_canvas(placements, total_video_dur=shot_cursor)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), canvas, KOKORO_SAMPLE_RATE)
    return duration_sec, all_words


def group_caption_words(
    words: list[CaptionWord],
    *,
    max_words_per_line: int = 4,
    max_gap_sec: float = 0.45,
) -> list[CaptionLine]:
    """Group word timestamps into readable subtitle lines breaking on pauses/punctuation."""
    if not words:
        return []

    lines: list[CaptionLine] = []
    current: list[CaptionWord] = []

    for word in words:
        if current:
            gap = word.start_sec - current[-1].end_sec
            prev_ends_sentence = current[-1].text.endswith((".", "!", "?", ";"))
            if len(current) >= max_words_per_line or gap > max_gap_sec or prev_ends_sentence:
                lines.append(CaptionLine(words=current))
                current = []
        current.append(word)

    if current:
        lines.append(CaptionLine(words=current))
    return lines


def _format_srt_time(seconds: float) -> str:
    ms_total = max(0, round(seconds * 1000))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _format_ass_time(seconds: float) -> str:
    cs_total = max(0, round(seconds * 100))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", r"\{").replace("}", r"\}")


def render_srt(lines: list[CaptionLine]) -> str:
    """Format grouped caption lines as standard SubRip (.srt)."""
    blocks: list[str] = []
    for idx, line in enumerate(lines, start=1):
        blocks.append(
            f"{idx}\n"
            f"{_format_srt_time(line.start_sec)} --> {_format_srt_time(line.end_sec)}\n"
            f"{line.text}\n"
        )
    return "\n".join(blocks)


def render_ass(
    lines: list[CaptionLine],
    *,
    target_format: Literal["shorts", "vlog"] = "shorts",
) -> str:
    """Format grouped caption lines as styled ASS with word-by-word karaoke highlight."""
    if target_format == "shorts":
        play_x, play_y, font_size, margin_v = 1080, 1920, 68, 340
    else:
        play_x, play_y, font_size, margin_v = 1920, 1080, 56, 90

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {play_x}\n"
        f"PlayResY: {play_y}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Arial,{font_size},&H0000E5FF,&H00FFFFFF,&H00101010,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,4,2,2,60,60,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    for line in lines:
        karaoke_parts: list[str] = []
        cursor = line.start_sec
        for word in line.words:
            gap_cs = max(0, round((word.start_sec - cursor) * 100))
            if gap_cs > 0:
                karaoke_parts.append(f"{{\\k{gap_cs}}}")
            dur_cs = max(1, round((word.end_sec - word.start_sec) * 100))
            karaoke_parts.append(f"{{\\kf{dur_cs}}}{_escape_ass(word.text)}")
            cursor = word.end_sec

        body = " ".join(karaoke_parts)
        events.append(
            f"Dialogue: 0,{_format_ass_time(line.start_sec)},{_format_ass_time(line.end_sec)},"
            f"Default,,0,0,0,,{body}"
        )

    return header + "\n".join(events) + ("\n" if events else "")


def run_narration(
    storyboard: Storyboard,
    paths: WorkspacePaths,
    cfg: NarrationConfig,
    *,
    language: str = "en",
    synthesize_fn: Callable[[str, Path, str, float], float] | None = None,
    transcribe_fn: Callable[[Path, str, str], list[CaptionWord]] | None = None,
    synthesize_shot_fn: Callable[[str], np.ndarray] | None = None,
    transcribe_shot_fn: Callable[[np.ndarray], list[CaptionWord]] | None = None,
) -> NarrationAsset:
    """Synthesize narration WAV (per-shot synced when available) and generate .srt/.ass captions."""
    paths.ensure_dirs()
    wav_path = paths.audio_dir / "narration.wav"
    srt_path = paths.audio_dir / "captions.srt"
    ass_path = paths.audio_dir / "captions.ass"

    has_shot_narration = any((s.narration_text or "").strip() for s in storyboard.shots)
    use_per_shot = has_shot_narration and synthesize_fn is None and transcribe_fn is None

    if use_per_shot:
        duration_sec, words = _run_per_shot_synced(
            storyboard=storyboard,
            wav_path=wav_path,
            cfg=cfg,
            language=language,
            synthesize_shot_fn=synthesize_shot_fn,
            transcribe_shot_fn=transcribe_shot_fn,
        )
    else:
        synth = synthesize_fn or synthesize_kokoro_wav
        trans = transcribe_fn or transcribe_word_timestamps
        duration_sec = synth(storyboard.full_narration_script, wav_path, cfg.voice, cfg.speed)
        words = trans(wav_path, cfg.whisper_model, language)

    max_words = 4 if storyboard.target_format == "shorts" else 8
    lines = group_caption_words(words, max_words_per_line=max_words)

    srt_path.write_text(render_srt(lines), encoding="utf-8")
    ass_path.write_text(render_ass(lines, target_format=storyboard.target_format), encoding="utf-8")

    return NarrationAsset(
        day_id=storyboard.day_id,
        voice=cfg.voice,
        audio_path=str(wav_path.relative_to(paths.work_dir)),
        duration_sec=duration_sec,
        srt_path=str(srt_path.relative_to(paths.work_dir)),
        ass_path=str(ass_path.relative_to(paths.work_dir)),
    )


class NarrationStage(PipelineStage):
    name = "narration"
    description = "Synthesize English voiceover (Kokoro 82M) and word-level captions (faster-whisper)"

    def artifact_path(self, paths: WorkspacePaths) -> Path:
        return paths.narration_json

    def run(self, ctx: StageContext) -> Path:
        ctx.paths.ensure_dirs()
        storyboard = read_artifact(ctx.paths.storyboard_json, Storyboard)
        asset = run_narration(
            storyboard=storyboard,
            paths=ctx.paths,
            cfg=ctx.config.narration,
            language=ctx.config.director.language,
        )
        return write_artifact(ctx.paths.narration_json, asset)
