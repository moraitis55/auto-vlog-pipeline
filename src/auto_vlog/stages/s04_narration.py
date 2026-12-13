"""Stage 4: Local CPU voiceover (Kokoro 82M) + word-level captions (faster-whisper)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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


def synthesize_kokoro_wav(
    script: str,
    out_wav: Path,
    voice: str = "am_michael",
    speed: float = 1.0,
) -> float:
    """Synthesize script to a 24kHz mono WAV using Kokoro 82M on CPU; return duration_sec."""
    import numpy as np
    import soundfile as sf
    from kokoro import KPipeline

    text = script.strip()
    if not text:
        raise ValueError("Cannot synthesize empty narration script.")

    pipeline = KPipeline(lang_code=lang_code_for_voice(voice))
    pause = np.zeros(int(KOKORO_SAMPLE_RATE * CHUNK_PAUSE_SEC), dtype=np.float32)

    chunks: list[np.ndarray] = []
    for _graphemes, _phonemes, audio in pipeline(text, voice=voice, speed=speed):
        if audio is None:
            continue
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            chunks.append(arr)
            chunks.append(pause)

    if not chunks:
        raise RuntimeError("Kokoro produced no audio chunks for the narration script.")

    # Trim trailing silence pad
    full_audio = np.concatenate(chunks[:-1])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), full_audio, KOKORO_SAMPLE_RATE)
    return round(float(full_audio.size) / KOKORO_SAMPLE_RATE, 3)


def _load_wav_16k_mono(wav_path: Path) -> object:
    """Read a WAV file with soundfile and resample to 16 kHz float32 mono for Whisper."""
    import numpy as np
    import soundfile as sf

    audio, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate == 16_000 or audio.size == 0:
        return audio
    target_len = max(1, round(audio.size * 16_000 / sample_rate))
    src_x = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(dst_x, src_x, audio).astype(np.float32)


def transcribe_word_timestamps(
    wav_path: Path,
    whisper_model: str = "base",
    language: str = "en",
) -> list[CaptionWord]:
    """Align narration WAV to word-level timestamps using faster-whisper on CPU."""
    from faster_whisper import WhisperModel

    model = WhisperModel(whisper_model, device="cpu", compute_type="int8")
    audio_16k = _load_wav_16k_mono(wav_path)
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
    synthesize_fn: Callable[[str, Path, str, float], float] = synthesize_kokoro_wav,
    transcribe_fn: Callable[[Path, str, str], list[CaptionWord]] = transcribe_word_timestamps,
) -> NarrationAsset:
    """Synthesize narration WAV and generate synced .srt/.ass captions."""
    paths.ensure_dirs()
    wav_path = paths.audio_dir / "narration.wav"
    srt_path = paths.audio_dir / "captions.srt"
    ass_path = paths.audio_dir / "captions.ass"

    duration_sec = synthesize_fn(storyboard.full_narration_script, wav_path, cfg.voice, cfg.speed)
    words = transcribe_fn(wav_path, cfg.whisper_model, language)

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
