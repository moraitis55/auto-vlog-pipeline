"""Local browser-based visual storyboard reviewer (`auto-vlog review`).

Zero external dependencies: uses Python's stdlib ThreadingHTTPServer with HTTP Range
support so each storyboard shot displays its keyframe thumbnail AND plays video inline,
allowing one-click B-roll muting, narration/trim editing, shot removal, and saving
straight back to 03_storyboard.json.
"""

from __future__ import annotations

import json
import mimetypes
import re
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from rich.console import Console

from auto_vlog.schemas import IngestManifest, Storyboard, StoryboardShot
from auto_vlog.stages.base import WorkspacePaths, read_artifact, write_artifact

_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


def build_review_state(paths: WorkspacePaths) -> dict[str, Any]:
    """Assemble JSON state for the review UI from 01_ingest.json and 03_storyboard.json."""
    ingest = read_artifact(paths.ingest_json, IngestManifest)
    storyboard = read_artifact(paths.storyboard_json, Storyboard)
    clips_by_id = {c.clip_id: c for c in ingest.clips}

    shots_meta: list[dict[str, Any]] = []
    for idx, shot in enumerate(storyboard.shots):
        clip = clips_by_id.get(shot.clip_id)
        poster_url: str | None = None
        if clip:
            for scene in clip.scenes:
                if scene.keyframe_paths:
                    poster_url = f"/work/{scene.keyframe_paths[0]}"
                    break

        rendered_shot = paths.work_dir / "shots" / f"shot_{idx:03d}.mp4"
        if rendered_shot.is_file():
            video_url = f"/work/shots/shot_{idx:03d}.mp4"
            is_pretrimmed = True
        elif clip:
            video_url = f"/input/{clip.relative_path}"
            is_pretrimmed = False
        else:
            video_url = None
            is_pretrimmed = False

        shots_meta.append(
            {
                "shot": shot.model_dump(),
                "clip_duration_sec": clip.duration_sec if clip else shot.end_sec,
                "filename": clip.filename if clip else shot.clip_id,
                "poster_url": poster_url,
                "video_url": video_url,
                "is_pretrimmed": is_pretrimmed,
            }
        )

    return {
        "day_id": storyboard.day_id,
        "target_format": storyboard.target_format,
        "music_mood": storyboard.music_mood,
        "youtube": storyboard.youtube.model_dump(),
        "shots": shots_meta,
    }


def apply_review_save(paths: WorkspacePaths, payload: dict[str, Any]) -> Storyboard:
    """Validate edited payload from the review UI and persist to 03_storyboard.json."""
    existing = read_artifact(paths.storyboard_json, Storyboard)
    raw_shots = payload.get("shots") or []

    updated_shots: list[StoryboardShot] = []
    for raw in raw_shots:
        if raw.get("_deleted"):
            continue
        narration = (raw.get("narration_text") or "").strip() or None
        location = (raw.get("location_label") or "").strip() or None
        updated_shots.append(
            StoryboardShot(
                shot_index=len(updated_shots),
                clip_id=str(raw["clip_id"]),
                start_sec=round(float(raw["start_sec"]), 3),
                end_sec=round(float(raw["end_sec"]), 3),
                stop_id=raw.get("stop_id"),
                location_label=location,
                narration_text=narration,
                visual_rationale=raw.get("visual_rationale"),
            )
        )

    if not updated_shots:
        raise ValueError("Cannot save storyboard with zero active shots.")

    spoken_lines = [s.narration_text for s in updated_shots if s.narration_text]
    full_script = " ".join(spoken_lines) if spoken_lines else existing.full_narration_script

    yt_raw = payload.get("youtube") or existing.youtube.model_dump()
    updated = existing.model_copy(
        update={
            "music_mood": payload.get("music_mood", existing.music_mood),
            "full_narration_script": full_script,
            "shots": updated_shots,
            "youtube": existing.youtube.model_validate(yt_raw),
        }
    )
    write_artifact(paths.storyboard_json, updated)
    return updated


def _safe_resolve(root: Path, rel_path: str) -> Path | None:
    root_resolved = root.resolve()
    candidate = (root_resolved / unquote(rel_path)).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


_REVIEW_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Auto-Vlog Storyboard Reviewer</title>
<style>
  :root { color-scheme: dark; --bg:#0f1115; --card:#171a21; --border:#272c38; --text:#e8ecf3; --muted:#95a0b5; --accent:#4ea1ff; --ok:#38d39f; --warn:#f5a623; --danger:#ff5f6d; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { position:sticky; top:0; z-index:10; background:rgba(15,17,21,.94); backdrop-filter:blur(8px); border-bottom:1px solid var(--border); padding:14px 24px; display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap; }
  h1 { margin:0; font-size:18px; }
  .stats { color:var(--muted); font-size:13px; }
  .actions { display:flex; gap:10px; align-items:center; }
  button { cursor:pointer; border:1px solid var(--border); background:#202531; color:var(--text); border-radius:8px; padding:8px 14px; font-size:13px; font-weight:600; }
  button:hover { border-color:var(--accent); }
  button.primary { background:var(--accent); color:#08111e; border-color:var(--accent); }
  button.broll-active { background:rgba(245,166,35,.18); border-color:var(--warn); color:var(--warn); }
  button.danger { color:var(--danger); }
  main { max-width:1180px; margin:20px auto 60px; padding:0 20px; display:grid; gap:18px; }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .meta-grid { display:grid; grid-template-columns:1fr 180px; gap:12px; }
  label { display:block; font-size:12px; color:var(--muted); margin-bottom:4px; }
  input, textarea, select { width:100%; background:#0e1015; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 10px; font:inherit; font-size:14px; }
  textarea { resize:vertical; min-height:66px; }
  .shot-card { display:grid; grid-template-columns:300px 1fr; gap:16px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; transition:opacity .15s; }
  .shot-card.deleted { opacity:.4; border-style:dashed; }
  .shot-card.broll { border-left:4px solid var(--warn); }
  .media-box video { width:100%; max-height:220px; border-radius:8px; background:#000; object-fit:contain; }
  .shot-head { display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px; flex-wrap:wrap; }
  .badge { font-size:12px; padding:3px 8px; border-radius:999px; background:#232836; color:var(--muted); }
  .badge.broll { background:rgba(245,166,35,.18); color:var(--warn); }
  .row { display:grid; grid-template-columns:1fr 100px 100px; gap:10px; margin-bottom:10px; }
  .toast { font-size:13px; color:var(--ok); font-weight:600; }
  .hint { font-size:12px; color:var(--muted); margin-top:6px; }
  @media (max-width: 780px) { .shot-card, .meta-grid, .row { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1 id="title">Auto-Vlog Storyboard Reviewer</h1>
    <div class="stats" id="stats">Loading...</div>
  </div>
  <div class="actions">
    <span class="toast" id="toast"></span>
    <button class="primary" id="saveBtn">💾 Save Storyboard</button>
  </div>
</header>

<main>
  <section class="panel">
    <div class="meta-grid">
      <div>
        <label>YouTube Title</label>
        <input id="ytTitle" />
      </div>
      <div>
        <label>Music Mood</label>
        <select id="musicMood">
          <option value="chill">chill</option>
          <option value="lofi">lofi</option>
          <option value="upbeat">upbeat</option>
          <option value="cinematic">cinematic</option>
          <option value="ambient">ambient</option>
        </select>
      </div>
    </div>
    <div style="margin-top:10px;">
      <label>YouTube Description</label>
      <textarea id="ytDesc"></textarea>
    </div>
  </section>

  <section id="shotsList" style="display:grid; gap:14px;"></section>
</main>

<script>
let STATE = null;

function fmtSec(s) { return Number(s || 0).toFixed(1) + "s"; }

function updateStats() {
  const active = STATE.shots.filter(x => !x.shot._deleted);
  const narrated = active.filter(x => (x.shot.narration_text || "").trim().length > 0).length;
  const broll = active.length - narrated;
  const totalDur = active.reduce((acc, x) => acc + Math.max(0, x.shot.end_sec - x.shot.start_sec), 0);
  document.getElementById("stats").textContent =
    `${STATE.day_id} (${STATE.target_format}) • ${active.length} shots (${fmtSec(totalDur)}) • ` +
    `${narrated} narrated / ${broll} silent B-roll`;
}

function renderShots() {
  const container = document.getElementById("shotsList");
  container.innerHTML = "";
  STATE.shots.forEach((item, i) => {
    const s = item.shot;
    const isBroll = !(s.narration_text || "").trim();
    const card = document.createElement("div");
    card.className = "shot-card" + (s._deleted ? " deleted" : "") + (isBroll ? " broll" : "");

    const src = item.video_url
      ? (item.is_pretrimmed ? item.video_url : `${item.video_url}#t=${s.start_sec},${s.end_sec}`)
      : "";

    card.innerHTML = `
      <div class="media-box">
        ${src ? `<video controls preload="none" poster="${item.poster_url || ""}" src="${src}"></video>`
              : `<div class="hint">No video preview</div>`}
        <div class="hint">${item.filename} (clip ${fmtSec(item.clip_duration_sec)})</div>
      </div>
      <div>
        <div class="shot-head">
          <div>
            <span class="badge">Shot #${i + 1}</span>
            <span class="badge ${isBroll ? "broll" : ""}">${isBroll ? "🎵 Silent B-Roll" : "🎙️ Narrated"}</span>
          </div>
          <div class="actions">
            <button type="button" class="${isBroll ? "broll-active" : ""}" data-action="broll">
              ${isBroll ? "Silent B-Roll ✓" : "Make B-Roll (Silent)"}
            </button>
            <button type="button" class="danger" data-action="delete">
              ${s._deleted ? "Restore Shot" : "Remove Shot"}
            </button>
          </div>
        </div>
        <div class="row">
          <div>
            <label>Location Badge</label>
            <input data-field="location_label" value="${(s.location_label || "").replace(/"/g, "&quot;")}" />
          </div>
          <div>
            <label>Start (s)</label>
            <input type="number" step="0.1" min="0" max="${item.clip_duration_sec}" data-field="start_sec" value="${s.start_sec}" />
          </div>
          <div>
            <label>End (s)</label>
            <input type="number" step="0.1" min="0" max="${item.clip_duration_sec}" data-field="end_sec" value="${s.end_sec}" />
          </div>
        </div>
        <label>Narration Text (leave empty for silent B-roll)</label>
        <textarea data-field="narration_text" placeholder="Silent B-roll — music & ambient audio play here...">${s.narration_text || ""}</textarea>
        ${s.visual_rationale ? `<div class="hint">AI note: ${s.visual_rationale}</div>` : ""}
      </div>
    `;

    card.querySelector('[data-action="broll"]').onclick = () => {
      s.narration_text = "";
      renderShots();
      updateStats();
    };
    card.querySelector('[data-action="delete"]').onclick = () => {
      s._deleted = !s._deleted;
      renderShots();
      updateStats();
    };
    card.querySelectorAll("[data-field]").forEach(el => {
      el.oninput = () => {
        const f = el.dataset.field;
        s[f] = (f === "start_sec" || f === "end_sec") ? parseFloat(el.value || "0") : el.value;
        updateStats();
      };
    });

    container.appendChild(card);
  });
}

async function init() {
  const res = await fetch("/api/state");
  STATE = await res.json();
  document.getElementById("ytTitle").value = STATE.youtube.title || "";
  document.getElementById("ytDesc").value = STATE.youtube.description || "";
  document.getElementById("musicMood").value = STATE.music_mood || "chill";
  renderShots();
  updateStats();
}

document.getElementById("saveBtn").onclick = async () => {
  const toast = document.getElementById("toast");
  toast.textContent = "Saving...";
  const payload = {
    music_mood: document.getElementById("musicMood").value,
    youtube: {
      ...STATE.youtube,
      title: document.getElementById("ytTitle").value,
      description: document.getElementById("ytDesc").value,
    },
    shots: STATE.shots.map(x => x.shot),
  };
  const res = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    toast.textContent = "✅ Saved to 03_storyboard.json!";
    setTimeout(() => { toast.textContent = ""; }, 3500);
  } else {
    const err = await res.json();
    toast.textContent = "❌ " + (err.error || "Save failed");
  }
};

init();
</script>
</body>
</html>
"""


def _make_handler(paths: WorkspacePaths) -> type[BaseHTTPRequestHandler]:
    class ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _serve_file(self, file_path: Path) -> None:
            size = file_path.stat().st_size
            ctype, _ = mimetypes.guess_type(str(file_path))
            content_type = ctype or "application/octet-stream"

            range_hdr = self.headers.get("Range")
            try:
                if range_hdr and (m := _RANGE_RE.match(range_hdr.strip())):
                    start = int(m.group(1)) if m.group(1) else 0
                    end = int(m.group(2)) if m.group(2) else size - 1
                    end = min(end, size - 1)
                    if start > end or start >= size:
                        self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        return
                    length = end - start + 1
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    with file_path.open("rb") as f:
                        f.seek(start)
                        remaining = length
                        while remaining > 0:
                            chunk = f.read(min(65536, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                    return

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                with file_path.open("rb") as f:
                    while chunk := f.read(65536):
                        self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                # Browsers routinely close range requests mid-stream while scrubbing/probing video
                return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = _REVIEW_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/state":
                self._send_json(HTTPStatus.OK, build_review_state(paths))
                return

            if parsed.path.startswith("/work/"):
                fp = _safe_resolve(paths.work_dir, parsed.path.removeprefix("/work/"))
                if fp:
                    self._serve_file(fp)
                    return

            if parsed.path.startswith("/input/"):
                fp = _safe_resolve(paths.input_dir, parsed.path.removeprefix("/input/"))
                if fp:
                    self._serve_file(fp)
                    return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/save":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                apply_review_save(paths, payload)
                self._send_json(HTTPStatus.OK, {"ok": True})
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return ReviewHandler


def serve_review_ui(paths: WorkspacePaths, *, port: int = 8765, open_browser: bool = True) -> None:
    """Start local storyboard review server until Ctrl+C."""
    # Verify required artifacts exist upfront
    read_artifact(paths.ingest_json, IngestManifest)
    read_artifact(paths.storyboard_json, Storyboard)

    server = ThreadingHTTPServer(("127.0.0.1", port), _make_handler(paths))
    url = f"http://127.0.0.1:{server.server_address[1]}"
    console = Console()
    console.print(f"[green]🎬 Storyboard Reviewer running at:[/green] [bold]{url}[/bold]")
    console.print(
        "[dim]Edit narration, toggle Silent B-Roll, click Save, then press Ctrl+C and run "
        "'auto-vlog run ... --from narration --force' to re-render.[/dim]"
    )
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[cyan]Reviewer stopped.[/cyan]")
    finally:
        server.server_close()
