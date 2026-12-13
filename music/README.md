# Royalty-Free Background Music Library

Drop copyright-free tracks (e.g. from YouTube Audio Library or Pixabay Music) into mood subfolders:

- `chill/` — evening strolls, cafes, relaxed walking tours
- `upbeat/` — street food, markets, lively city scenes
- `cinematic/` — landmarks, temples, scenic viewpoints
- `lofi/` — night walks, cozy/rainy/transit vibes
- `ambient/` — quiet nature or atmospheric scenes

Stage 3 (`director`) automatically selects a `music_mood` for each video, and Stage 5 (`render`) picks a track from the matching subfolder, loops it to match the video length, applies fade-in/out, and sidechain-ducks it under the voiceover.

**Per-day override:** Drop a `bgm.mp3` (or `bgm.wav` / `bgm.m4a`) directly inside any day's footage folder to override the library for that video.
