# Reframe · AI Vertical Video Studio

Reframe converts landscape (16:9) video into vertical (9:16) video for
TikTok/Reels/Shorts. It uses YOLO-based subject detection, face detection,
optical flow, and per-mode tracking logic to decide what to keep in frame,
then smooths the resulting camera path and renders the crop with FFmpeg.

Two entry points:

- **`app.py`** — a Streamlit UI (mobile-first, light theme) for interactive use.
- **`verticalize.py`** — the processing engine. All video I/O, detection,
  tracking, smoothing, rendering, subtitle, and thumbnail logic lives here.
  It has no Streamlit dependency and can be imported/used standalone (see
  [Using the engine directly](#using-the-engine-directly)).

Optionally, an async API layer for offloading heavy jobs off the request
path:

- **`main.py`** — an optional FastAPI service exposing `/health`, `/upload`, `/jobs`, and
  `/jobs/{job_id}`, backed by S3 (uploads/outputs), SQS (job queue), and
  DynamoDB (job status).
- **`worker.py`** — a long-running SQS consumer that downloads the
  uploaded video, runs it through `verticalize.py`, uploads the result,
  and writes back a presigned download URL + status.

**Security note:** job configuration submitted through `/jobs` is validated
against a strict allowlist (`JobConfigIn` in root-level `main.py`) before it ever
reaches SQS, and independently re-validated in `worker.py` before being
passed to `verticalize.py` — neither layer trusts client input to name a
Whisper model or YOLO weights file, since those ultimately reach model
loaders that can be pointed at a filesystem path. See the module docstring
at the top of `main.py` for the full rationale, and the v8.1 changelog
entry below.

---

## Features

### Two workflows

| Mode | What it does |
|---|---|
| **Single Clip** | Upload one landscape video → get one 9:16 output. |
| **Auto-Clip** | Upload a long video (e.g. a 30–90 min stream/podcast) → AI scans for saliency peaks and scene arcs, proposes a set of highlight clips, then verticalizes every clip you select in one batch. |

### Tracking modes

| Mode | Best for | Notes |
|---|---|---|
| 🎯 **Subject** | General content, vlogs, product shots | YOLO person/subject tracking with optical-flow fallback and temporal-saliency fallback. Includes **Panel Mode** (see below) for multi-person layouts. |
| 👤 **Talking Head** | Single speaker to camera | OpenCV/YuNet face detection, no YOLO required. |
| 🎬 **Cinematic** | Movies, dialogue, dramas, interviews | Actor/face-priority framing with two-shot detection, shot-aware smoothing, camera-motion compensation, and headroom bias. Sports logic is fully disabled in this mode. |
| 🏀 **Sports Action** | Basketball, football, soccer, hockey | Ball-aware tracking: YOLO + ROI tracker (CSRT) + Kalman filter + HSV color-model fallback, multi-object player tracking with Hungarian assignment, play-phase detection (fast break / half-court / rebound / static), field/court color-masking. |

### Panel Mode (news panels, podcasts, interviews with 2+ people)

Auto-detects (or can be forced on) when a source has multiple people in a
stable side-by-side layout, and renders an N-person split screen instead of
tracking a single subject:

- **1–4 person layouts**: solo full-frame, 2-way split, 1+2 split, 2×2 grid
- **`split_orientation`**: `"horizontal"` (top/bottom style splits, default)
  or `"vertical"` (left/right style splits) — respected for the 2- and
  3-person layouts
- **`n_splits`**: when `split_mode="force_on"`, forces an exact slot count
  regardless of how many people detection finds in a given frame
- Speaker-focus and solo-spotlight layout weighting
- Equal head-sizing normalization across speakers
- Lower-third (text banner) awareness — crops avoid cutting into on-screen
  name banners
- Portrait/head-and-shoulders extraction mode
- Smooth layout transitions (cross-dissolve) when the person count changes,
  with holdover so a person briefly stepping out of frame doesn't trigger
  an instant re-layout

### Subtitles

- Whisper transcription (`tiny`/`base`/`small`/`medium`), burned in as
  styled subtitles (3 built-in styles: Bold White/TikTok, Yellow/Classic,
  Box/Accessible)
- Optional translation to ~25 languages via `deep-translator`
- Whisper models are cached in-process (`_get_whisper_model`) so batch runs
  don't reload the model per clip

### Thumbnails

Every rendered clip (single-clip mode, sports, cinematic, and every clip in
an Auto-Clip batch) gets a **minimum of 3 JPEG thumbnails** generated
automatically:

- The clip's usable duration (5%–95%, to skip fade-in/out) is split into
  `n` time segments so thumbnails stay spread across the whole clip.
- Within each segment, several candidate frames are sampled and scored on
  **sharpness** (Laplacian variance), **exposure sanity** (near-black/blown-out
  frames are rejected), and **saturation** — the best-scoring frame per
  segment is kept.
- This avoids landing on blurry whip-pans, cross-dissolve frames, or
  black scene-cut frames, which pure time-uniform sampling was prone to.
- Each thumbnail is individually downloadable in the UI, plus a
  "download all thumbnails (.zip)" button when there's more than one
  (single-clip mode, and per-clip in Auto-Clip mode).

See `generate_thumbnails()` / `save_clip_thumbnails()` / `_thumbnail_frame_score()`
in `verticalize.py`.

### Output & quality controls

- Resolution presets: Match source, 1080p, 720p, 540p, 480p (upscaling is
  allowed for explicit presets, never for "match source")
- Frame rate: keep source, or force 24/25/30/60 fps
- CRF quality slider (15–35) and encoder speed preset (ultrafast → slow)
- Color grading (warm/cool/vibrant/matte), vignette, sharpening
- Optional two-pass encoding path (bitrate-targeted, off by default —
  `TWO_PASS_ENCODING_ENABLED` in `verticalize.py`)
- Lower-third guard: crop never pushes the tracked subject into the bottom
  20% of frame
- Per-clip analytics: file-size reduction, camera-path smoothness %,
  input/output resolution & bitrate, CPU/RAM usage during processing
  (via `ResourceMonitor`)

---

## Requirements

```
streamlit>=1.28.0
opencv-python-headless>=4.8.0
ultralytics>=8.0.0
numpy>=1.24.0
openai-whisper>=1.0.0
deep-translator>=1.11.0
imageio-ffmpeg>=0.4.9
psutil>=5.9.0
av>=12.0.0
torch>=2.0.0
scipy>=1.10.0
```

Plus **FFmpeg and ffprobe** available on `PATH` (used directly via
`subprocess`, not just through `imageio-ffmpeg`).

Everything above is optional-degrading rather than hard-required:

| Missing dependency | Effect |
|---|---|
| `ultralytics` (YOLO) | Subject/sports/panel/cinematic-person detection falls back to optical flow → temporal saliency. Talking Head mode is unaffected (uses OpenCV/YuNet, not YOLO). |
| `openai-whisper` | Subtitle burning is disabled in the UI (`whisper_available()` gates it). |
| `deep-translator` | Subtitle translation is disabled (`translation_available()` gates it). |
| `psutil` | CPU/RAM analytics report all-zero instead of erroring. |
| `scipy` | Falls back to Gaussian/EMA smoothing instead of Savitzky-Golay. |
| `torch` | Only used for CUDA device selection (`_get_device`); CPU path works without it if YOLO itself doesn't need it either. |

The checked-in `requirements.txt` includes the dependencies for both the
Streamlit app and the optional AWS-backed API/worker. You do not need AWS
services to run the local Streamlit workflow, but the API and worker require
pre-provisioned S3 buckets, an SQS queue, a DynamoDB table, and AWS credentials
with the appropriate permissions.

---

## Running the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then in the browser:

1. Pick **Single Clip** or **Auto-Clip**.
2. Pick a tracking mode (Subject / Talking Head / Cinematic / Sports Action).
3. Upload a landscape video (≤500 MB single-clip, ≤2000 MB auto-clip).
4. Adjust Output / Tracking / Subtitles / Advanced settings as needed.
5. **Single Clip**: click *Convert to Vertical*.
   **Auto-Clip**: click *Scan for Clips*, select the clips you want, then
   *Verticalize N Clips*.
6. Download the output video (and `.srt` if subtitles were burned), and the
   generated thumbnails render alongside the result.

The Streamlit app uses temporary local files and does not require cloud
credentials. The default upload limits are 500 MB in Single Clip mode and
2,000 MB in Auto-Clip mode.

### Optional AWS job API and worker

The separately deployed FastAPI service and SQS worker use environment
variables `INGEST_BUCKET`, `OUTPUT_BUCKET`, `QUEUE_URL`, and `TABLE_NAME`.
They currently create AWS clients in the `us-east-1` region. Provision the
resources and configure AWS credentials/permissions before starting either
process. The API can be launched with:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Start the queue consumer in a worker environment with:

```bash
python worker.py
```

The API accepts a video upload at `POST /upload`, then a validated job request
at `POST /jobs`, and exposes job status at `GET /jobs/{job_id}`. `GET /health`
is a health endpoint. This AWS workflow is independent of the local Streamlit
UI; the current UI does not submit jobs to that API. The API does not implement
authentication and enables permissive CORS, so put it behind suitable access
controls before exposing it beyond a trusted environment.

---

## Using the engine directly

`verticalize.py` has no Streamlit dependency, so you can call it directly:

```python
from verticalize import process_video, process_sports_video, process_cinematic_video

meta = process_video(
    "input.mp4", "output.mp4",
    target_preset_label="720p   (720x1280  - HD)",
    tracking_mode="subject",       # "subject" | "talking_head" | "cinematic"
    burn_subtitles=True,
    whisper_model="base",
)
# meta["analytics"]   -> dict of size/smoothness/resource metrics
# meta["thumbnails"]  -> list of JPEG bytes (>= 3), already scored/selected
# meta["subtitle_path"] -> path to the .srt if one was generated (caller
#                          owns cleanup; app.py reads it, then deletes it)
```

Auto-Clip batch pipeline:

```python
from verticalize import detect_clips, process_clips_batch

clips = detect_clips("long_source.mp4", target_n_clips=8)
results = process_clips_batch("long_source.mp4", "out_dir", clips)
# each result: {"clip": ClipSegment, "output_path": str | None,
#               "analytics": {...}, "thumbnail_paths": [str, ...]}
```

`process_sports_video(...)` and `process_cinematic_video(...)` follow the
same `process_video`-shaped signature/return convention, with mode-specific
extra parameters (e.g. `sport_type`, `use_ball_tracking`, `use_kalman` for
sports; `cinematic_config` for cinematic).

---

## Architecture notes

- **Detection**: YOLO (`ultralytics`) for person/ball detection where
  available; OpenCV YuNet (with Haar cascade fallback) for faces.
- **Tracking**: mode-specific. Sports mode uses a full multi-object tracker
  (`MultiObjectSportsTracker`) with Hungarian-algorithm re-identification,
  a dedicated ball Kalman filter (`BallKalmanFilter`) with
  gravity/ground/possession modeling, an HSV ball-color appearance model as
  a last-resort fallback, and play-phase-aware camera-path smoothing.
  Cinematic mode uses face/two-shot/actor-union priority with camera-motion
  compensation. Subject mode uses YOLO → optical flow → saliency, in that
  order, with panel-mode detection layered on top.
- **Smoothing**: Savitzky-Golay (or Gaussian/EMA fallback) segmented at
  detected scene cuts, plus adaptive-window smoothing keyed to subject
  velocity (fast motion → tighter window, static shots → wider window).
- **Rendering**: raw frames are piped to FFmpeg via `subprocess` (not a
  Python video-writer library), so encoder settings (CRF, preset, color
  grade, subtitle burn-in, two-pass) are all real FFmpeg flags.
- **Resource monitoring**: `ResourceMonitor` samples `psutil` CPU/RAM for
  the current process + children during processing and reports
  avg/max CPU%, avg/max RAM, and wall-clock processing time.

---

## Changelog (recent fixes)

**v5.3** (`app.py`) — output/thumbnail UI redesign:
- The `.rf-thumb-strip` CSS class (fixed-width, bordered, rounded thumbnail
  tiles) was written earlier but never actually used — thumbnail rendering
  used `st.columns()` + `st.image(width="stretch")` instead, which
  stretched each 9:16 thumbnail to fill its column width, looking squished
  and distorted rather than like clean preview cards. Thumbnails now render
  via a small `_thumb_strip_html()` helper (base64-embedded `<img>` tags)
  that actually uses that CSS, at a fixed, correctly-proportioned size.
- Thumbnails are now tucked into a collapsed `st.expander` (single-clip
  mode: below the analytics card; Auto-Clip mode: at the bottom of each
  clip card, after Play/Download) instead of always being shown inline.
  They're a secondary/optional utility (cover images for social platforms),
  not core output, and showing them expanded by default — especially per
  clip across an entire Auto-Clip batch — was the main source of visual
  clutter.
- Removed the individual per-thumbnail download buttons (up to 3-4 extra
  buttons per section) in favor of a single "download all (.zip)" button;
  individual images remain right-click-saveable directly from the
  rendered strip, which is standard browser behavior.
- The primary single-clip output video previously had no size constraint
  (unlike the small preview player used elsewhere, `.rf-vplayer`, which was
  deliberately boxed to 202×360px) — a 9:16 video in a wide desktop column
  could render very tall, pushing everything else far down the page. Added
  a matching `.rf-output-player` class (capped height, centered, subtle
  shadow) so the main output gets the same disciplined sizing treatment.

**v8.1** — critical security fix (`main.py` + `worker.py`) and a
major hardening/cleanup pass on `verticalize.py`:

- **Critical, fixed**: `main.py` used to accept an arbitrary client-supplied
  `config` dict and forward it unmodified through SQS into
  `verticalize.process_video(**config)` on the worker. Two reachable
  parameters — `whisper_model` and `yolo_weights` — are ultimately passed
  to model loaders (`whisper.load_model()`, `ultralytics.YOLO()`) that
  accept either a registered name or an arbitrary filesystem
  path/URL. Since the worker downloads client-uploaded files to a
  **predictable path** (`/tmp/{job_id}_in.mp4`), a client could upload an
  arbitrary file and then ask the pipeline to "load" it as a model
  checkpoint. Closed with **three independent layers**, each verified with
  the exact attack payload:
  1. `main.py`'s `JobConfigIn` — a strict Pydantic allowlist
     (`extra="forbid"`, closed `Literal` sets, numeric bounds).
     `whisper_model`/`yolo_weights` are not client-settable fields at all.
  2. `worker.py`'s `_sanitize_config()` — re-applies the same allowlist
     independently, in case anything ever reaches the queue without going
     through `main.py`.
  3. `verticalize.py`'s `_validate_model_names()` — runs at the top of
     every public entry point (`process_video`, `process_sports_video`,
     `process_cinematic_video`, `process_clips_batch`) and rejects
     anything that isn't a real Whisper model name or a bare `*.pt`
     filename, regardless of what called it.
- `worker.py` reliability fixes: temp file cleanup now runs in `finally`
  (previously any exception — bad download, processing crash, upload
  failure — leaked the downloaded input/output in `/tmp` forever); added
  an SQS visibility-timeout heartbeat so long jobs can't be silently
  redelivered and processed twice; failed jobs are no longer
  unconditionally deleted from the queue (let the queue's own redrive
  policy handle retry/DLQ instead of masking every failure as
  identical-and-final).
- `main.py`: sanitizes uploaded filenames before using them in S3 keys;
  validates `job_id` shape; returns a clean 409 instead of an unhandled
  500 when an item is missing `s3_key`.
- **`verticalize.py` thread-safety**: all lazily-populated module-level
  caches (YOLO, YuNet, Haar cascade, Whisper, vignette masks, sharpen
  kernels, color-grade LUTs) are now guarded by locks. Previously a
  "check dict, then populate dict" pattern with no locking — safe only if
  this module is never used from more than one thread at a time, which
  isn't guaranteed once anything (e.g. a multi-session Streamlit server)
  calls into it concurrently. Verified with a 12–16 thread concurrent
  stress test hammering all caches simultaneously — zero errors.
- **Two more real bugs found and fixed** while wiring a new warnings
  feature (below), both in `_render_video`'s subtitle-file handling:
  1. Code that was supposed to run "unconditionally" actually only ran on
     the success path (Python skips code after a `try/finally` once an
     exception is propagating) — so a failed render leaked the temp
     `.srt` file, and a successful render deleted it right before an
     unconditional `return {}` that never returned it anyway. Net effect:
     the "download subtitles" feature had never actually worked.
  2. Separately, `sys.exc_info()` checked from *inside* an
     `except ProcessingError as _e:` block always reflects that exception
     itself, never whatever else might be propagating from the enclosing
     scope — so a genuine encoder failure (e.g. empty output) with no
     other error active was being silently logged and swallowed instead
     of raised, meaning a failed encode could be reported back as
     success. Both verified with targeted control-flow repros covering
     all 4 success/failure combinations before and after the fix.
- **New: non-fatal processing warnings.** `process_video`,
  `process_sports_video`, `process_cinematic_video`, and
  `process_clips_batch` now return a `warnings: List[str]` — covering
  subtitles requested but not produced (Whisper missing or transcription
  failed) and source videos truncated by the internal `MAX_FRAMES_GUARD`
  safety limit — instead of these conditions only ever reaching a server
  log the end user never sees. `app.py` now displays them.
- Removed the dead `_cached_result`/`det_scale` branch from
  `detect_subjects()` (verified zero callers ever used it).
- **Dead-code audit**: systematically checked every top-level
  function/class against actual usage across the whole codebase (plus a
  check for dynamic/reflective references) and removed 12 confirmed-dead
  items, cutting real complexity out of a 5,800+ line file:
  `PyAVVideoReader` (+ the `av`/`torch` optional imports that existed
  solely to support it and `_get_device`), `yolo_available()`,
  `apply_ken_burns()` **and** the `ken_burns` parameter it was meant to
  back (which silently did nothing — a worse problem than plain dead
  code, since a caller could reasonably expect it to work),
  `extract_thumbnail()` (superseded by `generate_thumbnails`),
  `GameStateEngine` + the `GameState` enum, `get_court_center_of_mass()`,
  `SportsEventDetector` (+ 2 related constants), `_compute_audio_energy()`,
  `_get_device()`, `seconds_to_frame()`, and `VerticalProcessor`. Verified
  with a full regression suite (all 3 process_* entry points, the cache
  concurrency stress test, and explicit assertions that all 12 removed
  symbols are gone) — zero regressions.

**v8.0** (backend, `verticalize.py`) — Sports ball-tracking evaluation and fixes:
- **`expected_ball_area` was never reset on scene cuts.** `ball_size_history`
  (the raw samples it's derived from) was correctly cleared, but the
  derived scalar itself carried the previous scene's ball-size estimate
  across the cut — a real camera-distance/zoom change could bias the
  color-fallback detector toward the wrong ball size until enough new YOLO
  hits overwrote it. Now reset to `BALL_DEFAULT_EXPECTED_AREA_PX2` alongside
  the history clear.
- **`BallKalmanFilter.set_possession()`/`set_on_ground()` were defined but
  never called anywhere**, despite the code's own comment claiming this was
  "FIXED (bug 5)" and that gravity no longer applies "during dribble, rest,
  or possession." The described bug was still live. Wired up
  `set_possession()` with a stillness-and-proximity heuristic (ball must be
  BOTH close to a player AND moving below `BALL_POSSESSION_MAX_SPEED_PX_S`
  for `BALL_POSSESSION_MIN_FRAMES_SEC` of sustained frames) — proximity
  alone would have been wrong, since a ball mid-dribble is also "close to a
  player" most of the time and should keep its real ballistic arc; only a
  ball at genuine rest in a player's hands should stop free-falling.
  Verified with unit tests: gravity accumulates normally, drops to exactly
  zero once the sustained-stillness threshold is reached, and resumes
  immediately on release.
- **Kalman `predict()` timing was inconsistent between branches** — the
  non-YOLO fallback branch predicted before gating a new position, but the
  YOLO branch's `_validate_ball_detection` gated fresh detections against
  whatever position the filter was left at at the end of the *previous*
  frame, never advanced for the current frame. `predict()` now runs
  unconditionally once per frame (right after `new_frame()`, before the
  YOLO/non-YOLO split), so gating is always against the current frame's
  properly-predicted position on both paths. Safe with the filter's
  existing "skip predict if already predicted this frame" guard.
- **Removed two pieces of confirmed-dead per-frame work**, found by tracing
  every read site across the codebase: `person_boxes_map` was fully
  rebuilt (dict + list copy) every single frame but never read by any
  caller of `_sports_tracking_pass_optimized`; `det_cache.ball_carrier` was
  computed via an O(n) nearest-player proximity loop every YOLO frame but
  also never read anywhere (the actually-used possession/carrier signal is
  the separate `prev_ball_carrier` MOT-track-ID variable, which was already
  correct and untouched). Both no longer do the wasted work; return shapes
  are unchanged for compatibility.
- Noted but **not modified** (dead, unreachable, but harmless): `detect_subjects()`'s
  `_cached_result` branch and the `SportsEventDetector`/`GameStateEngine`
  classes are never actually invoked by the live sports pipeline
  (`process_sports_video` uses `_sports_tracking_pass_optimized`
  exclusively) — left alone since removing them adds risk for zero runtime
  benefit, but worth knowing they aren't the live code path.

**v7.9** (backend, `verticalize.py`) — Panel Mode performance pass:
- Cached the Haar cascade classifier (`_get_haar_cascade`, same pattern as
  the existing YOLO/YuNet caches) instead of reconstructing it from the XML
  cascade file on every call. Affects `detect_faces()` (talking-head mode,
  cinematic mode's Haar fallback) and `_detect_faces_for_panel()` (panel
  mode's head-normalize/portrait-extraction features). Measured ~12.65ms
  wasted per call, purely on reload, previously paid on every frame.
- Panel-slot crops (`_crop_group_to_strip`) no longer use `INTER_LANCZOS4`
  for the per-person resize — switched to `INTER_AREA`/`INTER_LINEAR`
  (chosen adaptively by scale direction). Measured ~4.46ms (LANCZOS4) vs.
  0.39–1.99ms per call; this runs once per visible person per frame, so a
  4-person panel was paying up to 4x the resize cost of normal
  single-subject tracking modes.
- `_detect_panel_mode` now uses a duration-adaptive frame-collection
  strategy: direct per-probe seeks for sources longer than
  `PANEL_DETECT_SEEK_THRESHOLD_SEC` (90s), single continuous decode pass
  for shorter/already-trimmed sources. Previously it always fully decoded
  the entire source just to sample ~30 probe frames — measured 25.53s vs.
  11.33s on just a 3-minute test clip, with the gap widening for longer
  videos. This ran before tracking even started, on the **full uploaded
  video** in Single-Clip Subject mode, so a long upload could burn well
  over a minute just deciding whether to use panel mode.
- **Not yet implemented** (flagged for follow-up): even with the cascade
  cached, `detectMultiScale` itself still costs ~19ms per detected person
  per frame in panel head-normalize/portrait mode — a frame-skip/reuse
  pattern (similar to the existing sports-mode YOLO frame-skipping) would
  cut this further but needs new state threaded through the render loop.
  Lower-third banner detection (`_detect_lower_third_region`, ~2.95ms/frame)
  could similarly be throttled since banners are near-static, but is lower
  priority.

**v7.8** (backend, `verticalize.py`):
- Fixed a real performance regression in `generate_thumbnails`: it was
  spawning one `ffmpeg` subprocess per *candidate* frame (with defaults,
  `n=3 * candidates_per_slot=4` = 12 subprocess launches per clip — on a
  synthetic test clip this measured ~1.8s just for thumbnails, per clip).
  It now does a single sequential `FFmpegVideoReader` pass over the clip
  and scores frames as they stream by, exactly one `ffmpeg` process per
  clip regardless of `n`/`candidates_per_slot` — the same optimization
  `_detect_panel_mode` already uses for the same reason. Measured ~6x
  faster on the same test clip (1.79s → 0.28s), with thumbnail quality
  unchanged. A slower per-timestamp fallback is kept for the rare case
  where the single-pass read itself fails.

**v7.7** (backend, `verticalize.py`):
- Fixed an unbounded feedback loop in `temporal_saliency_center` — its
  frame-to-frame saliency amplification term (`sal * (1 + diff**2)`) had no
  ceiling, so on long clips it compounded until float32 overflowed to
  `inf`, then produced `NaN`. A `t < 1e-6` guard meant to catch degenerate
  cases didn't catch `NaN` (NaN comparisons are always `False`), so it fell
  through to `int(.../NaN)` and crashed with `"cannot convert float NaN to
  integer"` — surfacing both as an Auto-Clip "Scan error" and as a
  `[cinematic_tracking] Error` on longer single-clip runs. Fixed by clipping
  the amplification input, sanitizing with `np.nan_to_num`, and replacing
  the `t < 1e-6` check with an explicit `np.isfinite` check.

**v7.6** (backend, `verticalize.py`):
- Removed a duplicate `BallColorModel.reset()` definition that silently
  shadowed the real one.
- Fixed a subtitle temp-file leak in `_render_video` on `BrokenPipeError`
  (cleanup now runs in its own unconditional `finally` block).
- `_tracking_pass` now explicitly forces a scene-cut reset on a det-frame
  shape change instead of silently skipping cut detection.
- `process_clips_batch` now forwards `whisper_language` to both
  `process_video` and `process_sports_video` (previously dropped).
- `_detect_panel_mode` now logs a warning instead of silently returning
  `False` when zero probe frames could be collected.
- `ResourceMonitor` now also catches `psutil.ZombieProcess`.
- `detect_clips` SOI probing now uses the stateful `temporal_saliency_center`
  consistently with the rest of the pipeline.
- **New:** thumbnail generation (`generate_thumbnails`, `save_clip_thumbnails`,
  `_thumbnail_frame_score`) wired into every `process_*` function and
  `process_clips_batch`; quality-scored segment sampling rather than naive
  time-uniform sampling.
- `PanelModeConfig.split_orientation="vertical"` is now actually respected
  by `_render_panel_frame` (previously validated but ignored).
- `PanelModeConfig.n_splits` is now honored when `split_mode="force_on"`
  (previously validated but never consumed).
- `LayoutTransitionManager`'s default `transition_frames` now reads from
  the `PANEL_TRANSITION_FRAMES` constant instead of a separate hardcoded
  literal.
- Whisper models are now cached in-process (`_get_whisper_model`) instead
  of being reloaded from disk on every `transcribe_to_srt` call.
- Removed a dead, never-incremented `yolo_failures` variable in
  `_tracking_pass`.

**v5.2** (`app.py`): thumbnail strip displayed for single-clip output and
per-card in Auto-Clip mode, with per-thumbnail download buttons and a
"download all (.zip)" option; all `use_container_width=True` calls updated
to `width="stretch"` per Streamlit's deprecation guidance (cosmetic only —
these were warnings, not errors).

**v5.1** (`app.py` / `verticalize.py`): Cinematic Mode added.

**v5.0**: Panel Mode enhanced with N-person support, speaker focus, head
normalization, lower-third awareness, portrait extraction.

---

## Known limitations / things to be aware of

- `TWO_PASS_ENCODING_ENABLED` two-pass encoding path is implemented but not
  exposed anywhere in the Streamlit UI — it's a module-level toggle for
  programmatic use only.
- Panel Mode's 4-person layout is a fixed 2×2 grid; `split_orientation`
  doesn't change it (a symmetric grid has no meaningful "horizontal" vs.
  "vertical" alternative).
- Thumbnail scoring is intentionally lightweight (no face/YOLO detection)
  so it stays cheap to run on every clip in a large batch — it optimizes
  for sharpness/exposure/color, not "best framing of a person."
- The local Streamlit workflow does not need AWS resources. The optional
  FastAPI/SQS service uses `fastapi`, `uvicorn`, `boto3`, and
  `python-multipart`, all of which are already included in this repository's
  `requirements.txt`.
