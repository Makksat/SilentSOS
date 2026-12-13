# Project state

## Completed

- Responsive single-screen Vite + TypeScript dashboard with real webcam start/stop controls.
- Local MediaPipe Gesture Recognizer CPU inference using bundled WASM and the official gesture model.
- Deterministic five-second evidence accumulator with 70% entry / 62% continuation hysteresis, EMA confidence smoothing, 500 ms interruption tolerance, stale-frame protection, hand-change reset, duplicate prevention, and release-to-rearm.
- Simulated incident workflow with metadata-only localStorage persistence, acknowledge, and resolve actions.
- Camera/model/inference error handling, track cleanup, measured inference FPS/latency, and explicit local-processing/simulation labels.
- Optional runtime diagnostics for raw/smoothed confidence, temporal state, evidence, reset reason, hand continuity, FPS, and latency.
- Permanent project rules, startup instructions, focused state-machine tests, and MediaPipe-shaped integration tests.

## Mission 01.1 diagnosis

- MediaPipe category mapping (`Open_Palm`), 0–1 score scale, monotonic millisecond timestamps, persistent state-machine instance, and UI progress binding were correct.
- Root cause: the camera path applied a hard 0.80 threshold to every frame without smoothing or hysteresis. Observed 0.70–0.73 open-palm frames could not enter validation; isolated higher frames entered at 0.0 seconds but did not provide stable evidence. Original tests bypassed MediaPipe result mapping, hand tracking, and incident-trigger integration by supplying ideal 0.95 observations directly.
- Correction: confidence EMA (`alpha = 0.35`), 0.70 entry threshold, 0.62 continuation threshold, and evidence-only accumulation. Invalid or unobserved intervals pause rather than advance progress; interruptions at 500 ms, stale gaps over 500 ms, hand changes, and confident conflicting gestures reset validation.

## Verification

- `npm test`: passed, 37 tests across 7 files on 2026-12-05.
- `npm run build`: passed with Vite 8.4.1 on 2026-12-05.
- Local dev server: index, model (8,373,440 bytes), and WASM (14,936,533 bytes) each returned HTTP 200.
- Browser UI automation: not available in this environment.
- User physical testing verified post-fix open-palm confirmation at 5.0 seconds, successful incident creation, 9.2–9.6 FPS, and 47–52 ms inference latency on an Intel MacBook 2019.

## Blockers

- Critical assistance remains physically unverified after the Mission 04 correction.
- Genuine playable pre/post incident video is incomplete; the consent-based still-frame fallback is the release evidence format.
- Expanded temporal contextual reports fail closed when the selected local model cannot satisfy the strict semantic contract.

## Next steps

- Physically test the calibrated critical sequence with both hands using the expanded landmark diagnostics.
- Validate strict contextual reports on consented human-interaction evidence before relaxing or changing the contract.
- Prototype finalized MediaRecorder segments and remux/playback in a camera-capable browser before claiming video support.

## Mission 02 gates

- Gate A — complete: `qwen3.5:0.8b` locally processed a visible 384×233 JPEG and returned schema-valid JSON. Measured wall time 5,340 ms, Ollama total duration 5,230 ms, 129 prompt tokens, and 54 output tokens. Thinking was disabled and output was bounded to 160 tokens.
- Gate B — complete: a narrow Vite middleware route analyzes one 384 px confirmation JPEG with `qwen3.5:0.8b`. The live gateway test returned validated observations in 9,509 ms with 136 prompt tokens and 71 output tokens. Invalid image input returned HTTP 400 and an unrecognized proxy path returned HTTP 404. Incidents are created and rendered before frame capture or the single-concurrency VLM queue runs; Pending, Analyzing, Completed, Failed, and Unavailable states are independent of dispatch.
- Gate C — complete in automated coverage: inference uses the unmirrored video; only the CSS preview is mirrored. There is no left/right-specific threshold or state-machine branch. Mirrored left/right observations accumulate identically and each confirm once at five seconds. Wrist geometry tolerates close-range handedness-label flicker while a spatially distinct opposite hand resets validation. Raw handedness is now visible in diagnostics. The reported slower physical left-hand recognition appears model/pose-confidence related; no evidence justified globally lowering thresholds or adding a landmark fallback.
- Gate D — playable video not implemented because browser playback could not be verified reliably. A clearly labeled, disabled-by-default timestamped still-frame fallback is implemented instead: 1 FPS, up to 20 seconds pre-event plus 15 seconds post-event, memory-only, no audio, maximum three retained incidents, ten-minute cleanup, explicit per-frame download and deletion, and cleanup on consent withdrawal, stop, or reload. Automated buffer tests pass; physical browser verification remains required.
- Gate E — deferred. The working single-frame VLM path remains bounded and stable; no claim of temporal understanding is made.

## Mission 03 gates

- Gate A — complete in automated regression: the existing five-second standard assistance path remains operational.
- Gate B — complete in automated coverage, physical verification pending: a landmark supplementary classifier uses 3D joint angles and palm-normalized distances for four finger states and thumb position. Strong geometry can support weak/`None` canned open-palm output, but never overrides a confident contradictory gesture. Mirrored and scaled hands classify symmetrically; Victory and incomplete landmarks remain non-confirming.
- Gate C — complete in automated coverage, physical verification pending: stable ordered open-palm → thumb-folded → closed-fist stages are required on the same hand within eight seconds. A standalone closed fist, wrong order, timeout, stale frames, uncertainty, or hand change cannot confirm critical assistance. Critical confirmation upgrades a recent active standard incident rather than duplicating it; otherwise it creates a critical incident. The dashboard shows amber standard and red critical presentation, current sequence stage, and active counts.
- Gate D — complete locally, physical incident verification pending: one queued multi-image request analyzes three to five timestamped evidence frames after post-event collection. Structured output contains summary, before, during, after, and limitations; prompts prohibit demographics, identity, emotion, medical/danger/crime/intent claims and unsupported single-frame motion. A genuine three-image request returned valid JSON and correctly reported no change across identical frames.
- Gate E — complete for one controlled trial: three individual requests took 47,486 ms and 729 total tokens; one three-image request took 11,840 ms and 598 tokens. Measured reductions were 75.1% wall time, 66.7% request count, and 18.0% tokens. Ollama reported 545 MB loaded on CPU. Full results are in `benchmarks/`.
- Gate F — complete: 36 tests across seven files pass and the production TypeScript/Vite build succeeds.

## Mission 03 remaining limitations

- Landmark-assisted left-hand recognition and the critical sequence have not been accepted with a physical camera. Geometry is supplementary and conservatively remains uncertain when landmarks disagree or are incomplete.
- Thumb-folded geometry indicates visible landmark position only; it does not prove that a thumb is trapped or that danger exists.
- Temporal inference was verified with controlled local images, not a physical incident. It analyzes three to five sparse frames and cannot observe intervals between them.
- Gesture FPS and latency during simultaneous browser VLM inference were not measured.

## Mission 04 recovery and release status

- Critical root cause corrected in checkpoint `27ba5d6`: the intermediate thumb-fold stage was rejected whenever MediaPipe prematurely emitted `Closed_Fist`, even though the canned classifier has no thumb-fold category. Natural across-palm thumb placement was also outside the original strict center threshold. The intermediate stage now relies on four extended fingers plus palm-relative thumb geometry; the final closed stage still requires geometry and MediaPipe agreement. Stage stability is 250 ms, the sequence window is 10 seconds, and uncertain transitions tolerate 700 ms. Finger, thumb/palm, stage stability, timeout, continuity, agreement, and reset diagnostics are visible. Automated tests pass; physical critical acceptance remains required.
- Contextual output now requires meaningful summary, before, during, after, observations, potential concerns, alternative explanations, suggested human verification, uncertainty, and evidence limitations. Unsupported single-frame motion terms and incomplete temporal reports are rejected rather than displayed.
- Final strict-schema test with `qwen3.5:0.8b`: the initial 240-token response was malformed/truncated; one bounded 420-token correction attempt returned JSON that failed semantic validation. The app correctly reports analysis failure.
- Controlled comparison with installed `qwen3-vl:2b-instruct`: 168,639 ms wall time, 3,251 prompt tokens, 420 output tokens, and invalid truncated JSON on the same three identical 384×233 landscape frames. It was not selected. `qwen3.5:0.8b` remains the default based on the earlier validated 11.840-second temporal result and substantially lower resource cost.
- Genuine rolling incident video was not committed: a single seekable pre/post clip requires verified browser MediaRecorder segment/remux behavior, and no camera-capable automated browser surface was available. The physically verified, consent-based bounded still-frame fallback remains the release evidence format.

## Video-first dashboard follow-up

- Camera startup regression corrected in checkpoint `02dd8c2`: webcam permission and preview now start before the local MediaPipe model loads. A model startup failure stops all acquired tracks and returns the controls to a safe stopped state.
- The desktop monitoring area now uses an approximately 80/20 video/sidebar split with small outer spacing. The preview scales against viewport height and uses `object-fit: contain` to preserve the camera image without cropping.
- Recognition status, five-second progress, critical stage, active assistance, FPS, latency, runtime, and local VLM availability are in the compact sidebar; detailed diagnostics remain collapsed.
- Camera controls are compact and include accessible labels/tooltips, consent state, and camera-panel fullscreen. The fullscreen panel retains monitoring, evidence, and exit controls.
- The incident center remains below monitoring. The newest report is expanded and prior reports are collapsed while all acknowledge, resolve, evidence, and contextual-report controls remain available.
- Static DOM audit found 47 unique IDs, 44 required runtime bindings, no duplicate IDs, and no missing bindings. Automated browser visual/fullscreen verification was unavailable because this environment exposed no controllable browser; physical responsive/fullscreen acceptance remains required.
- Post-change verification on 2026-12-05: `npm test` passed 37/37 tests across seven files, `npm run build` passed with TypeScript and Vite 8.4.1, and a temporary local Vite server returned HTTP 200 for the dashboard.

## Mission 04.3 legacy-history startup correction

- Confirmed runtime root cause: `renderTemporalIntelligence` treated any stored report with `state: "completed"`, an observations object, and metrics as the current schema, then called `.join()` on newly required contextual arrays. Mission 03 records can lack `observations.observations` and the other contextual arrays, causing top-level initialization to stop before camera controls were wired.
- Incident history now passes through a backward-compatible normalization boundary. Mission 01 metadata-only records, Mission 02 single-frame reports, Mission 03 temporal reports, and current records are retained. Missing or incompatible historical reports are explicitly marked unavailable; malformed nested payloads are retained under `legacy` metadata rather than discarded or represented as observations.
- Corrupted JSON and malformed top-level records remain untouched in localStorage. Persistence is disabled for that session with a visible warning so later actions cannot overwrite the original data.
- Both intelligence renderers validate every string, array, state, and metric they use. Each incident card also has an independent fallback, so one malformed record cannot prevent the dashboard or camera controls from initializing.
- Monitoring, fullscreen, incident-action, and evidence listeners are registered before incident rendering. Optional VLM status discovery runs afterward and remains non-blocking.
- Regression coverage includes Mission 01/02/03/current schemas, missing/null/incorrectly typed arrays and temporal fields, malformed contextual objects, mixed histories, corrupted JSON, a malformed top-level record, 15 active legacy incidents, and defensive renderer initialization.
- Verification on 2026-12-05: `npm test` passed 47/47 tests across eight files and `npm run build` passed with TypeScript and Vite 8.4.1. Browser automation was unavailable because no controllable browser was exposed. Physical Firefox startup with the user's 15-record history remains required.

## Mission 05 checkpoint A — recognition recovery

- Recognition now prefers MediaPipe world landmarks for hand-relative joint geometry and corrects normalized image-landmark x coordinates for the actual camera aspect ratio when world landmarks are unavailable.
- Hand continuity no longer depends on MediaPipe handedness labels. A label flip during ordinary wrist movement does not reset validation; spatially distinct hand replacement and stale observations still reset it.
- Open-palm, thumb-folded, and closed-fist geometry tolerates one uncertain finger but never a confidently folded finger in an open pose or a confidently extended finger in a closed pose. Geometry quality is diagnostic evidence, not a calibrated probability.
- Critical transitions tolerate brief uncertain or prematurely closed observations for 700 ms, while still requiring stable ordered open-palm, thumb-folded, and closed-fist stages on the same tracked hand. An ordinary fist cannot start the sequence.
- An opt-in, memory-bounded calibration recorder captures timestamps, numerical image/world landmarks, raw classifier output, geometry, stages, continuity, and reset reasons. It stores no images and supports explicit JSON download and clearing.
- A clearly labelled manual high-priority assistance button creates or upgrades an immediate simulated critical incident independently of gesture recognition and VLM inference.
- Automated verification: 51/51 tests across nine files and the production build pass. No real landmark traces were available yet, so both-hand and critical physical acceptance remain unresolved pending exported calibration traces and the required supervised trials.

## Mission 05 checkpoint B — open-palm countdown reset by thumb jitter (branch `fix/left-hand-countdown`)

- Reproduced in automated regression: a confident `Open_Palm` (0.85) whose thumb geometry alternates between extended and folded every 400 ms reached only 18% countdown progress in 15 s and never confirmed, for both mirrored and unmirrored hands. Cause: the critical machine's `thumb-folded` stage set `overridesStandard`, replacing the standard signal with `Critical_Sequence` and resetting the open-palm countdown.
- Fix: only a completed critical sequence overrides the standard signal. An in-progress sequence no longer cancels the open-palm countdown; critical confirmation still upgrades a recent standard incident instead of duplicating it. Weak-classifier variants (0.50–0.70) with the same thumb jitter now also confirm once.
- Not confirmed: why the user observed it mainly with the left hand. The jitter mechanism is handedness-agnostic in tests; left-hand thumb posture near the 0.95 fold threshold, swapped MediaPipe handedness on the unmirrored frame, or a competing classifier label remain hypotheses until physical calibration traces are recorded. Thumb-threshold hysteresis and a mirrored inference frame were deliberately not changed without that evidence.
- Calibration trace schema 2 adds classifier agreement, smoothed confidence, and countdown progress per frame.
- Verification on 2026-12-12 (working tree including uncommitted VLM output-contract WIP): `npm test` passed 53/53 across nine files; `tsc --noEmit` and `npm run build` passed. Physical both-hand camera acceptance is still required.

## Mission 05 checkpoint C — real left-palm thumb misclassification

- Evidence: the user's live left-hand screenshots were re-run locally through the bundled MediaPipe model (headless, no data left the machine; nothing from them is stored in the repo). Classifier scores matched the live UI (spread palm Open_Palm 0.67, thumb-out 0.51, flat palm 0.59, fist Closed_Fist 0.91). The relaxed spread palm had its thumb only 0.83 palm sizes from the palm center, so the distance-only rule (≤ 0.95 = folded) called it `thumb-folded`. That blocked the geometry rescue for the sub-70% classifier score and kept the critical sequence idle until the thumb was held unusually far out.
- Fix: thumb state also uses the tip's position along the index-to-pinky knuckle axis. Real frames: spread −0.54, thumb-out −0.94, flat palm ≈0, fist 0.3–0.4. A thumb at ≤ −0.4 is extended; folded requires distance ≤ 0.95 and lateral ≥ −0.3. Re-run on the same frames: spread and thumb-out palms are now `open-palm`, flat palm stays `thumb-folded`, fist unchanged.
- Mirroring the inference frame was measured and rejected: it raised the spread palm to 0.75 but dropped the thumb-out and flat palms to `None`.
- Open: a flat palm with the thumb against the index finger still does not start the standard countdown (classifier 0.53–0.59, geometry `thumb-folded`). Accepting it is a product decision pending the user. Evidence is four frames from one person; physical acceptance with both hands is still required.
- Verification on 2026-12-12: `npm test` 60/60 across nine files; `npm run build` passed.

## Mission 05 checkpoint D — any open palm held five seconds (user decision 2026-12-12)

- The standard countdown now accepts geometry with four extended fingers whether the thumb is spread or flat against them (`thumb-folded` geometry). Only the critical sequence distinguishes thumb position. A confident different gesture (≥ 0.70, e.g. `Thumb_Up`) still blocks acceptance; the dashboard labels a flat palm as geometry supported.
- Regression tests: flat palm with Open_Palm 0.56 (both orientations) and None 0.62 confirms once at five seconds; a flat palm raised three times for 3 s and lowered for 1 s never confirms; flat-palm geometry with a confident Thumb_Up never starts progress.
- Known false-alarm surface: any raised palm held still for five seconds, including one held near the face. Not measured physically.
- Verification on 2026-12-12: `npm test` 65/65 across nine files; `npm run build` passed. Physical camera check pending; nothing committed.

## Mission 05 checkpoint E — hand skeleton overlay

- User live check (2026-12-12): left-hand spread, thumb-out, and flat palms now start the countdown (raw 53–67%, geometry-supported 72%); slight left-hand jitter remains. Fix still uncommitted pending the user's word.
- Added a toggleable (default on) canvas overlay drawing the 21 MediaPipe landmarks and 21 bones on the preview, mirrored like the video and letterbox-aware. Color: white detected, green counting, amber confirmed/awaiting release, red critical thumb-folded/completed. Display only: it does not affect recognition, and evidence capture draws the raw video, so the overlay is never in captured frames. Cleared on stop.
- Verification on 2026-12-12: `npm test` 69/69 across ten files; `npm run build` passed; on the running dev server the overlay canvas matches the video box exactly and the toggle renders. Drawing over a live camera was not verified by me (no camera in the automated browser).

## Mission 05 checkpoint F — local VLM removed (user decision 2026-12-12)

- Removed: automatic single-frame VLM call after an alert, the temporal multi-frame report, the Ollama Vite gateway (`viteOllamaPlugin.ts`, `/api/vlm/*`), the client (`src/localIntelligence.ts`), incident rendering (`src/incidentPresentation.ts`), the "Local VLM" card and VLM diagnostics, related CSS, and the Ollama scripts in `scripts/`. `benchmarks/` is kept as historical measurement.
- Kept: consent-based, memory-only still-frame evidence (capture moved to `src/frameCapture.ts`); alerts depend only on gesture recognition. Stored incident history keeps any old `intelligence` / `temporalIntelligence` fields untouched; they are no longer validated, migrated, or shown.
- The user's uncommitted VLM output-contract work was overwritten with the user's approval; a full copy is in `refs/backup/pre-vlm-removal-20261212` and `.git/wip-backups/pre-vlm-removal-20261212.tgz`.
- Verification on 2026-12-12: `npm test` 62/62 across nine files; `npm run build` passed; the running dev server loads without console errors, shows no VLM UI, and `/api/vlm/status` now falls through to the page instead of the gateway.

## Python move step 1 — local core service (branch `feat/python-core`, 2026-12-12)

- Implemented in `service/` (see `service/README.md`): ported deterministic pipeline (`silentsos_service/core`, stdlib only), SQLite incident log (metadata only, dispatch constrained to `simulated`, event log), notifier interface (log only, no network), OpenCV camera/video capture, MediaPipe 0.10.21 recognizer with the browser's `.task` model and options, 10 Hz engine, `websockets` API on 127.0.0.1 (`/ws` + GET `/health` `/incidents` `/metrics`, browser origins allow-listed), benchmark/session recorder.
- Browser: opt-in operator-screen mode `?source=service` (`src/serviceClient.ts`); default in-browser mode unchanged. Evidence capture and calibration stay browser-only and are disabled in service mode.
- Parity evidence: every TS unit case ported to pytest; `parity/pipelineGolden.test.ts` generates 16 seeded scenarios (3,840 frames, stale gaps, out-of-order frames, hand changes, world landmarks, critical attempts) from the TS pipeline and `service/tests/test_parity_golden.py` matches them frame by frame (categorical exact, numbers within 1e-7). Logic-level parity only; MediaPipe Python vs WASM scores on the same frame are not compared.
- Measured (Intel i7-8850H, blank 640×480 frames, no hand, so a floor only): paced 10 Hz → 9.99 FPS, recognizer p50 19.1 ms / p95 29.2 ms, 20.8 % of one core, RSS 168 MB; unpaced → 57.5 FPS, p50 16.9 ms. With a hand in view: not measured yet (needs the camera).
- Verified: e2e on a synthetic video in the browser pane (connect, start, preview, 10 FPS, manual critical, acknowledge, stop); clean install from `service/requirements.lock` in a fresh venv; Opus review found no pipeline divergence, its four must/should-fix engine/store issues are fixed with regression tests.
- Not verified: live camera through the service (macOS camera permission for the app running it), left/right hand behaviour through Python MediaPipe, Raspberry Pi.
- Open (optional): HTTP GET endpoints do not check the Host header (DNS rebinding could read incident metadata); non-browser local clients without Origin are accepted on `/ws`. AGENTS.md still says frames/landmarks "never leave the browser"; with the service they stay in one local process on 127.0.0.1, so the rule needs rewording with the user's approval.
- Verification on 2026-12-12: `npm test` 71/71 across 11 files; `npm run build` passed; `pytest` 81/81.
- First live check by the user (2026-12-12 22:11): service-mode camera start failed (OpenCV cannot ask macOS for camera permission from a worker thread) and the handler crashed replying to a closed socket; a browser-mode screenshot showed a hand skeleton left on the video while diagnostics said "No detection". Fixed in 86573d7 (startup permission check on the main thread, safe replies, 300 ms skeleton watchdog); service mode with a live camera is still unverified. The exact frozen-skeleton frame was not reproduced here (no camera in automation); the watchdog covers paused/throttled inference.
- Camera bench by the user (Intel i7-8850H, camera 0, 60 s, 10 Hz): 9.98 FPS, recognizer p50 18.9 ms / p95 25.3 ms, 27 % of one core, RSS 197 MB, but a hand was in only 1 of 600 frames, so this is still the no-hand floor. With-hand run pending (`bench --countdown 5`).
- Verification after the fixes: `pytest` 82/82, `npm test` 72/72, `npm run build` passed.
- Second live check by the user (2026-12-12 ~22:30): service mode with the live camera works ("Camera 0 OK", 10 FPS, 20–23 ms, two standard incidents). In Firefox a skeleton stayed on screen while diagnostics said "No detection"; reproduced the no-hand/hand alternation with a fake service in Chromium, where clearRect already cleared it, so the cause looks Firefox-specific and is not confirmed. Fix: the overlay canvas is also set to `visibility: hidden` whenever there is no hand (test first). Firefox recheck pending.
- Camera bench run 2 by the user (`--countdown 5`): 9.98 FPS, p50 17.8 ms / p95 20.7 ms, 25 % of one core, RSS 148 MB, hand in 72/600 frames (12 %), so still near the no-hand floor. The bench now prints the hand-frame share on its own line, reports recognizer latency on hand frames only, and `--require-hand-share 0.8` exits 2 when too few frames had a hand.
- Verification after these changes: `pytest` 82/82, `npm test` 73/73, `npm run build` passed.
- Camera bench run 3 by the user (2026-12-12 23:07, after a Mac restart cleared a camera that opened but delivered no frames): 9.97 FPS, recognizer p50 20.3 ms / p95 25.0 ms over all frames, **on the 287 hand frames p50 21.7 ms / p95 24.4 ms**, 29 % of one core, RSS 195 MB, hand in 48 % of frames (below the 80 % `--require-hand-share` target, but enough for a with-hand latency). The bench now also checks camera access on the main thread and warns on almost-black frames.
- Third live check by the user (2026-12-12 23:10, Firefox, service mode): the hand skeleton disappears when the hand leaves the frame (Firefox ghost fixed), and a 5 s open palm creates a standard incident; Acknowledge and Resolve work. Step 1 is physically verified on the Intel Mac; Raspberry Pi is still untested.

## Python move step 2 — phone alerts via self-hosted ntfy (branch `feat/phone-alerts`, 2026-12-12)

- `service/silentsos_service/notifier.py`: `NtfyNotifier` (off by default; `service/data/notify.json` or `SILENTSOS_NTFY_*`), `FanoutNotifier` (log + ntfy). Payload is metadata only: level, change, location, UTC time, incident id; no images or attachments. Worker thread, bounded queue (32), 3 s timeout, 3 attempts with backoff on network/5xx/429, no retry on other 4xx; proxies and redirects ignored; token never logged. Failures are logged and never delay or undo an incident. Bad config logs `PHONE ALERTS OFF` and the service keeps monitoring.
- `python -m silentsos_service.notify_test` sends one marked test message. Setup guide (Russian): `docs/phone-alerts.md` (ntfy v2.38.4 in Docker pinned by digest, deny-all auth, write-only service user, read-only phone user, LAN subscribe, Tailscale/WireGuard for outside access, iOS upstream trade-off).
- Verification 2026-12-12: `pytest` 101 passed (19 new in `tests/test_ntfy_notifier.py` against a fake local HTTP server); `npm test` 73 passed; `npm run build` passed.
- Live check 2026-12-12 (Maksat's iPhone 13 Pro, same Wi-Fi): ntfy v2.38.4 container running on the Mac (`~/silentsos-ntfy`, deny-all; anonymous read/publish return 403); `notify_test` standard and critical returned HTTP 200 and the iPhone ntfy app showed "SilentSOS test notification" over plain `http://192.168.1.43:8080`.
- Open: the iOS app keeps no live subscription to the self-hosted server (ntfy stats `subscribers=0`), so with the app closed alerts do not pop up until `upstream-base-url: https://ntfy.sh` is enabled (sends only message id + topic hash); Maksat decided 2026-12-12: keep it off for now (in-app delivery is enough at this stage). End-to-end gesture → phone alert with the service running not yet done.

## Python move step 3 — distress-pose classifier, shadow only (branch `feat/distress-classifier`, 2026-12-13)

- Data: HaGRIDv2 `annotations.zip` (719 MB, sha256 ca27a177…a2d286, MediaPipe 21-point landmarks + subject ids, no images) in git-ignored `service/data/hagrid/`; license is HaGRID's CC BY-SA 4.0 style public license (commercial use not excluded; attribution + share-alike for adapted material), see `service/models/NOTICE.md`. Classes: palm/stop/stop_inverted → open-palm, four → thumb-folded, fist → closed-fist, everything else incl. no_gesture → other.
- Model: `service/models/distress_pose_mlp.json`, 42 → 32 ReLU → 4 softmax, 1,508 parameters, pure numpy, no handedness input; mirror + pixel-aspect augmentation. Pipeline: `python -m silentsos_service.distress.train_eval` (cache build in `distress/hagrid.py`). HaGRID splits are by subject; 2 users shared by train and test removed from train.
- Test (201,131 hands, 4,114 subjects), threshold 0.8: recall open-palm 0.991 / thumb-folded 0.995 / closed-fist 0.983; precision 0.926 / 0.973 / 0.962; any target pose on non-target hands 0.85% (no_gesture 3.7% as open-palm, call 0.08%, mute 0.08%). Mirror sides equal within 0.4 pt. Auto-labelled groups: target recall 0.966–0.991 by race, 0.989–0.992 by gender. Rule geometry alone on the same hands: recall 0.816 / 0.994 / 0.997 but 34% of non-target hands become a target pose (no_gesture 64%). Not apples to apples: live rules also use the MediaPipe classifier score. Latency per hand p50 0.056 ms (rule 0.073 ms).
- Wiring: `--distress-shadow` (off by default) runs a second CriticalSequenceMachine on classifier poses after the incident decision; reports `shadowDistress` in the state event and logs stage changes / would-confirm. Never creates, upgrades or blocks incidents (tested).
- Verification 2026-12-13: `pytest` 114 passed; `npm test` 73 passed; `npm run build` passed.
- Live check by Maksat 2026-12-13 00:55 (Intel MacBook Pro built-in camera, service mode, `--distress-shadow`, one short session, one person, one room): open palms classified open-palm at p 0.94–1.0; 4 brief `other` frames (p 0.52–0.73) while moving. Two critical sequences: the rules confirmed both (critical incidents 00:56:17 and 00:56:22, phone alerts delivered); the shadow classifier confirmed the second at the same frame (thumb-folded p 0.95, fist p 0.99) and missed the first (dropped to `other` p 0.52 just before the fist). No shadow confirmation without a real sequence. The shadow palm stage resets every ~1.5 s while a palm is held (the sequence machine's palm window), which is expected. Not a measurement: n = 2 sequences, the left/right hand split and the face-wave negatives were not logged separately.
- Second live session by Maksat 2026-12-13 00:59–01:03 (read from his terminal screenshots and `incidents.sqlite3`; phone alerts were still on, so 15 went to his phone): asked for 10 critical sequences per hand + 30 s of ordinary movement. Rules: 13 standard incidents (palm held ≥ 5 s) and 2 critical upgrades; shadow classifier: the same 2 critical confirmations at the same frame (thumb-folded p 0.85/0.94, fist p 0.99), no other thumb-folded stage, no false confirmation. In the first ~90 s (00:59:18–01:00:50) neither system confirmed anything; the classifier logged `other` p 0.95–1.0 three times where a thumb tuck was probably attempted. Combined over both sessions: rules confirmed 4 critical sequences, the classifier 3 of those 4, neither confirmed anything else. Most requested repeats were not completed by either system, so no per-hand miss rate can be computed from this; whether that is execution (palm held 5 s first, thumb tuck shape) or a too-strict sequence window is not known.
- Camera fix found during that check (48848b1, committed on `feat/risk-score`, which was checked out at the time): the built-in FaceTime HD camera delivered 0 frames on the worker thread after CAP_PROP_FRAME_WIDTH/HEIGHT/FPS were set (probe: frames in 0.8 s without them; the iPhone Continuity camera was unaffected). The service now leaves the camera at its native mode and downscales frames in software to fit 640×480. `pytest` 173 passed after the fix.
- Still not verified: distance, lighting, other people's hands, gloves; HaGRID is frontal near-camera stills, so the small-room/CCTV domain gap is unmeasured. No change to alarm behaviour.

## Python move step 4 — offline audio events, advisory only (branch `feat/audio-events`, 2026-12-13)

- `service/silentsos_service/audio/`: YAMNet (`service/models/yamnet.tflite`, 4.1 MB, Apache-2.0, sha256 4d8b4a53…4c584faf) via the MediaPipe Audio Classifier already in the venv (no new dependency). Groups: gunshot (incl. Explosion/Boom), glass, impact, scream, crying. 0.975 s windows, hop 0.4875 s; one window above threshold fires (crying needs two), then release + 10 s refractory per group; monotonic time, gap reset, bounded buffer (< 1 window), cleared on stop. Only group/score/label/time leave the module; no audio stored, no speech recognition.
- Wiring: `--audio-file WAV` (replay) or `--audio-mic` (OFF by default; needs optional `sounddevice` + macOS Microphone permission); the engine adds an `audio` snapshot to state events and never lets it create, upgrade or block incidents (tested). Guide: `docs/audio-events.md`.
- Evaluation (`python -m silentsos_service.audio.evaluate`, `service/models/audio_metrics.json`): ESC-50, UrbanSound8K (1,087 clips + 315 gunshots via the HF copy), Nonspeech7k test, LibriSpeech test-clean in git-ignored `service/data/audio/` (~2.2 GB downloaded, after Maksat's "up to 3 GB" answer on the coordinator's card). Thresholds picked on dev (≤ 3 false events/h), reported on test (4.4 h negatives): gunshot thr 0.7 recall 0.45 / precision 0.88 / 1.8 FA/h (thr 0.5: recall 0.88, 3.9 FA/h); precision is event-level, FA/h exclude look-alike clips (fireworks, thunder for gunshot); glass 0.15 → 0.81 / 0.62 / 1.6; scream 0.15 → 0.73 / 0.61 / 1.1 (26 clips); crying 0.15 → 0.74 / 0.86 / 2.5; impact recall unmeasured (no labelled positives), 1.35 FA/h. Zero false events on 2.7 h of speech. Runtime: 4.7 ms per window (p95 5.3), ~1 % of one core, +6–9 MB in the running service; earliest event 0.975 s after onset.
- Not verified: any real room or microphone (domain gap: close-mic clean clips vs a small warehouse with reverb, forklifts, pallets); impact recall; screams beyond 26 clips.
- Needs Maksat: decide whether a microphone may be used at all where the system will run (Italy: GDPR + Statuto dei lavoratori art. 4); if yes, `pip install sounddevice`, grant Microphone to Terminal, and a room test (play dataset clips through a speaker, own impact/scream recordings with consent).

## Python move step 5 — advisory risk score R(t) (branch `feat/risk-score`, off `feat/audio-events`, 2026-12-13)

- `service/silentsos_service/risk/score.py` (stdlib only): channels gesture (palm progress × 0.6, critical stage, shadow stage × 0.6, latched confirmations decaying τ 10 s), audio (group weight × score, τ 8 s, halved without a person seen in 3 s), presence; R = 1 − (1 − 0.9 g)(1 − 0.6 a) + corroboration bonus within 10 s; levels watch 0.3 / alert 0.6 / critical 0.85 with 1.5 s dwell, 0.1 hysteresis, 2 s release; hard floors (palm confirmed ≥ 2, critical confirmed = 3); caps (no gesture → ≤ 1, score-only level 3 only while the critical sequence is in progress). All numbers in `RiskConfig` (JSON save/load). Hand-set, not fitted. Guide: `docs/risk-score.md`.
- Wiring: `--risk-score [config.json]`, off by default; computed after the incident decision; `risk` field in state events; identical incidents with and without it (tested); audio events de-duplicated by `seq`.
- Simulation (`python -m silentsos_service.risk.simulate`, `service/models/risk_sim_metrics.json`, 8 h per benign scenario, audio false events at the rates measured in step 4 × 1/5/20): 0 alert and 0 critical entries per hour in every benign scenario; watch 2.4/h (office) to 39/h (noisy warehouse ×20). Latency: palm 5 s → alert at 5.0 s (from the rule), critical sequence → 3 at 2.0 s, glass + held thumb tuck → alert at 3.0 s, gunshot alone stays at watch.
- Opus review of steps 4–5 found 8 issues (mic could stay open on a start/stop race, same-window audio events dropped, score-only level 3, corroboration window ineffective, mixed-unit precision, FA hours incl. look-alike clips, cap not applied while holding, stale audio thread); all fixed with tests.
- Verification 2026-12-13 on `feat/risk-score`: `pytest` 171 passed; `npm test` 73 passed; `npm run build` passed. On `feat/audio-events` alone: `pytest` 143 passed.
- Not verified: anything live; benign scenarios are assumptions, not recordings. Needs Maksat: ≥ 30 recorded "normal life" sessions and labelled signals (review §5) before weights/thresholds can be fitted; decide whether the score should ever drive notifications (today it never does).
- Follow-up 2026-12-13 ~01:15: Maksat allowed the microphone on his Mac for testing only (workplace use decided later). Added `python -m silentsos_service.audio.listen --mic|--file` (audio only, no camera), a main-thread microphone check for `--audio-mic` (macOS permission prompt; detects digital silence from a denied grant), device-rate capture (48 kHz, MediaPipe resamples), optional `service/requirements-audio.txt` (sounddevice 0.5.6, MIT; installed in the venv). `pytest` 175 passed. The microphone was not opened by me; live check steps in `docs/audio-events.md` — needs Maksat.
