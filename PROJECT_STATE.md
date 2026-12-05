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

- `npm test`: passed, 14 tests across 2 files on 2026-12-05.
- `npm run build`: passed with Vite 8.4.1 on 2026-12-05.
- Local dev server: index, model (8,373,440 bytes), and WASM (14,936,533 bytes) each returned HTTP 200.
- Browser UI automation: not available in this environment.
- User physical test before Mission 01.1 verified real webcam/model inference at 9.2–9.4 FPS and 47–50 ms latency on an Intel MacBook 2019.
- Post-fix physical confirmation and incident generation: not yet verified; requires the manual procedure in `README.md`.

## Blockers

- No implementation blocker. Post-fix temporal confirmation and incident generation remain physically unverified.

## Next steps

- Perform the post-fix physical webcam verification in `README.md` and calibrate only if diagnostics provide evidence.
- Optional next mission: add a local VLM behind an independent adapter; do not make core detection depend on it.

## Mission 02 gates

- Gate A — complete: `qwen3.5:0.8b` locally processed a visible 384×233 JPEG and returned schema-valid JSON. Measured wall time 5,340 ms, Ollama total duration 5,230 ms, 129 prompt tokens, and 54 output tokens. Thinking was disabled and output was bounded to 160 tokens.
- Gate B — complete: a narrow Vite middleware route analyzes one 384 px confirmation JPEG with `qwen3.5:0.8b`. The live gateway test returned validated observations in 9,509 ms with 136 prompt tokens and 71 output tokens. Invalid image input returned HTTP 400 and an unrecognized proxy path returned HTTP 404. Incidents are created and rendered before frame capture or the single-concurrency VLM queue runs; Pending, Analyzing, Completed, Failed, and Unavailable states are independent of dispatch.
- Gate C — complete in automated coverage: inference uses the unmirrored video; only the CSS preview is mirrored. There is no left/right-specific threshold or state-machine branch. Mirrored left/right observations accumulate identically and each confirm once at five seconds. Wrist geometry tolerates close-range handedness-label flicker while a spatially distinct opposite hand resets validation. Raw handedness is now visible in diagnostics. The reported slower physical left-hand recognition appears model/pose-confidence related; no evidence justified globally lowering thresholds or adding a landmark fallback.
- Gate D — deferred until A–C are stable: optional consent-based video evidence.
- Gate E — deferred with video/frame buffering.
