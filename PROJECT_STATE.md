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

- `npm test`: passed, 22 tests across 4 files on 2026-12-05.
- `npm run build`: passed with Vite 8.4.1 on 2026-12-05.
- Local dev server: index, model (8,373,440 bytes), and WASM (14,936,533 bytes) each returned HTTP 200.
- Browser UI automation: not available in this environment.
- User physical testing verified post-fix open-palm confirmation at 5.0 seconds, successful incident creation, 9.2–9.6 FPS, and 47–52 ms inference latency on an Intel MacBook 2019.

## Blockers

- No core implementation blocker. Confirmation-frame VLM display and the optional frame-evidence fallback remain physically unverified in the browser.

## Next steps

- Perform the Mission 02 physical checks in `README.md`, especially confirmation-frame observations and opt-in frame cleanup.
- Calibrate left-hand recognition only if raw/smoothed confidence and handedness diagnostics provide evidence.

## Mission 02 gates

- Gate A — complete: `qwen3.5:0.8b` locally processed a visible 384×233 JPEG and returned schema-valid JSON. Measured wall time 5,340 ms, Ollama total duration 5,230 ms, 129 prompt tokens, and 54 output tokens. Thinking was disabled and output was bounded to 160 tokens.
- Gate B — complete: a narrow Vite middleware route analyzes one 384 px confirmation JPEG with `qwen3.5:0.8b`. The live gateway test returned validated observations in 9,509 ms with 136 prompt tokens and 71 output tokens. Invalid image input returned HTTP 400 and an unrecognized proxy path returned HTTP 404. Incidents are created and rendered before frame capture or the single-concurrency VLM queue runs; Pending, Analyzing, Completed, Failed, and Unavailable states are independent of dispatch.
- Gate C — complete in automated coverage: inference uses the unmirrored video; only the CSS preview is mirrored. There is no left/right-specific threshold or state-machine branch. Mirrored left/right observations accumulate identically and each confirm once at five seconds. Wrist geometry tolerates close-range handedness-label flicker while a spatially distinct opposite hand resets validation. Raw handedness is now visible in diagnostics. The reported slower physical left-hand recognition appears model/pose-confidence related; no evidence justified globally lowering thresholds or adding a landmark fallback.
- Gate D — playable video not implemented because browser playback could not be verified reliably. A clearly labeled, disabled-by-default timestamped still-frame fallback is implemented instead: 1 FPS, up to 20 seconds pre-event plus 15 seconds post-event, memory-only, no audio, maximum three retained incidents, ten-minute cleanup, explicit per-frame download and deletion, and cleanup on consent withdrawal, stop, or reload. Automated buffer tests pass; physical browser verification remains required.
- Gate E — deferred. The working single-frame VLM path remains bounded and stable; no claim of temporal understanding is made.

## Mission 03 gates

- Gate A — complete in automated regression: the existing five-second standard assistance path remains operational.
- Gate B — complete in automated coverage, physical verification pending: a landmark supplementary classifier uses 3D joint angles and palm-normalized distances for four finger states and thumb position. Strong geometry can support weak/`None` canned open-palm output, but never overrides a confident contradictory gesture. Mirrored and scaled hands classify symmetrically; Victory and incomplete landmarks remain non-confirming.
- Gate C — sequence core complete in tests, interface wiring pending: stable ordered open-palm → thumb-folded → closed-fist stages are required on the same hand within eight seconds. A standalone closed fist, wrong order, timeout, stale frames, uncertainty, or hand change cannot confirm critical assistance.
- Gates D–F — pending.
