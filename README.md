# SilentSOS v1.0

SilentSOS is a supervised, local-only assistance prototype. It uses a real webcam and MediaPipe Gesture Recognizer to create a simulated assistance incident after a five-second sustained open-palm gesture.

Two application-defined assistance levels are supported:

- **Standard:** an open palm with five seconds of validated evidence.
- **Critical (experimental):** a stable same-hand sequence of open palm, thumb folded toward the palm while other fingers remain extended, then fingers closed. This is a high-priority application notification—not proof of danger—and never contacts emergency services. It is not physically accepted in the final release.

MediaPipe canned classifications remain primary. A conservative landmark classifier can supplement weak open-palm output only when four finger joint-angle and normalized-distance checks agree and no confident contradictory gesture is present.

## Run

Requirements: Node.js 20.19+, Ollama 0.30+ for optional local intelligence, and a browser with webcam support.

```bash
npm install
ollama serve
npm run dev
```

If Ollama is already running, omit `ollama serve`. Confirm that `qwen3.5:0.8b` is installed with `ollama list`. No internet connection is needed at runtime after npm dependencies, MediaPipe assets, and the Ollama model are installed locally.

Open the printed `http://127.0.0.1:5173` URL, select **Start monitoring**, allow camera access, and hold one open palm in view until five seconds of validated evidence has accumulated.

When local Ollama is running with `qwen3.5:0.8b` or `qwen3-vl:2b-instruct`, SilentSOS analyzes one resized confirmation frame through the narrow `/api/vlm/analyze` development route. The alert is created first and remains fully operational when Ollama is stopped or unavailable. Images are never sent to a cloud service or persisted.

With evidence consent enabled, three to five chronological frames are analyzed after post-event collection through one queued local request. Output is limited to observable before/during/after context and explicitly excludes unsupported motion, demographics, identity, emotional or medical diagnosis, danger, criminal activity, and intent claims. Sparse frames are never represented as continuous understanding.

Optional incident evidence is disabled by default. When explicitly enabled, the browser keeps a bounded 1 FPS still-frame buffer in memory and shows available pre/post-event frames. This is a timestamped frame fallback, not recorded video; it requests no microphone and clears frames on deletion, consent withdrawal, monitoring stop, reload, retention expiry, or capacity eviction. Genuine playable incident video is not included in v1.0 because a reliable pre/post clip could not be physically verified.

## Architecture and privacy

- Continuous local MediaPipe CPU gesture inference at approximately 10 FPS.
- Deterministic temporal state machines create alerts independently of AI.
- Event-triggered Ollama requests use one serialized local queue and bounded resized frames.
- No cloud service, microphone, authentication, database, or real emergency integration.
- Incident evidence is consent-based, memory-bounded, and never written to localStorage.
- Dispatch is always simulated.

## Verify

```bash
npm test
npm run build
npm run preview
```

The local VLM gateway is available with `npm run dev`. `npm run preview` verifies the static production build only and reports local intelligence as unavailable.

### Physical camera check

1. Open the local URL in Chrome, Edge, or Safari and allow camera access.
2. Confirm the preview appears before local recognition finishes loading, then verify the FPS and latency fields show measured values.
3. Select **Fullscreen** and confirm the uncropped preview, Start/Stop, fullscreen, and evidence-consent controls remain accessible; exit fullscreen with the same control or `Esc`.
4. Expand **Runtime diagnostics**. Hold one open palm steady and confirm raw confidence, smoothed confidence, hand continuity, and validated evidence update.
5. Confirm exactly one simulated incident appears after 5.0 seconds of validated evidence. Brief confidence drops may pause the evidence timer, so wall time can be slightly longer.
6. Keep holding the gesture and confirm no duplicate appears. Lower the hand for at least 500 ms, then repeat to confirm rearming.
7. Show a closed fist during a new validation and confirm progress resets with `conflicting-gesture`. Use **Acknowledge**, **Resolve**, and **Stop**; confirm the status updates and camera indicator turns off.
8. With Ollama running, confirm the incident moves through **Pending**, **Analyzing**, then **Completed**, and displays a real model name, latency, token counts, and one analyzed frame. Repeat with Ollama stopped and confirm the incident still appears immediately with **Unavailable** intelligence.
9. Optionally enable still-frame evidence before monitoring. After an incident, wait 15 seconds and confirm the gallery is explicitly labeled as still frames—not video—then test frame download and deletion. Confirm disabling consent or stopping monitoring clears temporary frames.
10. Test both hands while watching **Geometric pose** and **Classifier agreement**. Confirm an unrelated two-finger gesture and ordinary closed fist do not advance standard validation.
11. For experimental critical assistance, hold an open palm until **Open palm registered**, fold the thumb naturally across the palm while keeping four fingers extended until **Thumb folded**, then close the fingers within ten seconds. Each stage needs roughly 250 ms of stable evidence; uncertainty up to 700 ms is tolerated. Confirm a red critical incident is created. If a recent standard incident already exists, confirm it is upgraded instead of duplicated.
12. With evidence consent enabled, wait for post-event collection and confirm temporal analysis shows actual sampled-frame count, timestamps-derived ordering, model latency, and tokens.

This procedure requires a person and physical webcam. Automated tests do not claim to validate camera hardware or measured inference performance.

The model and WebAssembly runtime are served from `public/models` and `public/wasm`; no runtime CDN is used. Video is processed in the browser and is never uploaded or continuously recorded. Optional still-frame evidence remains memory-only. Only simulated incident metadata and AI-generated text observations are kept in `localStorage`.

This hackathon prototype is not a certified emergency detection system and never contacts real emergency services.

Measured temporal-efficiency results and reproduction commands are in [`benchmarks/README.md`](benchmarks/README.md). Final acceptance status is in [`RESULTS.md`](RESULTS.md). New critical-sequence behavior remains physically unverified until the camera procedure above is completed.

## Roadmap

Future work includes diverse real gesture training data, configurable accessibility gestures, authorized caregiver notifications, multiple cameras, desktop/mobile packaging, low-cost edge devices, multilingual support, stronger local multimodal models, secure encrypted archives, human-in-the-loop escalation, and formal accessibility, privacy, and reliability studies.
