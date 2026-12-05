# SilentSOS

SilentSOS is a supervised, local-only assistance prototype. It uses a real webcam and MediaPipe Gesture Recognizer to create a simulated assistance incident after a five-second sustained open-palm gesture.

## Run

Requirements: Node.js 20.19+ and a browser with webcam support.

```bash
npm install
npm run dev
```

Open the printed `http://127.0.0.1:5173` URL, select **Start monitoring**, allow camera access, and hold one open palm in view until five seconds of validated evidence has accumulated.

When local Ollama is running with `qwen3.5:0.8b` or `qwen3-vl:2b-instruct`, SilentSOS analyzes one resized confirmation frame through the narrow `/api/vlm/analyze` development route. The alert is created first and remains fully operational when Ollama is stopped or unavailable. Images are never sent to a cloud service or persisted.

## Verify

```bash
npm test
npm run build
npm run preview
```

### Physical camera check

1. Open the local URL in Chrome, Edge, or Safari and allow camera access.
2. Confirm the preview is live and the FPS and latency fields show measured values.
3. Expand **Runtime diagnostics**. Hold one open palm steady and confirm raw confidence, smoothed confidence, hand continuity, and validated evidence update.
4. Confirm exactly one simulated incident appears after 5.0 seconds of validated evidence. Brief confidence drops may pause the evidence timer, so wall time can be slightly longer.
5. Keep holding the gesture and confirm no duplicate appears. Lower the hand for at least 500 ms, then repeat to confirm rearming.
6. Show a closed fist during a new validation and confirm progress resets with `conflicting-gesture`. Use **Acknowledge**, **Resolve**, and **Stop**; confirm the status updates and camera indicator turns off.

This procedure requires a person and physical webcam. Automated tests do not claim to validate camera hardware or measured inference performance.

The model and WebAssembly runtime are served from `public/models` and `public/wasm`; no runtime CDN is used. Video is processed in the browser and is never recorded, uploaded, or stored. Only simulated incident metadata is kept in `localStorage`.

This hackathon prototype is not a certified emergency detection system and never contacts real emergency services.
