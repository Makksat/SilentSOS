# SilentSOS

SilentSOS is a supervised, local-only assistance prototype. It uses a real webcam and MediaPipe Gesture Recognizer to create a simulated assistance incident after a five-second sustained open-palm gesture.

## Run

Requirements: Node.js 20.19+ and a browser with webcam support.

```bash
npm install
npm run dev
```

Open the printed `http://127.0.0.1:5173` URL, select **Start monitoring**, allow camera access, and hold one open palm in view for five seconds.

## Verify

```bash
npm test
npm run build
npm run preview
```

### Physical camera check

1. Open the local URL in Chrome, Edge, or Safari and allow camera access.
2. Confirm the preview is live and the FPS and latency fields show measured values.
3. Hold one open palm in frame for five seconds; confirm exactly one simulated incident appears.
4. Keep holding the gesture; confirm no duplicate appears. Lower the hand for at least 300 ms, then repeat to confirm rearming.
5. Use **Acknowledge**, **Resolve**, and **Stop**; confirm the status updates and the camera activity indicator turns off.

This procedure requires a person and physical webcam. Automated tests do not claim to validate camera hardware or measured inference performance.

The model and WebAssembly runtime are served from `public/models` and `public/wasm`; no runtime CDN is used. Video is processed in the browser and is never recorded, uploaded, or stored. Only simulated incident metadata is kept in `localStorage`.

This hackathon prototype is not a certified emergency detection system and never contacts real emergency services.
