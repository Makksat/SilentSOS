# SilentSOS project rules

- Keep the product local-first: camera frames and derived landmarks never leave the browser.
- Never connect to or imply connection to real emergency services. Dispatch is always simulated.
- Preserve the small Vite + TypeScript + plain CSS architecture. Do not add a framework or backend.
- Keep gesture timing deterministic and covered by focused unit tests.
- Use monotonic time for inference and validation. Never merge validation across stale frames or hand changes.
- Require a genuine gesture release before rearming an incident.
- Store incident metadata only. Never record or persist images, video, landmarks, or biometric data.
- Keep MediaPipe WASM and model files in `public/`; runtime CDN dependencies are prohibited.
- Treat local VLM support as a future optional adapter. The core workflow must not depend on it.
- Before handoff, run `npm test` and `npm run build`, and record truthful results in `PROJECT_STATE.md`.
