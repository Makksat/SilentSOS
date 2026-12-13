# SilentSOS project rules

- Keep the product local-first: camera frames and derived landmarks never leave the device. In browser mode they stay in the browser; the optional Python service in `service/` processes them in one local process bound to 127.0.0.1 and never persists or sends them anywhere.
- Never connect to or imply connection to real emergency services. Dispatch is always simulated.
- Preserve the small Vite + TypeScript + plain CSS architecture for the UI. Do not add a UI framework. The only backend is the optional loopback-only Python service in `service/`; the browser-only mode must keep working without it.
- Keep gesture timing deterministic and covered by focused unit tests.
- Use monotonic time for inference and validation. Never merge validation across stale frames or hand changes.
- Require a genuine gesture release before rearming an incident.
- Store incident metadata and AI-generated text only. Optional evidence requires explicit consent, remains bounded in memory, and must be cleared on withdrawal, stop, reload, expiry, or deletion. Never persist landmarks or biometric data, except the opt-in `--record-session` measurement recordings (D-20261213-4): off by default, local git-ignored `service/data/sessions/`, landmarks and gesture state only, never images or audio, never committed or sent anywhere.
- Keep MediaPipe WASM and model files in `public/`; runtime CDN dependencies are prohibited.
- Local VLM contextual analysis was removed on 2026-12-12 (see `docs/project-memory/DECISIONS.md`). Any future model beyond gesture recognition must stay optional and serialized, and alerts must never depend on its availability or output.
- Critical assistance remains experimental until physically accepted with both hands. Never present geometry as proof of danger or a trapped thumb.
- Before handoff, run `npm test` and `npm run build`, and record truthful results in `PROJECT_STATE.md`.
