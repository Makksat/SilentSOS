# Decisions

Format and rules: `.claude/skills/project-memory/SKILL.md`. Newest at the bottom.

## D-20261212-1: Claude Code tooling for SilentSOS
Context: Maksat asked for superpowers, planning-with-files and three custom skills.
Decision: superpowers from claude-plugins-official; planning-with-files from its own marketplace pinned to 0873f1d; custom skills anti-loop-guard, model-routing, project-memory in .claude/skills; session model opusplan with Haiku/Sonnet/Opus subagents.
Rejected: vendoring plugin skills into .claude/skills (loses their hooks and updates); a CLAUDE.md file (would stop Claude Code reading AGENTS.md).
Status: active. Refs: .claude/settings.json

## D-20261212-1: an in-progress critical sequence never cancels the open-palm countdown
Context: thumb jitter near the 0.95 fold threshold put the critical machine in `thumb-folded`, which overrode and reset the standard countdown (18% max progress in regression).  Decision: only `completed` sets `overridesStandard`; critical confirmation upgrades the standard incident.  Rejected: thumb hysteresis and mirrored inference frame, deferred until physical calibration traces show they are needed.
Status: active   Refs: src/criticalSequence.ts, src/recognitionPipeline.test.ts, PROJECT_STATE.md Mission 05 checkpoint B

## D-20261212-2: standard request accepts any open palm held five seconds
Context: a flat left palm (thumb against the fingers) scored 0.53–0.59 and read as `thumb-folded`, so it never started the countdown.  Decision (user): four extended fingers count for the standard path regardless of thumb; critical sequence still requires thumb position.  Rejected: lowering the 70% classifier threshold globally.
Status: active   Refs: src/recognitionPipeline.ts, PROJECT_STATE.md Mission 05 checkpoint D

## D-20261212-3: local VLM removed from the browser app
Context: review `reports/vlm-decision.md` found it slow on CPU, usually unavailable, advisory-only text and never in the alert path.  Decision (user, 2026-12-12): remove the Ollama gateway, client, single-frame and temporal reports and their UI; keep consent-based still-frame evidence.  Rejected: keeping it disabled in code during the Python move.
Restore: last committed version `git checkout faf90d5 -- viteOllamaPlugin.ts vite.config.ts src/localIntelligence.ts src/localIntelligence.test.ts src/incidentPresentation.ts scripts/`; the newer uncommitted contract work is in `refs/backup/pre-vlm-removal-20261212`.
Status: active   Refs: PROJECT_STATE.md Mission 05 checkpoint F

## D-20261212-4: Python core service on a stdlib-heavy, minimal stack
Context: step 1 of the Python move (reports/silentsos-ideas-architecture-review.md §9).  Decision: `service/` on Python 3.11, mediapipe 0.10.21 (newest Intel-Mac wheel) installed with `--no-deps` (no jax/sentencepiece), OpenCV, `websockets` for WS + read-only HTTP, stdlib sqlite3; UI is opt-in via `?source=service`, browser mode unchanged; parity proven by a TS-generated golden trace replayed in pytest.
Rejected: FastAPI/aiohttp (more deps, not needed yet); rewriting the UI; porting consent evidence and calibration now (stay browser-only).
Status: active   Refs: service/README.md, parity/pipelineGolden.test.ts, PROJECT_STATE.md step 1

## D-20261212-5: AGENTS.md local-first rule reworded for the Python service
Context: the service processes frames outside the browser.  Decision: frames/landmarks "never leave the device"; the loopback-only `service/` is the one allowed backend; browser-only mode must keep working.
Rejected: keeping "never leave the browser" (contradicts the approved step 1).  Status: active (user approval 2026-12-12 23:11).  Refs: AGENTS.md, service/

## D-20261212-6: phone alerts through a self-hosted ntfy, stdlib HTTP
Context: Maksat is the operator and wants alerts on his phone; no third-party cloud for alert content; future police/ambulance call only after human confirmation.  Decision: `NtfyNotifier` behind the existing notifier interface using `urllib` (no new dependency), off by default, metadata-only payload, async worker so alerts never wait on the network; ntfy server v2.38.4 runs in Docker on the Mac (not supported natively on macOS) with `auth-default-access: deny-all`; outside access only through a VPN (Tailscale or WireGuard), never a port forward.  iPhone instant delivery needs `upstream-base-url: https://ntfy.sh`, which sends only a message id and topic hash; left commented out; Maksat chose to keep it off for now (2026-12-12).
Rejected: ntfy.sh public server, Telegram/Pushover/FCM direct (content through a third party); requests/httpx (stdlib suffices); any call/SMS to emergency services (dispatch stays simulated).
Status: active   Refs: docs/phone-alerts.md, service/silentsos_service/notifier.py, PROJECT_STATE.md step 2

## D-20261213-1: distress-pose classifier trained on HaGRIDv2 landmarks, shadow only
Context: step 2 of the review (Signal for Help / critical sequence on both hands); Maksat prefers public data over recording people.  Decision: per-frame 4-class pose classifier (open-palm, thumb-folded = HaGRID "four", closed-fist, other) on HaGRIDv2's MediaPipe landmarks, numpy MLP (1.5k params), mirror augmentation instead of a handedness input; the existing CriticalSequenceMachine supplies order and timing. Runs only as `--distress-shadow`, after the incident decision, never alerting.
Rejected: Roboflow "Signal for Help" sets (tiny, images only, NC or unstated licenses); downloading HaGRID images (not needed, 100+ GB); sequence models (GRU/1D-CNN) before per-frame poses are proven live; scikit-learn (numpy suffices); replacing the rules now (needs live evidence and Maksat's decision).
Status: active   Refs: service/silentsos_service/distress/, service/models/, PROJECT_STATE.md step 3

## D-20261213-2: YAMNet audio events as an advisory signal, microphone off by default
Context: review idea 5 / step 4; workplace audio is legally sensitive in Italy.  Decision: pretrained YAMNet TFLite through MediaPipe (already a dependency, 4.1 MB, Apache-2.0), label groups + per-group thresholds chosen on public dev data (≤ 3 FA/h, since audio alone only reaches "watch" in the risk score); gunshot and explosion merged (YAMNet labels real shots "Explosion"); single-window events for impulsive sounds. Evaluated on ESC-50/UrbanSound8K/Nonspeech7k/LibriSpeech, never trained on them. `--audio-mic` exists but is off; sounddevice not added to the lock file.
Rejected: fine-tuning a head now (no in-room data; NC datasets); PANNs/EfficientAT (bigger, extra deps); any audio storage or speech content; audio as a standalone alarm.
Status: active   Refs: service/silentsos_service/audio/, docs/audio-events.md, PROJECT_STATE.md step 4

## D-20261213-3: advisory risk score with hand-set weights and simulation-only validation
Context: review §5 asks for R(t) over gesture, audio, weapon, pose; only gesture, audio and presence exist now.  Decision: probabilistic-OR fusion with decay, corroboration bonus, dwell/hysteresis, hard floors from the deterministic rules, and caps (audio alone ≤ watch; score-only critical only during the critical sequence); off by default, reported only, never notifies. Validated on seeded synthetic scenarios using the audio false-event rates measured on public data.
Rejected: fitting weights by logistic regression now (no recorded sessions); letting the score trigger notifications or incidents; weapon/pose channels (not built).
Status: active   Refs: service/silentsos_service/risk/, docs/risk-score.md, PROJECT_STATE.md step 5

## D-20261213-4: opt-in session recording of hand landmarks to measure per-hand miss rates
Context: two live shadow sessions gave too few completed sequences to compute a miss rate, and the log alone cannot say why attempts failed. Maksat approved recording gesture labels and hand landmarks on 2026-12-13 ("да, чтоб трекать прогресс").  Decision: `--record-session` (off by default) writes one JSONL per Start..Stop to git-ignored `service/data/sessions/`: wall/monotonic time, rule pipeline state, shadow output, 21 landmarks rounded to 4 decimals; no images, no audio; capped at 120k lines per file; written after the incident decision and failure-isolated. `session_protocol` speaks timed cues (right hand ×10, pause, left hand ×10, 30 s ordinary movement); `session_report` turns recording + cues into per-hand miss rates, false confirmations and where misses stopped. Delete with `session_report --delete-all`. AGENTS.md carries this as the only exception to "never persist landmarks".
Rejected: recording video (not needed, far more sensitive); recording always-on; pushing recordings to git or any server.
Status: active   Refs: service/silentsos_service/session_log.py, session_protocol.py, session_report.py

