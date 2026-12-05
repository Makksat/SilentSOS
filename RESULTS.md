# SilentSOS v1.0 results

Release date: 2026-12-05. Hardware: Intel MacBook 2019, Intel Core i7-8850H, 16 GB RAM, CPU-only inference.

## Acceptance status

| Capability | Status | Evidence |
| --- | --- | --- |
| Real webcam monitoring | Physically verified | MacBook webcam starts/stops and tracks are released. |
| Standard assistance, either hand | Physically verified | Five-second open palm creates one simulated incident; closed fist and Victory are rejected. |
| Incident acknowledge/resolve | Physically verified | Operator controls update status. |
| Local single-frame VLM | Physically verified | `qwen3.5:0.8b` runs through the application at 6.4–8.1 seconds in reported tests. |
| Still-frame evidence | Physically verified | One incident retained 26 frames over 25.4 seconds using approximately 352 KB. |
| Critical assistance | Experimental, automated only | Sequence tests pass; pre-release physical attempts failed before the Mission 04 correction. |
| Temporal operator report | Integration verified, physical acceptance failed | Controlled landscape test passed; real-incident descriptions were inaccurate/incomplete. Strict release validation now fails closed. |
| Playable incident video | Incomplete | Not implemented because reliable pre/post MediaRecorder playback/remuxing was not verified. |
| Offline/local processing | Architecture verified | Runtime assets and Ollama requests use local files/localhost; no cloud dependency is implemented. |

## Measured performance

- Gesture recognition: 8.8–9.6 FPS across reported physical sessions.
- Gesture inference latency: 47–52 ms in reported physical sessions.
- Local VLM: 6.4–8.1 seconds in physical application reports with `qwen3.5:0.8b`.
- Ollama loaded-model allocation during the controlled benchmark: 545 MB, 100% CPU.
- Recording CPU impact and gesture FPS during VLM execution: unavailable.

## Temporal efficiency benchmark

The preserved baseline used three identical 384×233 landscape frames, not a human interaction. Three individual requests took 47.486 seconds and 729 tokens. One three-image request took 11.840 seconds and 598 tokens: 75.1% lower wall time, 66.7% fewer requests, and 18.0% fewer tokens. See `benchmarks/` for exact methodology and raw values.

The final expanded schema comparison found:

- `qwen3.5:0.8b`: malformed at 240 output tokens; one 420-token retry failed semantic validation.
- `qwen3-vl:2b-instruct`: 168.639 seconds, 3,251 prompt tokens, 420 output tokens, invalid truncated JSON.

The release keeps `qwen3.5:0.8b` because it is substantially faster and previously produced validated bounded reports. Strict contextual failures are displayed rather than replaced with invented content.

## Automated verification

- 37 tests across seven files passed.
- TypeScript checking and the Vite production build passed.
- Tests cover standard timing, interruption, stale frames, hand changes, duplicate prevention, mirrored geometry, negative gestures, critical order/timeout/fist rejection, incident upgrade, evidence bounds/cleanup, VLM unavailability, malformed output, and structured temporal response validation.

## Safety and limitations

SilentSOS is a supervised prototype, not a certified emergency detector or dispatch service. Critical priority is application-defined and is not proof of danger. Landmark geometry cannot prove a thumb is trapped. AI observations are advisory and never create, suppress, cancel, or escalate alerts. Evidence is opt-in and memory-only. All dispatch is simulated.
