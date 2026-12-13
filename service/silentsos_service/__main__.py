"""Run the local service:  python -m silentsos_service [--camera 0 | --video FILE]."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from .capture import CameraSource, VideoFileSource, check_camera_access
from .engine import Engine
from .incidents import IncidentStore
from .notifier import DEFAULT_CONFIG_PATH, FanoutNotifier, LogNotifier, NtfyConfigError, NtfyNotifier, load_ntfy_config
from .recognizer import DEFAULT_MODEL_PATH, GestureRecognizer
from .server import DEFAULT_ORIGINS, Service

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "incidents.sqlite3"


def main() -> None:
    parser = argparse.ArgumentParser(description="SilentSOS local core service (127.0.0.1 only, simulated dispatch)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    source.add_argument("--video", help="replay a recorded video file instead of the camera")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite incident log (metadata only)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--origin", action="append", help="extra allowed browser origin for /ws")
    parser.add_argument("--autostart", action="store_true", help="start monitoring immediately")
    parser.add_argument(
        "--notify-config", type=Path, default=DEFAULT_CONFIG_PATH,
        help="optional JSON with ntfy url/topic/token for phone alerts (env SILENTSOS_NTFY_* override; off if unset)",
    )
    parser.add_argument(
        "--distress-shadow", nargs="?", const="default", metavar="MODEL_JSON",
        help="EXPERIMENTAL: run the learned pose classifier as a shadow signal (reports only, never alerts)",
    )
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument(
        "--audio-file", type=Path, metavar="WAV",
        help="EXPERIMENTAL: replay a WAV file through the audio event detector (advisory only, never alerts)",
    )
    audio.add_argument(
        "--audio-mic", action="store_true",
        help="EXPERIMENTAL, OFF by default: listen to the microphone for audio events (advisory only; audio is "
             "never stored). Check the legal basis first (workplace audio); needs 'sounddevice' and macOS "
             "Microphone permission for the terminal app",
    )
    parser.add_argument(
        "--risk-score", nargs="?", const="default", metavar="CONFIG_JSON",
        help="EXPERIMENTAL: compute the advisory risk score R(t) from gesture, audio and presence "
             "(reported only; alarms still come only from the deterministic rules)",
    )
    parser.add_argument(
        "--record-session", nargs="?", const="default", metavar="DIR",
        help="OFF by default: write hand landmarks + pipeline/shadow state per inference to JSONL "
             "(service/data/sessions, local only, no images) to measure miss rates",
    )
    parser.add_argument("--audio-device", help="microphone device name or index for --audio-mic")
    parser.add_argument("--skip-camera-check", action="store_true", help="do not open the camera once at startup")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log = logging.getLogger("silentsos")
    if not args.video and not args.skip_camera_check:
        # Main thread on purpose: this is where macOS can show the permission prompt.
        log.info("Checking camera %d access (the camera light turns on for a moment)...", args.camera)
        problem = check_camera_access(args.camera)
        if problem:
            log.error("CAMERA NOT AVAILABLE: %s", problem)
        else:
            log.info("Camera %d OK", args.camera)
    notifier = FanoutNotifier([LogNotifier()])
    try:
        ntfy_config = load_ntfy_config(args.notify_config)
    except NtfyConfigError as exc:
        # Monitoring and the local alarm still run; only the phone push is off.
        log.error("PHONE ALERTS OFF, bad ntfy config: %s", exc)
        ntfy_config = None
    if ntfy_config:
        notifier.notifiers.append(NtfyNotifier(ntfy_config))
        log.info("Phone alerts ON via ntfy: %s", ntfy_config.describe())
    else:
        log.info("Phone alerts off (no ntfy url/topic configured)")
    incidents = IncidentStore(args.db, notifier=notifier)
    recognizer = GestureRecognizer(args.model)
    shadow = None
    if args.distress_shadow:
        from .distress.shadow import DEFAULT_MODEL, ShadowDistress

        path = DEFAULT_MODEL if args.distress_shadow == "default" else Path(args.distress_shadow)
        shadow = ShadowDistress.from_file(path)
        log.info("EXPERIMENTAL shadow distress classifier ON (%s); alerts still come only from the rules", path.name)

    audio_monitor = None
    if args.audio_file or args.audio_mic:
        from .audio.detector import DetectorConfig
        from .audio.monitor import AudioMonitor
        from .audio.source import WavFileAudioSource, open_microphone
        from .audio.yamnet import YamnetClassifier, load_thresholds

        if args.audio_mic:
            from .audio.source import check_microphone

            device = int(args.audio_device) if args.audio_device and args.audio_device.isdigit() else args.audio_device
            # Main thread on purpose: this is where macOS can show the microphone permission prompt.
            problem = check_microphone(device)
            if problem:
                log.error("MICROPHONE NOT AVAILABLE (video monitoring continues): %s", problem)
            audio_factory = lambda: open_microphone(enabled=True, device=device)  # noqa: E731
            label = "microphone"
            log.warning("EXPERIMENTAL microphone audio events ON (advisory only, audio kept in memory, never stored)")
        else:
            audio_factory = lambda: WavFileAudioSource(args.audio_file, realtime=True)  # noqa: E731
            label = "file"
            log.info("EXPERIMENTAL audio events from %s (advisory only)", args.audio_file.name)
        audio_monitor = AudioMonitor(audio_factory, YamnetClassifier(),
                                     DetectorConfig(thresholds=load_thresholds()), label=label)

    risk = None
    if args.risk_score:
        from .risk.score import RiskConfig, RiskScorer

        risk = RiskScorer(RiskConfig() if args.risk_score == "default" else RiskConfig.load(Path(args.risk_score)))
        log.info("EXPERIMENTAL risk score ON (advisory only; alarms come only from the rules)")

    recorder = None
    if args.record_session:
        from .session_log import DEFAULT_DIR, SessionRecorder

        recorder = SessionRecorder(DEFAULT_DIR if args.record_session == "default" else Path(args.record_session))
        log.warning("SESSION RECORDING ON: landmarks and gesture state go to %s (local, no images)",
                    recorder.directory)

    def source_factory():
        return VideoFileSource(args.video, realtime=True) if args.video else CameraSource(args.camera)

    service = Service(
        engine_factory=lambda emit: Engine(recognizer, incidents, emit, shadow=shadow, audio=audio_monitor, risk=risk,
                                         recorder=recorder),
        source_factory=source_factory,
        incidents=incidents,
        allowed_origins=DEFAULT_ORIGINS + tuple(args.origin or ()),
    )
    if args.autostart:
        service.engine.start(source_factory())
    try:
        asyncio.run(service.serve(port=args.port))
    except KeyboardInterrupt:
        pass
    finally:
        if recorder is not None:
            recorder.close()
        recognizer.close()
        notifier.close()
        incidents.close()


if __name__ == "__main__":
    main()
