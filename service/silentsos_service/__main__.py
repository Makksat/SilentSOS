"""Run the local service:  python -m silentsos_service [--camera 0 | --video FILE]."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from .capture import CameraSource, VideoFileSource, check_camera_access
from .engine import Engine
from .incidents import IncidentStore
from .notifier import LogNotifier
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
    incidents = IncidentStore(args.db, notifier=LogNotifier())
    recognizer = GestureRecognizer(args.model)

    def source_factory():
        return VideoFileSource(args.video, realtime=True) if args.video else CameraSource(args.camera)

    service = Service(
        engine_factory=lambda emit: Engine(recognizer, incidents, emit),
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
        recognizer.close()
        incidents.close()


if __name__ == "__main__":
    main()
