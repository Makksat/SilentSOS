"""Send one test phone alert with the service's ntfy settings, then exit.

    .venv/bin/python -m silentsos_service.notify_test [--config PATH]

Uses the same config as the service (service/data/notify.json and the
SILENTSOS_NTFY_URL / _TOPIC / _TOKEN environment variables). The message is
marked as a test and carries no camera data.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .incidents import LOCATION_LABEL
from .notifier import (
    DEFAULT_CONFIG_PATH,
    IncidentNotification,
    NtfyConfigError,
    NtfyDeliveryError,
    load_ntfy_config,
    send_ntfy,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--level", choices=("standard", "critical"), default="standard")
    args = parser.parse_args(argv)
    try:
        config = load_ntfy_config(args.config)
    except NtfyConfigError as exc:
        print(f"Bad ntfy config: {exc}", file=sys.stderr)
        return 2
    if config is None:
        print(f"Phone alerts are off: set url and topic in {args.config} or SILENTSOS_NTFY_URL/_TOPIC.", file=sys.stderr)
        return 2
    now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    notification = IncidentNotification(
        incident_id=f"test-{uuid.uuid4()}", change="test", level=args.level,
        trigger="manual", location=LOCATION_LABEL, timestamp=now,
    )
    try:
        status = send_ntfy(config, notification)
    except NtfyDeliveryError as exc:
        print(f"FAILED to reach {config.describe()}: {exc.args[0]}", file=sys.stderr)
        return 1
    print(f"OK: HTTP {status} from {config.describe()}. Check your phone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
