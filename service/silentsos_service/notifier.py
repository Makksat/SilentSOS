"""Incident notifiers: local log and an optional self-hosted ntfy push.

A notifier receives incident metadata only (no frames, landmarks, images or
model text). Delivery is best effort and must never block, delay or decide an
alert: ``notify`` only enqueues, a background thread does the HTTP work.
Nothing here contacts emergency services; dispatch stays simulated.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Protocol

log = logging.getLogger("silentsos.notifier")


@dataclass(frozen=True)
class IncidentNotification:
    incident_id: str
    change: str  # "created" | "upgraded" | "test"
    level: str  # "standard" | "critical"
    trigger: str  # "gesture" | "manual"
    location: str
    timestamp: str  # ISO 8601 UTC


class Notifier(Protocol):
    def notify(self, notification: IncidentNotification) -> None:
        """Deliver one notification. Must return quickly; may raise on failure."""


class NullNotifier:
    def notify(self, notification: IncidentNotification) -> None:
        return None


class LogNotifier:
    """Writes notifications to the local service log only."""

    def notify(self, notification: IncidentNotification) -> None:
        log.info("incident %s (simulated dispatch): %s", notification.change, asdict(notification))


class RecordingNotifier:
    """Test double that keeps notifications in memory."""

    def __init__(self) -> None:
        self.sent: list[IncidentNotification] = []

    def notify(self, notification: IncidentNotification) -> None:
        self.sent.append(notification)


class FanoutNotifier:
    """Calls every notifier; one failing notifier never stops the others."""

    def __init__(self, notifiers: Iterable[Notifier]) -> None:
        self.notifiers = list(notifiers)

    def notify(self, notification: IncidentNotification) -> None:
        for notifier in self.notifiers:
            try:
                notifier.notify(notification)
            except Exception:  # noqa: BLE001 - best effort by design
                log.exception("notifier %s failed", type(notifier).__name__)

    def close(self, timeout: float = 2.0) -> None:
        for notifier in self.notifiers:
            close = getattr(notifier, "close", None)
            if close:
                close(timeout)


# ---------------------------------------------------------------- ntfy

ENV_URL = "SILENTSOS_NTFY_URL"
ENV_TOPIC = "SILENTSOS_NTFY_TOPIC"
ENV_TOKEN = "SILENTSOS_NTFY_TOKEN"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "data" / "notify.json"

_PRIORITY = {"critical": "5", "standard": "4"}  # ntfy: 5 = max/urgent, 4 = high
_TAGS = {"critical": "rotating_light", "standard": "warning"}


class NtfyConfigError(ValueError):
    pass


@dataclass(frozen=True)
class NtfyConfig:
    url: str  # server base URL, e.g. http://192.168.1.20:8080
    topic: str
    token: Optional[str] = None  # ntfy access token (tk_...), never logged
    timeout_s: float = 3.0  # per HTTP attempt
    max_attempts: int = 3
    backoff_s: float = 1.0  # 1 s, 2 s, ... between attempts
    queue_size: int = 32

    def __post_init__(self) -> None:
        parsed = urllib.parse.urlsplit(self.url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise NtfyConfigError("ntfy url must be http(s)://host[:port]")
        if parsed.query or parsed.fragment or parsed.username or parsed.password:
            raise NtfyConfigError("ntfy url must not contain credentials, a query or a fragment")
        if not self.topic or not all(c.isalnum() or c in "-_" for c in self.topic) or len(self.topic) > 64:
            raise NtfyConfigError("ntfy topic must be 1-64 characters of letters, digits, - or _")
        if self.max_attempts < 1 or self.timeout_s <= 0 or self.queue_size < 1:
            raise NtfyConfigError("ntfy timeout, attempts and queue size must be positive")

    @property
    def endpoint(self) -> str:
        return f"{self.url.rstrip('/')}/{self.topic}"

    def describe(self) -> str:
        """Safe for logs: no token."""
        return f"{self.endpoint} (token {'set' if self.token else 'not set'})"


def load_ntfy_config(
    path: Optional[Path] = DEFAULT_CONFIG_PATH, env: Optional[Mapping[str, str]] = None
) -> Optional[NtfyConfig]:
    """Read the optional JSON file, then let environment variables override it.

    Returns None (phone alerts off) unless both a URL and a topic are set.
    """
    env = os.environ if env is None else env
    values: dict = {}
    if path is not None and Path(path).is_file():
        try:
            values = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise NtfyConfigError(f"cannot read {path}: {exc}") from exc
        if not isinstance(values, dict):
            raise NtfyConfigError(f"{path} must contain a JSON object")
        unknown = set(values) - {"url", "topic", "token", "timeout_s", "max_attempts", "backoff_s"}
        if unknown:
            raise NtfyConfigError(f"unknown keys in {path}: {sorted(unknown)}")
    for key, name in (("url", ENV_URL), ("topic", ENV_TOPIC), ("token", ENV_TOKEN)):
        if env.get(name):
            values[key] = env[name]
    if not values.get("url") or not values.get("topic"):
        return None
    return NtfyConfig(**{k: v for k, v in values.items() if v not in (None, "")})


def format_ntfy_message(n: IncidentNotification) -> tuple[str, str]:
    """Title and body: level, change, location, time, incident id. Nothing else."""
    level = n.level.upper()
    if n.change == "test":
        title = "SilentSOS test notification"
    elif n.change == "upgraded":
        title = f"SilentSOS {level}: incident upgraded"
    else:
        title = f"SilentSOS {level}: assistance requested"
    body = "\n".join(
        (
            f"Level: {n.level} ({n.trigger})",
            f"Location: {n.location}",
            f"Time (UTC): {n.timestamp}",
            f"Incident: {n.incident_id}",
            "Dispatch is simulated: no emergency service was contacted.",
        )
    )
    return title, body


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return None  # never forward the token or the alert to another host


def _build_opener() -> urllib.request.OpenerDirector:
    # ProxyHandler({}) ignores HTTP(S)_PROXY: alerts go straight to the configured server.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


class NtfyDeliveryError(RuntimeError):
    pass


def send_ntfy(
    config: NtfyConfig, notification: IncidentNotification, opener: Optional[urllib.request.OpenerDirector] = None
) -> int:
    """One HTTP POST. Returns the status code; raises NtfyDeliveryError on failure."""
    title, body = format_ntfy_message(notification)
    headers = {
        "Title": title,
        "Priority": _PRIORITY.get(notification.level, "4"),
        "Tags": _TAGS.get(notification.level, "warning"),
        "Content-Type": "text/plain; charset=utf-8",
    }
    if config.token:
        headers["Authorization"] = f"Bearer {config.token}"
    request = urllib.request.Request(config.endpoint, data=body.encode("utf-8"), headers=headers, method="POST")
    try:
        with (opener or _build_opener()).open(request, timeout=config.timeout_s) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        raise NtfyDeliveryError(f"HTTP {exc.code}", exc.code) from None
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise NtfyDeliveryError(f"{type(reason).__name__}: {reason}", None) from None


def _retryable(error: NtfyDeliveryError) -> bool:
    code = error.args[1] if len(error.args) > 1 else None
    return code is None or code == 429 or code >= 500


class NtfyNotifier:
    """Pushes incident metadata to a self-hosted ntfy server from a worker thread.

    ``notify`` never blocks: it enqueues and returns. A full queue drops the
    notification and logs it. Failures are logged and never reach the caller.
    """

    def __init__(
        self,
        config: NtfyConfig,
        sleep: Callable[[float], None] = time.sleep,
        sender: Callable[[NtfyConfig, IncidentNotification], int] = send_ntfy,
    ) -> None:
        self.config = config
        self._sleep = sleep
        self._sender = sender
        self._queue: queue.Queue[Optional[IncidentNotification]] = queue.Queue(maxsize=config.queue_size)
        self.delivered = 0
        self.failed = 0
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, name="ntfy-notifier", daemon=True)
        self._thread.start()

    def notify(self, notification: IncidentNotification) -> None:
        try:
            self._queue.put_nowait(notification)
        except queue.Full:
            self.dropped += 1
            log.error("ntfy queue full: phone alert for incident %s dropped", notification.incident_id)

    def close(self, timeout: float = 2.0) -> None:
        try:
            self._queue.put(None, timeout=timeout)
        except queue.Full:
            return
        self._thread.join(timeout)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            self._deliver(item)

    def _deliver(self, notification: IncidentNotification) -> None:
        for attempt in range(1, self.config.max_attempts + 1):
            try:
                self._sender(self.config, notification)
            except NtfyDeliveryError as exc:
                last_try = attempt == self.config.max_attempts or not _retryable(exc)
                log.warning(
                    "ntfy delivery of incident %s failed (attempt %d/%d): %s",
                    notification.incident_id, attempt, self.config.max_attempts, exc.args[0],
                )
                if last_try:
                    self.failed += 1
                    log.error(
                        "phone alert NOT delivered for incident %s; the incident itself is recorded",
                        notification.incident_id,
                    )
                    return
                self._sleep(self.config.backoff_s * attempt)
            except Exception:  # noqa: BLE001 - never let the worker die
                self.failed += 1
                log.exception("ntfy delivery of incident %s crashed", notification.incident_id)
                return
            else:
                self.delivered += 1
                log.info("phone alert delivered for incident %s", notification.incident_id)
                return
