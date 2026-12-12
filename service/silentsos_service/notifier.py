"""Notifier interface for later phone notifications (not implemented in step 1).

A notifier receives incident metadata only (no frames, landmarks or text from
models). Delivery is best effort and must never block or decide an alert.
A later step can add e.g. an ntfy or LAN push notifier behind this interface;
nothing here talks to the network or to emergency services.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Protocol

log = logging.getLogger("silentsos.notifier")


@dataclass(frozen=True)
class IncidentNotification:
    incident_id: str
    change: str  # "created" | "upgraded"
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
