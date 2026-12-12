"""Critical upgrade window. Port of src/incidentPriority.ts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Optional


@dataclass(frozen=True)
class IncidentPriorityCandidate:
    id: str
    timestamp: str  # ISO 8601
    status: str  # "new" | "acknowledged" | "resolved"
    level: Optional[str] = None  # "standard" | "critical"


def iso_to_ms(timestamp: str) -> float:
    try:
        return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp() * 1000
    except (ValueError, AttributeError):
        return math.nan


def find_upgradeable_standard_incident(
    incidents: Iterable[IncidentPriorityCandidate],
    now_ms: float,
    upgrade_window_ms: float = 15_000,
) -> Optional[str]:
    for incident in incidents:
        timestamp_ms = iso_to_ms(incident.timestamp)
        if (
            (incident.level or "standard") == "standard"
            and incident.status != "resolved"
            and math.isfinite(timestamp_ms)
            and now_ms - timestamp_ms >= 0
            and now_ms - timestamp_ms <= upgrade_window_ms
        ):
            return incident.id
    return None
