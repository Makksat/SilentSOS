"""SQLite incident log: metadata only.

Never stores frames, landmarks, biometric data or AI-generated text. Dispatch
is always "simulated": nothing here contacts emergency services.
The wire shape matches the browser's `Incident` (src/incidentHistory.ts).
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal, Optional

from .core.incident_priority import IncidentPriorityCandidate, find_upgradeable_standard_incident
from .notifier import IncidentNotification, Notifier, NullNotifier

Level = Literal["standard", "critical"]
Trigger = Literal["gesture", "manual"]
Status = Literal["new", "acknowledged", "resolved"]

LOCATION_LABEL = "Demo Zone · Station 01"
MAX_LISTED = 20

_SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    trigger TEXT NOT NULL CHECK (trigger IN ('gesture', 'manual')),
    gesture TEXT NOT NULL,
    location TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('new', 'acknowledged', 'resolved')),
    level TEXT NOT NULL CHECK (level IN ('standard', 'critical')),
    critical_confirmed_at TEXT,
    dispatch TEXT NOT NULL DEFAULT 'simulated' CHECK (dispatch = 'simulated'),
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS incident_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id TEXT NOT NULL REFERENCES incidents(id),
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS incidents_created_at ON incidents(created_at DESC);
"""


def utc_now_iso(now_ms: float) -> str:
    stamp = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{stamp.microsecond // 1000:03d}Z"


@dataclass(frozen=True)
class Incident:
    id: str
    timestamp: str
    gesture: str
    trigger: Trigger
    location: str
    status: Status
    dispatch: str
    level: Level
    critical_confirmed_at: Optional[str]

    def to_wire(self) -> dict:
        wire = {
            "id": self.id,
            "timestamp": self.timestamp,
            "gesture": self.gesture,
            "trigger": self.trigger,
            "location": self.location,
            "status": self.status,
            "dispatch": self.dispatch,
            "level": self.level,
        }
        if self.critical_confirmed_at:
            wire["criticalConfirmedAt"] = self.critical_confirmed_at
        return wire


class IncidentStore:
    """Thread-safe SQLite store. Use ":memory:" for tests."""

    def __init__(
        self,
        path: str | Path,
        notifier: Optional[Notifier] = None,
        wall_clock_ms: Callable[[], float] = lambda: datetime.now(tz=timezone.utc).timestamp() * 1000,
        location: str = LOCATION_LABEL,
    ) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL" if str(path) != ":memory:" else "PRAGMA journal_mode=MEMORY")
        self._db.executescript(_SCHEMA)
        self._lock = threading.RLock()
        # Serializes whole create/upgrade decisions (engine thread vs operator commands).
        self._decision_lock = threading.Lock()
        self._notifier = notifier or NullNotifier()
        self._clock = wall_clock_ms
        self._location = location

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # Queries -----------------------------------------------------------------
    def list(self, limit: int = MAX_LISTED) -> list[Incident]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, created_at, gesture, trigger, location, status, dispatch, level, critical_confirmed_at "
                "FROM incidents ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [Incident(*row) for row in rows]

    def get(self, incident_id: str) -> Optional[Incident]:
        with self._lock:
            row = self._db.execute(
                "SELECT id, created_at, gesture, trigger, location, status, dispatch, level, critical_confirmed_at "
                "FROM incidents WHERE id = ?",
                (incident_id,),
            ).fetchone()
        return Incident(*row) if row else None

    def events(self, incident_id: str) -> list[tuple[str, str]]:
        with self._lock:
            return [
                (kind, at)
                for kind, at in self._db.execute(
                    "SELECT kind, at FROM incident_events WHERE incident_id = ? ORDER BY seq", (incident_id,)
                )
            ]

    # Commands ----------------------------------------------------------------
    def create(self, level: Level, trigger: Trigger = "gesture") -> Incident:
        with self._decision_lock:
            return self._create(level, trigger)

    def _create(self, level: Level, trigger: Trigger) -> Incident:
        now = utc_now_iso(self._clock())
        incident = Incident(
            id=str(uuid.uuid4()),
            timestamp=now,
            gesture="Manual operator trigger" if trigger == "manual" else "Open Palm",
            trigger=trigger,
            location=self._location,
            status="new",
            dispatch="simulated",
            level=level,
            critical_confirmed_at=now if level == "critical" else None,
        )
        with self._lock:
            self._db.execute("BEGIN")
            self._db.execute(
                "INSERT INTO incidents (id, created_at, gesture, trigger, location, status, level, "
                "critical_confirmed_at, dispatch, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'simulated', ?)",
                (incident.id, now, incident.gesture, trigger, incident.location, "new", level,
                 incident.critical_confirmed_at, now),
            )
            self._log(incident.id, now, "created", f"{level}/{trigger}")
            self._db.execute("COMMIT")
        self._notify(incident, "created")
        return incident

    def confirm_critical(self, trigger: Trigger = "gesture") -> Incident:
        """Upgrade a recent active standard incident (15 s window) or create a critical one.

        Same rule as handleCriticalConfirmation in src/main.ts.
        """
        with self._decision_lock:
            return self._confirm_critical(trigger)

    def _confirm_critical(self, trigger: Trigger) -> Incident:
        now_ms = self._clock()
        with self._lock:
            rows = self._db.execute(
                "SELECT id, created_at, status, level FROM incidents ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (MAX_LISTED,),
            ).fetchall()
        existing_id = find_upgradeable_standard_incident(
            [IncidentPriorityCandidate(*row) for row in rows], now_ms
        )
        if existing_id is None:
            return self._create("critical", trigger)

        now = utc_now_iso(now_ms)
        with self._lock:
            self._db.execute("BEGIN")
            if trigger == "manual":
                self._db.execute(
                    "UPDATE incidents SET level='critical', critical_confirmed_at=?, trigger='manual', updated_at=? "
                    "WHERE id=?",
                    (now, now, existing_id),
                )
            else:
                self._db.execute(
                    "UPDATE incidents SET level='critical', critical_confirmed_at=?, updated_at=? WHERE id=?",
                    (now, now, existing_id),
                )
            self._log(existing_id, now, "upgraded", trigger)
            self._db.execute("COMMIT")
        incident = self.get(existing_id)
        assert incident is not None
        self._notify(incident, "upgraded")
        return incident

    def acknowledge(self, incident_id: str) -> Optional[Incident]:
        return self._transition(incident_id, "acknowledged", allowed_from=("new",))

    def resolve(self, incident_id: str) -> Optional[Incident]:
        return self._transition(incident_id, "resolved", allowed_from=("new", "acknowledged"))

    # Internals ---------------------------------------------------------------
    def _transition(self, incident_id: str, status: Status, allowed_from: tuple[str, ...]) -> Optional[Incident]:
        now = utc_now_iso(self._clock())
        with self._lock:
            self._db.execute("BEGIN")
            placeholders = ",".join("?" for _ in allowed_from)
            changed = self._db.execute(
                f"UPDATE incidents SET status=?, updated_at=? WHERE id=? AND status IN ({placeholders})",
                (status, now, incident_id, *allowed_from),
            ).rowcount
            if changed:
                self._log(incident_id, now, status, None)
            self._db.execute("COMMIT")
        return self.get(incident_id)

    def _log(self, incident_id: str, at: str, kind: str, detail: Optional[str]) -> None:
        self._db.execute(
            "INSERT INTO incident_events (incident_id, at, kind, detail) VALUES (?, ?, ?, ?)",
            (incident_id, at, kind, detail),
        )

    def _notify(self, incident: Incident, change: str) -> None:
        # A notifier failure must never undo or block the incident record.
        try:
            self._notifier.notify(
                IncidentNotification(
                    incident_id=incident.id,
                    change=change,
                    level=incident.level,
                    trigger=incident.trigger,
                    location=incident.location,
                    timestamp=incident.timestamp,
                )
            )
        except Exception:  # noqa: BLE001 - notifier is best effort by design
            logging.getLogger("silentsos.notifier").exception("notifier failed for incident %s", incident.id)

