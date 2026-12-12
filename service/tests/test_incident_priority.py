"""Port of src/incidentPriority.test.ts."""

from silentsos_service.core.incident_priority import (
    IncidentPriorityCandidate as C,
    find_upgradeable_standard_incident,
    iso_to_ms,
)


def test_selects_a_recent_active_standard_incident_for_critical_upgrade():
    now = iso_to_ms("2026-12-05T12:00:10.000Z")
    assert (
        find_upgradeable_standard_incident([C("standard-1", "2026-12-05T12:00:02.000Z", "acknowledged", "standard")], now)
        == "standard-1"
    )


def test_rejects_resolved_old_future_and_already_critical_incidents():
    now = iso_to_ms("2026-12-05T12:00:20.000Z")
    assert (
        find_upgradeable_standard_incident(
            [
                C("resolved", "2026-12-05T12:00:19.000Z", "resolved"),
                C("old", "2026-12-05T11:59:00.000Z", "new"),
                C("future", "2026-12-05T12:00:21.000Z", "new"),
                C("critical", "2026-12-05T12:00:19.000Z", "new", "critical"),
            ],
            now,
        )
        is None
    )
