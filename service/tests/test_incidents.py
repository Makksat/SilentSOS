"""Incident log: same create / upgrade / acknowledge / resolve rules as src/main.ts."""

import sqlite3

from silentsos_service.core.incident_priority import iso_to_ms
from silentsos_service.incidents import IncidentStore
from silentsos_service.notifier import RecordingNotifier

T0 = iso_to_ms("2026-12-12T20:00:00.000Z")


class Clock:
    def __init__(self, now_ms=T0):
        self.now_ms = now_ms

    def __call__(self):
        return self.now_ms


def make_store(path=":memory:"):
    clock, notifier = Clock(), RecordingNotifier()
    return IncidentStore(path, notifier=notifier, wall_clock_ms=clock), clock, notifier


def test_standard_incident_has_browser_wire_shape_and_simulated_dispatch():
    store, _, notifier = make_store()
    incident = store.create("standard")
    assert incident.to_wire() == {
        "id": incident.id,
        "timestamp": "2026-12-12T20:00:00.000Z",
        "gesture": "Open Palm",
        "trigger": "gesture",
        "location": "Demo Zone · Station 01",
        "status": "new",
        "dispatch": "simulated",
        "level": "standard",
    }
    assert [n.change for n in notifier.sent] == ["created"]


def test_critical_upgrades_a_recent_standard_incident_within_15_seconds():
    store, clock, notifier = make_store()
    standard = store.create("standard")
    clock.now_ms += 10_000
    upgraded = store.confirm_critical()
    assert upgraded.id == standard.id
    assert upgraded.level == "critical"
    assert upgraded.critical_confirmed_at == "2026-12-12T20:00:10.000Z"
    assert len(store.list()) == 1
    assert [n.change for n in notifier.sent] == ["created", "upgraded"]


def test_critical_creates_a_new_incident_after_the_window_or_when_resolved():
    store, clock, _ = make_store()
    first = store.create("standard")
    clock.now_ms += 15_001
    late = store.confirm_critical()
    assert late.id != first.id and late.level == "critical"

    second = store.create("standard")
    store.resolve(second.id)
    clock.now_ms += 1_000
    after_resolve = store.confirm_critical()
    assert after_resolve.id not in (second.id, late.id)


def test_manual_critical_upgrade_marks_trigger_manual():
    store, clock, _ = make_store()
    standard = store.create("standard")
    clock.now_ms += 1_000
    assert store.confirm_critical("manual").trigger == "manual"
    assert store.get(standard.id).gesture == "Open Palm"
    manual_new = IncidentStore(":memory:", wall_clock_ms=clock).confirm_critical("manual")
    assert manual_new.gesture == "Manual operator trigger" and manual_new.level == "critical"


def test_status_transitions_are_one_way_and_logged():
    store, _, _ = make_store()
    incident = store.create("standard")
    assert store.acknowledge(incident.id).status == "acknowledged"
    assert store.acknowledge(incident.id).status == "acknowledged"
    assert store.resolve(incident.id).status == "resolved"
    assert store.acknowledge(incident.id).status == "resolved"
    assert [kind for kind, _ in store.events(incident.id)] == ["created", "acknowledged", "resolved"]
    assert store.acknowledge("missing") is None


def test_list_is_newest_first_and_bounded():
    store, clock, _ = make_store()
    ids = []
    for _ in range(25):
        ids.append(store.create("standard").id)
        clock.now_ms += 1
    listed = [i.id for i in store.list()]
    assert len(listed) == 20 and listed[0] == ids[-1]


def test_notifier_failure_never_blocks_the_incident():
    class Broken:
        def notify(self, _):
            raise RuntimeError("phone offline")

    store = IncidentStore(":memory:", notifier=Broken())
    assert store.create("critical").level == "critical"


def test_persists_metadata_only_columns(tmp_path):
    path = tmp_path / "incidents.sqlite3"
    store, _, _ = make_store(path)
    store.create("standard")
    store.close()
    db = sqlite3.connect(path)
    columns = {row[1] for row in db.execute("PRAGMA table_info(incidents)")}
    assert columns == {
        "id", "created_at", "trigger", "gesture", "location", "status", "level",
        "critical_confirmed_at", "dispatch", "updated_at",
    }
    assert IncidentStore(path).list()[0].dispatch == "simulated"
