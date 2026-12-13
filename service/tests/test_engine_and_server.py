"""Engine loop and local API, with a scripted fake recognizer (no camera, no MediaPipe)."""

import asyncio
import json
import socket
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from silentsos_service.capture import Frame
from silentsos_service.engine import Engine
from silentsos_service.incidents import IncidentStore
from silentsos_service.server import Service
from tests.landmark_fixtures import as_dicts, make_hand_landmarks

BLACK = np.zeros((48, 64, 3), np.uint8)


def hand(pose, gesture, score):
    return {
        "gestures": [[{"categoryName": gesture, "score": score}]],
        "landmarks": [[{"x": p["x"] * 0.2 + 0.5, "y": p["y"] * 0.2 + 0.3, "z": p["z"]} for p in as_dicts(make_hand_landmarks(pose))]],
        "worldLandmarks": [],
        "handedness": [[{"categoryName": "Left"}]],
    }


class ScriptedRecognizer:
    def __init__(self, script):
        self.script = script  # callable(timestamp_ms) -> result
        self.calls = 0

    def recognize(self, frame_rgb, timestamp_ms):
        self.calls += 1
        return self.script(timestamp_ms)


def frames(start_ms, end_ms, step=100, first_sequence=1):
    for index, t in enumerate(range(start_ms, end_ms + 1, step)):
        yield Frame(BLACK, t, first_sequence + index)


def test_engine_creates_one_standard_incident_after_five_seconds_of_open_palm():
    store = IncidentStore(":memory:")
    engine = Engine(ScriptedRecognizer(lambda t: hand("open-palm", "Open_Palm", 0.9)), store)
    changes = [step.incident_change for step in map(engine.step, frames(0, 8_000)) if step and step.incident_change]
    assert changes == ["standard"]
    assert [i.level for i in store.list()] == ["standard"]


def test_engine_skips_duplicate_frames():
    recognizer = ScriptedRecognizer(lambda t: hand("open-palm", "Open_Palm", 0.9))
    engine = Engine(recognizer, IncidentStore(":memory:"))
    frame = Frame(BLACK, 100, 7)
    assert engine.step(frame) is not None
    assert engine.step(frame) is None
    assert recognizer.calls == 1


def test_engine_critical_sequence_upgrades_the_recent_standard_incident():
    def script(t):
        if t <= 5_500:
            return hand("open-palm", "Open_Palm", 0.9)
        if t <= 6_000:
            return hand("thumb-folded", "Open_Palm", 0.6)
        return hand("closed-fist", "Closed_Fist", 0.9)

    store = IncidentStore(":memory:")
    engine = Engine(ScriptedRecognizer(script), store)
    changes = [s.incident_change for s in map(engine.step, frames(0, 7_000)) if s and s.incident_change]
    assert changes == ["standard", "critical"]
    incidents = store.list()
    assert len(incidents) == 1 and incidents[0].level == "critical"


class ListSource:
    """Feeds pre-made frames at the engine's cadence."""

    def __init__(self, items):
        self._items = list(items)
        self._index = -1
        self.stopped = False

    def start(self):
        pass

    def latest(self):
        if self._index + 1 < len(self._items):
            self._index += 1
        return self._items[self._index] if self._index >= 0 else None

    @property
    def finished(self):
        return self._index + 1 >= len(self._items)

    def stop(self):
        self.stopped = True


@pytest.fixture
def running_service():
    store = IncidentStore(":memory:")
    recognizer = ScriptedRecognizer(lambda t: hand("open-palm", "Open_Palm", 0.9))
    service = Service(
        engine_factory=lambda emit: Engine(recognizer, store, emit, interval_ms=5),
        source_factory=lambda: ListSource(frames(0, 6_000)),
        incidents=store,
    )
    loop = asyncio.new_event_loop()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    async def main():
        task = asyncio.create_task(service.serve(port=port))
        await asyncio.sleep(10_000)
        task.cancel()

    thread = threading.Thread(target=lambda: loop.run_until_complete(main()), daemon=True)
    thread.start()
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.2)
            break
        except OSError:
            time.sleep(0.05)
    yield service, port, store
    service.engine.stop()


def http_json(url, origin=None):
    request = urllib.request.Request(url, headers={"Origin": origin} if origin else {})
    with urllib.request.urlopen(request, timeout=2) as response:
        return response.status, dict(response.headers), json.loads(response.read())


def test_http_endpoints_and_cors(running_service):
    _, port, store = running_service
    store.create("standard")
    status, headers, body = http_json(f"http://127.0.0.1:{port}/health", origin="http://127.0.0.1:5173")
    assert status == 200 and body["ok"] is True and body["running"] is False
    assert headers.get("Access-Control-Allow-Origin") == "http://127.0.0.1:5173"
    _, headers, incidents = http_json(f"http://127.0.0.1:{port}/incidents", origin="https://evil.example")
    assert "Access-Control-Allow-Origin" not in headers
    assert incidents[0]["dispatch"] == "simulated"
    _, _, metrics = http_json(f"http://127.0.0.1:{port}/metrics")
    assert metrics["process"]["rssMb"] > 0
    with pytest.raises(urllib.error.HTTPError) as missing:
        http_json(f"http://127.0.0.1:{port}/nope")
    assert missing.value.code == 404


def test_websocket_rejects_foreign_origins(running_service):
    _, port, _ = running_service

    async def attempt():
        async with connect(f"ws://127.0.0.1:{port}/ws", origin="https://evil.example"):
            pass

    with pytest.raises(InvalidStatus):
        asyncio.run(attempt())


def test_websocket_session_start_state_incident_and_actions(running_service):
    _, port, _ = running_service

    async def session():
        seen = {"state": 0, "incident_ids": None, "statuses": []}
        async with connect(f"ws://127.0.0.1:{port}/ws", origin="http://localhost:5173") as ws:
            hello = json.loads(await ws.recv())
            assert hello["type"] == "hello" and hello["dispatch"] == "simulated"
            await ws.send(json.dumps({"type": "start"}))
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                message = json.loads(await asyncio.wait_for(ws.recv(), 5))
                if message["type"] == "state":
                    seen["state"] += 1
                    assert set(message["processed"]) >= {"phase", "progress", "criticalStage", "geometry"}
                    assert len(message["landmarks"]) == 21
                elif message["type"] == "status":
                    seen["statuses"].append(message["running"])
                elif message["type"] == "incidents" and message["incidents"]:
                    seen["incident_ids"] = [i["id"] for i in message["incidents"]]
                    break
            assert seen["incident_ids"], "no incident after 5 s of open palm"
            incident_id = seen["incident_ids"][0]
            await ws.send(json.dumps({"type": "incident-action", "id": incident_id, "action": "acknowledge"}))
            while True:
                message = json.loads(await asyncio.wait_for(ws.recv(), 5))
                if message["type"] == "incidents":
                    assert message["incidents"][0]["status"] == "acknowledged"
                    break
            await ws.send(json.dumps({"type": "manual-critical"}))
            while True:
                message = json.loads(await asyncio.wait_for(ws.recv(), 5))
                if message["type"] == "incidents":
                    assert message["incidents"][0]["level"] == "critical"
                    assert message["incidents"][0]["trigger"] == "manual"
                    break
            await ws.send(json.dumps({"type": "stop"}))
        return seen

    seen = asyncio.run(session())
    assert seen["state"] >= 50
    assert True in seen["statuses"]


class Collector:
    def __init__(self):
        self.events = []
        self.done = threading.Event()

    def __call__(self, event):
        self.events.append(event)
        if event["type"] == "status" and not event["running"]:
            self.done.set()


def test_engine_reports_stopped_when_the_source_ends_even_if_it_keeps_a_last_frame():
    collector = Collector()
    engine = Engine(ScriptedRecognizer(lambda t: {"gestures": [], "landmarks": [], "handedness": []}),
                    IncidentStore(":memory:"), collector, interval_ms=1)
    source = ListSource(frames(0, 500))
    engine.start(source)
    assert collector.done.wait(5), "engine kept reporting running after the source finished"
    assert engine.running is False and source.stopped
    assert collector.events[-1]["reason"] == "Frame source finished."


def test_engine_restart_replays_from_timestamp_zero_and_resets_the_recognizer():
    class ResettableRecognizer(ScriptedRecognizer):
        resets = 0

        def reset(self):
            self.resets += 1

    collector = Collector()
    recognizer = ResettableRecognizer(lambda t: hand("open-palm", "Open_Palm", 0.9))
    engine = Engine(recognizer, IncidentStore(":memory:"), collector, interval_ms=1)
    for run in range(2):
        collector.done.clear()
        engine.start(ListSource(frames(0, 300)))
        assert collector.done.wait(5)
    assert recognizer.resets == 2
    assert recognizer.calls == 2 * 4  # every frame of both runs was processed


def test_concurrent_critical_confirmations_upgrade_once():
    # Same rule as the browser: the first confirmation upgrades the recent standard
    # incident; later ones find no standard candidate and create new critical ones.
    store = IncidentStore(":memory:")
    standard = store.create("standard")
    results = []
    threads = [threading.Thread(target=lambda: results.append(store.confirm_critical())) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [kind for kind, _ in store.events(standard.id)] == ["created", "upgraded"]
    assert sum(r.id == standard.id for r in results) == 1
    assert len(store.list()) == 8


def test_start_failure_after_the_client_left_does_not_crash_the_handler():
    """Regression (live check 2026-12-12): camera start failed after the browser had
    disconnected; sending the error raised ConnectionClosedOK out of the handler."""
    from websockets.exceptions import ConnectionClosedOK

    from silentsos_service.capture import CameraError

    class FailingSource(ListSource):
        def start(self):
            raise CameraError("not authorized")

    class ClosedConnection:
        async def send(self, _message):
            raise ConnectionClosedOK(None, None)  # 1005, as in the live log

    store = IncidentStore(":memory:")
    service = Service(
        engine_factory=lambda emit: Engine(ScriptedRecognizer(lambda t: {}), store, emit),
        source_factory=lambda: FailingSource([]),
        incidents=store,
    )
    asyncio.run(service._handle_command(ClosedConnection(), '{"type": "start"}'))
    asyncio.run(service._handle_command(ClosedConnection(), "not json"))
    assert service.engine.running is False
