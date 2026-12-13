"""ntfy phone alerts: content, retries, failure isolation, config. Uses a fake local HTTP server."""

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from silentsos_service import notify_test
from silentsos_service.incidents import IncidentStore
from silentsos_service.notifier import (
    FanoutNotifier,
    IncidentNotification,
    NtfyConfig,
    NtfyConfigError,
    NtfyNotifier,
    RecordingNotifier,
    load_ntfy_config,
)

TOKEN = "tk_testtoken0123456789"


class FakeNtfy:
    """Records requests; `responses` is a list of status codes to return in order (then 200)."""

    def __init__(self, responses=(), delay_s=0.0):
        self.requests = []
        self.responses = list(responses)
        self.delay_s = delay_s
        self.release = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
                fake.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                if fake.delay_s:
                    fake.release.wait(fake.delay_s)
                code = fake.responses.pop(0) if fake.responses else 200
                self.send_response(code)
                if code in (301, 302, 307):
                    self.send_header("Location", "http://example.invalid/steal")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    servers = []

    def make(**kwargs):
        server = FakeNtfy(**kwargs)
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.close()


def note(level="standard", change="created"):
    return IncidentNotification(
        incident_id="ac13f2fe-1f99-4f35-ad98-af6d018e2ba0", change=change, level=level,
        trigger="gesture", location="Demo Zone · Station 01", timestamp="2026-12-12T21:31:58.549Z",
    )


def config(url, **kwargs):
    kwargs.setdefault("backoff_s", 0.0)
    kwargs.setdefault("timeout_s", 2.0)
    return NtfyConfig(url=url, topic="silentsos-alerts", **kwargs)


def wait_for(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_sends_minimal_metadata_with_priority_tags_and_token(fake):
    server = fake()
    notifier = NtfyNotifier(config(server.url, token=TOKEN))
    notifier.notify(note("critical"))
    assert wait_for(lambda: notifier.delivered == 1)
    notifier.close()
    [req] = server.requests
    headers = {k.lower(): v for k, v in req["headers"].items()}
    assert req["path"] == "/silentsos-alerts"
    assert headers["title"] == "SilentSOS CRITICAL: assistance requested"
    assert headers["priority"] == "5"
    assert headers["tags"] == "rotating_light"
    assert headers["authorization"] == f"Bearer {TOKEN}"
    # No attachment, image, click URL or other extras.
    for extra in ("attach", "x-attach", "filename", "click", "icon", "actions", "email", "call"):
        assert extra not in headers
    assert headers["content-type"].startswith("text/plain")
    body = req["body"]
    assert "Level: critical (gesture)" in body
    assert "Location: Demo Zone · Station 01" in body
    assert "Time (UTC): 2026-12-12T21:31:58.549Z" in body
    assert "Incident: ac13f2fe-1f99-4f35-ad98-af6d018e2ba0" in body
    assert "simulated" in body
    assert len(body.encode()) < 400


def test_standard_and_upgrade_titles_and_no_auth_header_without_token(fake):
    server = fake()
    notifier = NtfyNotifier(config(server.url))
    notifier.notify(note("standard"))
    notifier.notify(note("critical", change="upgraded"))
    assert wait_for(lambda: notifier.delivered == 2)
    notifier.close()
    first, second = ({k.lower(): v for k, v in r["headers"].items()} for r in server.requests)
    assert first["priority"] == "4" and first["tags"] == "warning"
    assert "authorization" not in first
    assert second["title"] == "SilentSOS CRITICAL: incident upgraded"


def test_notify_returns_immediately_while_server_hangs(fake):
    server = fake(delay_s=5.0)
    notifier = NtfyNotifier(config(server.url, timeout_s=5.0))
    store = IncidentStore(":memory:", notifier=notifier)
    started = time.monotonic()
    incident = store.create("standard")
    elapsed = time.monotonic() - started
    assert elapsed < 0.2
    assert store.get(incident.id).status == "new"
    assert wait_for(lambda: len(server.requests) == 1)
    server.release.set()
    assert wait_for(lambda: notifier.delivered == 1)
    notifier.close()


def test_retries_server_errors_then_delivers(fake):
    server = fake(responses=[500, 503])
    sleeps = []
    notifier = NtfyNotifier(config(server.url, backoff_s=1.0), sleep=sleeps.append)
    notifier.notify(note())
    assert wait_for(lambda: notifier.delivered == 1)
    notifier.close()
    assert len(server.requests) == 3
    assert sleeps == [1.0, 2.0]
    assert notifier.failed == 0


def test_rejected_token_is_not_retried_and_never_logged(fake, caplog):
    server = fake(responses=[401])
    notifier = NtfyNotifier(config(server.url, token=TOKEN))
    with caplog.at_level(logging.WARNING, logger="silentsos.notifier"):
        notifier.notify(note())
        assert wait_for(lambda: notifier.failed == 1)
    notifier.close()
    assert len(server.requests) == 1
    assert "HTTP 401" in caplog.text
    assert "NOT delivered" in caplog.text
    assert TOKEN not in caplog.text


def test_redirect_is_not_followed(fake):
    server = fake(responses=[302])
    notifier = NtfyNotifier(config(server.url, token=TOKEN))
    notifier.notify(note())
    assert wait_for(lambda: notifier.failed == 1)
    notifier.close()
    assert len(server.requests) == 1


def test_unreachable_server_never_affects_incident(fake, caplog):
    server = fake()
    url = server.url
    server.close()  # nothing listens there any more
    notifier = NtfyNotifier(config(url, max_attempts=2, timeout_s=0.5))
    recorder = RecordingNotifier()
    store = IncidentStore(":memory:", notifier=FanoutNotifier([notifier, recorder]))
    with caplog.at_level(logging.WARNING, logger="silentsos.notifier"):
        incident = store.create("standard")
        upgraded = store.confirm_critical()
        assert wait_for(lambda: notifier.failed == 2)
    notifier.close()
    assert upgraded.id == incident.id and upgraded.level == "critical"
    assert [n.change for n in recorder.sent] == ["created", "upgraded"]
    assert "NOT delivered" in caplog.text


def test_full_queue_drops_and_logs_without_blocking(fake, caplog):
    server = fake(delay_s=5.0)
    notifier = NtfyNotifier(NtfyConfig(url=server.url, topic="t", queue_size=1, timeout_s=5.0))
    notifier.notify(note())  # taken by the worker, which then hangs on the server
    assert wait_for(lambda: len(server.requests) == 1)
    notifier.notify(note())  # fills the queue
    with caplog.at_level(logging.ERROR, logger="silentsos.notifier"):
        started = time.monotonic()
        notifier.notify(note())  # dropped
        assert time.monotonic() - started < 0.1
    assert notifier.dropped == 1
    assert "dropped" in caplog.text
    server.release.set()
    assert wait_for(lambda: notifier.delivered == 2)
    notifier.close()


def test_proxy_environment_is_ignored(fake, monkeypatch):
    server = fake()
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    notifier = NtfyNotifier(config(server.url))
    notifier.notify(note())
    assert wait_for(lambda: notifier.delivered == 1)
    notifier.close()


def test_fanout_keeps_going_after_a_failing_notifier():
    class Boom:
        def notify(self, n):
            raise RuntimeError("boom")

    recorder = RecordingNotifier()
    FanoutNotifier([Boom(), recorder]).notify(note())
    assert len(recorder.sent) == 1


def test_config_is_off_by_default(tmp_path):
    assert load_ntfy_config(tmp_path / "missing.json", env={}) is None
    assert load_ntfy_config(None, env={"SILENTSOS_NTFY_URL": "http://192.168.1.20:8080"}) is None


def test_config_file_and_env_override(tmp_path):
    path = tmp_path / "notify.json"
    path.write_text(json.dumps({"url": "http://192.168.1.20:8080", "topic": "from-file", "token": "tk_file"}))
    cfg = load_ntfy_config(path, env={})
    assert (cfg.endpoint, cfg.token) == ("http://192.168.1.20:8080/from-file", "tk_file")
    cfg = load_ntfy_config(path, env={"SILENTSOS_NTFY_TOPIC": "from-env", "SILENTSOS_NTFY_TOKEN": "tk_env"})
    assert (cfg.endpoint, cfg.token) == ("http://192.168.1.20:8080/from-env", "tk_env")
    assert "tk_env" not in cfg.describe()


@pytest.mark.parametrize(
    "values",
    [
        {"url": "ftp://host", "topic": "t"},
        {"url": "http://user:pw@host", "topic": "t"},
        {"url": "http://host/?x=1", "topic": "t"},
        {"url": "http://host", "topic": "bad/topic"},
        {"url": "http://host", "topic": "t", "attach": "x"},
    ],
)
def test_config_rejects_unsafe_values(tmp_path, values):
    path = tmp_path / "notify.json"
    path.write_text(json.dumps(values))
    with pytest.raises(NtfyConfigError):
        load_ntfy_config(path, env={})


def test_notify_test_cli_sends_one_marked_test_message(fake, tmp_path, monkeypatch, capsys):
    server = fake()
    path = tmp_path / "notify.json"
    path.write_text(json.dumps({"url": server.url, "topic": "silentsos-alerts"}))
    for name in ("SILENTSOS_NTFY_URL", "SILENTSOS_NTFY_TOPIC", "SILENTSOS_NTFY_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    assert notify_test.main(["--config", str(path)]) == 0
    assert "OK: HTTP 200" in capsys.readouterr().out
    [req] = server.requests
    assert {k.lower(): v for k, v in req["headers"].items()}["title"] == "SilentSOS test notification"
    assert "Incident: test-" in req["body"]


def test_notify_test_cli_reports_off_when_unconfigured(tmp_path, monkeypatch):
    for name in ("SILENTSOS_NTFY_URL", "SILENTSOS_NTFY_TOPIC", "SILENTSOS_NTFY_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    assert notify_test.main(["--config", str(tmp_path / "none.json")]) == 2
