from silentsos_service.distress.shadow import ShadowDistress
from silentsos_service.engine import Engine
from silentsos_service.incidents import IncidentStore
from silentsos_service.session_log import SessionRecorder
from silentsos_service.session_protocol import run as run_protocol
from silentsos_service.session_report import analyse, format_summary, load_jsonl
from tests.test_distress_classifier import critical_script, fixture_model
from tests.test_engine_and_server import ScriptedRecognizer, frames


def record(tmp_path, script, start_ms, end_ms, shadow=True):
    recorder = SessionRecorder(tmp_path)
    recorder.open()
    store = IncidentStore(":memory:")
    engine = Engine(ScriptedRecognizer(script), store,
                    shadow=ShadowDistress(fixture_model(), threshold=0.6) if shadow else None, recorder=recorder)
    steps = [s for s in map(engine.step, frames(start_ms, end_ms)) if s]
    recorder.close()
    return recorder.path, steps, store


def test_recording_writes_landmarks_and_state_without_changing_incidents(tmp_path):
    path, steps, store = record(tmp_path, critical_script, 0, 3_500)
    rows = load_jsonl(path)
    assert rows[0]["type"] == "start" and rows[-1]["type"] == "stop"
    framerows = [r for r in rows if r["type"] == "frame"]
    assert len(framerows) == len(steps)
    assert len(framerows[0]["landmarks"]) == 21 and len(framerows[0]["landmarks"][0]) == 3
    assert framerows[0]["shadow"]["pose"] == "open-palm"
    assert set(framerows[0]) == {"type", "wall", "tMs", "aspect", "processed", "landmarks", "shadow", "incident"}
    _, _, rules_only = record(tmp_path / "b", critical_script, 0, 3_500, shadow=False)
    assert [i.level for i in store.list()] == [i.level for i in rules_only.list()] == ["critical"]


def test_recording_is_capped(tmp_path):
    recorder = SessionRecorder(tmp_path, max_lines=5)
    recorder.open()
    for t in range(20):
        recorder.record(t, 1.0, {}, None, None, None)
    recorder.close()
    assert len(load_jsonl(recorder.path)) == 6  # start + 4 frames + stop


def test_broken_recorder_never_breaks_alarms():
    class Broken:
        def open(self):
            raise OSError("disk full")

        def record(self, *args):
            raise OSError("disk full")

        def close(self):
            raise OSError("disk full")

    store = IncidentStore(":memory:")
    engine = Engine(ScriptedRecognizer(critical_script), store, recorder=Broken())
    changes = [s.incident_change for s in map(engine.step, frames(0, 3_500)) if s and s.incident_change]
    assert changes == ["critical"]


def test_protocol_writes_cues_in_order(tmp_path):
    now = [1000.0]

    def sleep(s):
        now[0] += s

    spoken = []
    path = run_protocol(2, ["right", "left"], tmp_path, speak=spoken.append, sleep=sleep, clock=lambda: now[0],
                        negative_s=30)
    cues = load_jsonl(path)
    kinds = [c["kind"] for c in cues]
    assert kinds[0] == "begin" and kinds[-1] == "end"
    assert [(c["hand"], c["rep"]) for c in cues if c["kind"] == "critical"] == [
        ("right", 1), ("right", 2), ("left", 1), ("left", 2)]
    assert kinds.count("pause") == 1 and kinds.count("negative") == 1
    assert all(b["wall"] >= a["wall"] for a, b in zip(cues, cues[1:]))
    assert spoken[1].startswith("right hand, 1") and spoken[2:4] == ["Thumb in.", "Fist."]


def frame(wall, stage="idle", confirmed=False, shadow_confirmed=False, standard=False, hand=True):
    return {
        "type": "frame", "wall": wall, "landmarks": [[0, 0, 0]] * 21 if hand else None,
        "processed": {"criticalStage": stage, "criticalConfirmedNow": confirmed, "confirmedNow": standard,
                      "rawHandedness": "Right" if hand else None, "handId": "h1" if hand else None,
                      "geometry": {"pose": "open-palm"}, "criticalResetReason": "none"},
        "shadow": {"stage": stage, "wouldConfirmNow": shadow_confirmed, "pose": "open-palm", "resetReason": "none"},
    }


def test_report_counts_per_hand_and_false_confirmations():
    cues = [
        {"kind": "begin", "wall": 0, "attemptS": 6.0},
        {"kind": "critical", "wall": 10, "hand": "right", "rep": 1},
        {"kind": "rest", "wall": 16, "hand": "right", "rep": 1},
        {"kind": "critical", "wall": 20, "hand": "right", "rep": 2},
        {"kind": "rest", "wall": 26, "hand": "right", "rep": 2},
        {"kind": "pause", "wall": 30},
        {"kind": "critical", "wall": 50, "hand": "left", "rep": 1},
        {"kind": "rest", "wall": 56, "hand": "left", "rep": 1},
        {"kind": "negative", "wall": 60, "durationS": 30},
        {"kind": "end", "wall": 90},
    ]
    frames_ = [
        frame(11, "open-palm"), frame(12, "completed", confirmed=True, shadow_confirmed=True),
        frame(21, "open-palm"), frame(22, "thumb-folded", shadow_confirmed=True),
        frame(51, "open-palm"),
        frame(65, standard=True), frame(70, shadow_confirmed=True),
        frame(95, confirmed=True),
    ]
    report = analyse(frames_, cues)
    right, left = report["byHand"]["right"], report["byHand"]["left"]
    assert right["rules"]["confirmed"] == 1 and right["rules"]["missRate"] == 0.5
    assert right["rules"]["stoppedAt"] == {"thumb-folded": 1}
    assert right["shadow"]["confirmed"] == 2
    assert left["rules"]["confirmed"] == 0 and left["rules"]["stoppedAt"] == {"open-palm": 1}
    assert report["negative"]["rules_standard"] == 1 and report["negative"]["shadow_critical"] == 1
    assert report["outsideWindows"] == {"rules_critical": 1}
    assert "right: 2 attempts" in format_summary(report)


def test_shadow_accepts_per_pose_thresholds():
    from silentsos_service.distress.shadow import DEFAULT_POSE_THRESHOLDS

    shadow = ShadowDistress(fixture_model())
    assert shadow.thresholds == DEFAULT_POSE_THRESHOLDS and DEFAULT_POSE_THRESHOLDS["thumb-folded"] < 0.8
    assert ShadowDistress(fixture_model(), 0.7).thresholds == {
        "open-palm": 0.7, "thumb-folded": 0.7, "closed-fist": 0.7}
    assert ShadowDistress(fixture_model(), {"closed-fist": 0.9}).thresholds["closed-fist"] == 0.9


def test_replay_reproduces_live_shadow_output(tmp_path, monkeypatch):
    from silentsos_service import session_report

    path, steps, _ = record(tmp_path, critical_script, 0, 3_500)
    rows = load_jsonl(path)
    model = fixture_model()
    monkeypatch.setattr(ShadowDistress, "from_file",
                        classmethod(lambda cls, _path, thresholds: cls(model, thresholds)))
    replayed = session_report.replay_shadow(rows, {"open-palm": 0.6, "thumb-folded": 0.6, "closed-fist": 0.6})
    live = [r["shadow"]["stage"] for r in rows if r["type"] == "frame"]
    again = [r["shadow"]["stage"] for r in replayed if r["type"] == "frame"]
    assert live == again and "completed" in again
