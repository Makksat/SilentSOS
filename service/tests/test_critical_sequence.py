"""Port of src/criticalSequence.test.ts."""

from silentsos_service.core.critical_sequence import CriticalSequenceMachine, CriticalSequenceObservation as Obs


def hold(machine, pose, start_ms, end_ms, hand_id="hand-a"):
    state = machine.process(Obs(start_ms, hand_id, pose))
    for t in range(start_ms + 100, end_ms + 1, 100):
        state = machine.process(Obs(t, hand_id, pose))
    return state


def test_confirms_a_stable_ordered_open_thumb_folded_closed_sequence():
    machine = CriticalSequenceMachine()
    assert hold(machine, "open-palm", 0, 400).stage == "open-palm"
    assert hold(machine, "thumb-folded", 500, 900).stage == "thumb-folded"
    confirmed = False
    completed = machine.process(Obs(1_000, "hand-a", "closed-fist"))
    for t in range(1_100, 1_401, 100):
        completed = machine.process(Obs(t, "hand-a", "closed-fist"))
        confirmed = confirmed or completed.confirmed_now
    assert confirmed
    assert completed.stage == "completed"


def test_never_treats_an_ordinary_closed_fist_as_sufficient():
    state = hold(CriticalSequenceMachine(), "closed-fist", 0, 2_000)
    assert state.stage == "idle"
    assert state.confirmed_now is False


def test_rejects_invalid_order_and_requires_the_same_hand():
    wrong_order = CriticalSequenceMachine()
    hold(wrong_order, "open-palm", 0, 400)
    rejected = hold(wrong_order, "closed-fist", 500, 1_300)
    assert rejected.stage == "idle"
    assert rejected.reset_reason == "thumb-stage-not-observed"

    switched_hand = CriticalSequenceMachine()
    hold(switched_hand, "open-palm", 0, 400, "hand-a")
    switched = switched_hand.process(Obs(500, "hand-b", "thumb-folded"))
    assert switched.stage == "idle"
    assert switched.reset_reason == "hand-changed"


def test_times_out_an_incomplete_sequence():
    machine = CriticalSequenceMachine(350, 1_000, 500)
    hold(machine, "open-palm", 0, 400)
    hold(machine, "open-palm", 500, 1_000)
    timed_out = machine.process(Obs(1_100, "hand-a", "open-palm"))
    assert timed_out.stage == "idle"
    assert timed_out.reset_reason == "sequence-timeout"
