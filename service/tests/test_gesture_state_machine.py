"""Port of src/gestureStateMachine.test.ts (one test per TS case, same inputs)."""

from silentsos_service.core.gesture_state_machine import GestureObservation, GestureValidationMachine


def observation(timestamp_ms, confidence=0.9, gesture_name="Open_Palm", hand_id="hand-a"):
    return GestureObservation(timestamp_ms, gesture_name, confidence, hand_id)


def sustain(machine, start_ms, end_ms, confidence=0.9, hand_id="hand-a"):
    state = machine.process(observation(start_ms, confidence, "Open_Palm", hand_id))
    for t in range(start_ms + 100, end_ms + 1, 100):
        state = machine.process(observation(t, confidence, "Open_Palm", hand_id))
    return state


def test_confirms_stable_high_confidence_evidence_at_five_seconds():
    machine = GestureValidationMachine()
    assert sustain(machine, 0, 4_900).confirmed_now is False
    assert machine.process(observation(5_000)).confirmed_now is True


def test_continues_through_realistic_open_palm_confidence_fluctuation():
    machine = GestureValidationMachine()
    pattern = [0.72, 0.68, 0.74, 0.65, 0.71, 0.69, 0.76]
    confirmed = False
    for frame in range(51):
        confirmed = machine.process(observation(frame * 100, pattern[frame % len(pattern)])).confirmed_now or confirmed
    assert confirmed


def test_pauses_rather_than_credits_brief_invalid_intervals():
    machine = GestureValidationMachine()
    before_drop = sustain(machine, 0, 2_000)
    machine.process(observation(2_100, 0, None, None))
    machine.process(observation(2_200, 0, None, None))
    resumed = machine.process(observation(2_300, 0.9))
    assert resumed.elapsed_ms == before_drop.elapsed_ms
    assert resumed.phase == "validating"


def test_uses_hysteresis_to_survive_brief_low_confidence_open_palm_frames():
    machine = GestureValidationMachine()
    before_drop = sustain(machine, 0, 1_000, 0.75)
    machine.process(observation(1_100, 0.4))
    machine.process(observation(1_200, 0.4))
    machine.process(observation(1_300, 0.75))
    recovered = machine.process(observation(1_400, 0.75))
    assert recovered.phase == "validating"
    assert before_drop.elapsed_ms <= recovered.elapsed_ms <= before_drop.elapsed_ms + 100


def test_resets_after_an_interruption_reaches_500_ms():
    machine = GestureValidationMachine()
    sustain(machine, 0, 2_000)
    machine.process(observation(2_100, 0, None, None))
    for t in range(2_200, 2_601, 100):
        machine.process(observation(t, 0, None, None))
    state = machine.process(observation(2_700, 0.9))
    assert state.phase == "validating"
    assert state.elapsed_ms == 0
    assert state.last_reset_reason == "gesture-interrupted"


def test_immediately_rejects_a_confident_closed_fist_or_unrelated_gesture():
    machine = GestureValidationMachine()
    sustain(machine, 0, 2_000)
    fist = machine.process(observation(2_100, 0.9, "Closed_Fist"))
    assert fist.phase == "idle"
    assert fist.elapsed_ms == 0
    assert fist.last_reset_reason == "conflicting-gesture"
    victory = machine.process(observation(2_200, 0.95, "Victory"))
    assert victory.phase == "idle"


def test_resets_evidence_when_hand_identity_changes():
    machine = GestureValidationMachine()
    sustain(machine, 0, 2_000, 0.9, "hand-a")
    changed = machine.process(observation(2_100, 0.9, "Open_Palm", "hand-b"))
    assert changed.phase == "validating"
    assert changed.elapsed_ms == 0
    assert changed.last_reset_reason == "hand-changed"


def test_does_not_accumulate_over_a_stale_frame_gap():
    machine = GestureValidationMachine()
    sustain(machine, 0, 2_000)
    after_gap = machine.process(observation(2_600))
    assert after_gap.phase == "validating"
    assert after_gap.elapsed_ms == 0
    assert after_gap.last_reset_reason == "stale-frame"


def test_ignores_out_of_order_frames():
    machine = GestureValidationMachine()
    machine.process(observation(1_000))
    machine.process(observation(1_100))
    stale = machine.process(observation(1_050))
    assert stale.elapsed_ms == 100
    assert stale.last_reset_reason == "out-of-order-frame"


def test_prevents_duplicates_until_release_and_then_rearms():
    machine = GestureValidationMachine()
    assert sustain(machine, 0, 5_000).confirmed_now is True
    assert sustain(machine, 5_100, 7_000).confirmed_now is False
    for t in range(7_100, 7_601, 100):
        machine.process(observation(t, 0, None, None))
    rearmed = machine.process(observation(7_700))
    assert rearmed.phase == "validating"
    assert rearmed.elapsed_ms == 0
    assert sustain(machine, 7_800, 12_700).confirmed_now is True
