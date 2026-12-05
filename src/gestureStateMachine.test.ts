import { describe, expect, it } from "vitest";
import {
  GestureValidationMachine,
  type GestureObservation,
} from "./gestureStateMachine";

const observation = (
  timestampMs: number,
  confidence = 0.9,
  gestureName: string | null = "Open_Palm",
  handId: string | null = "hand-a",
): GestureObservation => ({ timestampMs, gestureName, confidence, handId });

const sustain = (
  machine: GestureValidationMachine,
  startMs: number,
  endMs: number,
  confidence = 0.9,
  handId = "hand-a",
) => {
  let state = machine.process(observation(startMs, confidence, "Open_Palm", handId));
  for (let timestampMs = startMs + 100; timestampMs <= endMs; timestampMs += 100) {
    state = machine.process(observation(timestampMs, confidence, "Open_Palm", handId));
  }
  return state;
};

describe("GestureValidationMachine", () => {
  it("confirms stable high-confidence evidence at five seconds", () => {
    const machine = new GestureValidationMachine();
    expect(sustain(machine, 0, 4_900).confirmedNow).toBe(false);
    expect(machine.process(observation(5_000)).confirmedNow).toBe(true);
  });

  it("continues through realistic open-palm confidence fluctuation", () => {
    const machine = new GestureValidationMachine();
    const confidencePattern = [0.72, 0.68, 0.74, 0.65, 0.71, 0.69, 0.76];
    let confirmed = false;
    for (let frame = 0; frame <= 50; frame += 1) {
      const state = machine.process(observation(frame * 100, confidencePattern[frame % confidencePattern.length]));
      confirmed ||= state.confirmedNow;
    }
    expect(confirmed).toBe(true);
  });

  it("pauses rather than credits brief invalid intervals", () => {
    const machine = new GestureValidationMachine();
    const beforeDrop = sustain(machine, 0, 2_000);
    machine.process(observation(2_100, 0, null, null));
    machine.process(observation(2_200, 0, null, null));
    const resumed = machine.process(observation(2_300, 0.9));
    expect(resumed.elapsedMs).toBe(beforeDrop.elapsedMs);
    expect(resumed.phase).toBe("validating");
  });

  it("uses hysteresis to survive brief low-confidence open-palm frames", () => {
    const machine = new GestureValidationMachine();
    const beforeDrop = sustain(machine, 0, 1_000, 0.75);
    machine.process(observation(1_100, 0.4));
    machine.process(observation(1_200, 0.4));
    machine.process(observation(1_300, 0.75));
    const recovered = machine.process(observation(1_400, 0.75));

    expect(recovered.phase).toBe("validating");
    expect(recovered.elapsedMs).toBeGreaterThanOrEqual(beforeDrop.elapsedMs);
    expect(recovered.elapsedMs).toBeLessThanOrEqual(beforeDrop.elapsedMs + 100);
  });

  it("resets after an interruption reaches 500 ms", () => {
    const machine = new GestureValidationMachine();
    sustain(machine, 0, 2_000);
    machine.process(observation(2_100, 0, null, null));
    for (let timestampMs = 2_200; timestampMs <= 2_600; timestampMs += 100) {
      machine.process(observation(timestampMs, 0, null, null));
    }
    const state = machine.process(observation(2_700, 0.9));
    expect(state.phase).toBe("validating");
    expect(state.elapsedMs).toBe(0);
    expect(state.lastResetReason).toBe("gesture-interrupted");
  });

  it("immediately rejects a confident closed fist or unrelated gesture", () => {
    const machine = new GestureValidationMachine();
    sustain(machine, 0, 2_000);
    const fist = machine.process(observation(2_100, 0.9, "Closed_Fist"));
    expect(fist.phase).toBe("idle");
    expect(fist.elapsedMs).toBe(0);
    expect(fist.lastResetReason).toBe("conflicting-gesture");

    const victory = machine.process(observation(2_200, 0.95, "Victory"));
    expect(victory.phase).toBe("idle");
  });

  it("resets evidence when hand identity changes", () => {
    const machine = new GestureValidationMachine();
    sustain(machine, 0, 2_000, 0.9, "hand-a");
    const changed = machine.process(observation(2_100, 0.9, "Open_Palm", "hand-b"));
    expect(changed.phase).toBe("validating");
    expect(changed.elapsedMs).toBe(0);
    expect(changed.lastResetReason).toBe("hand-changed");
  });

  it("does not accumulate over a stale frame gap", () => {
    const machine = new GestureValidationMachine();
    sustain(machine, 0, 2_000);
    const afterGap = machine.process(observation(2_600));
    expect(afterGap.phase).toBe("validating");
    expect(afterGap.elapsedMs).toBe(0);
    expect(afterGap.lastResetReason).toBe("stale-frame");
  });

  it("ignores out-of-order frames", () => {
    const machine = new GestureValidationMachine();
    machine.process(observation(1_000));
    machine.process(observation(1_100));
    const stale = machine.process(observation(1_050));
    expect(stale.elapsedMs).toBe(100);
    expect(stale.lastResetReason).toBe("out-of-order-frame");
  });

  it("prevents duplicates until release and then rearms", () => {
    const machine = new GestureValidationMachine();
    expect(sustain(machine, 0, 5_000).confirmedNow).toBe(true);
    expect(sustain(machine, 5_100, 7_000).confirmedNow).toBe(false);

    for (let timestampMs = 7_100; timestampMs <= 7_600; timestampMs += 100) {
      machine.process(observation(timestampMs, 0, null, null));
    }
    const rearmed = machine.process(observation(7_700));
    expect(rearmed.phase).toBe("validating");
    expect(rearmed.elapsedMs).toBe(0);
    expect(sustain(machine, 7_800, 12_700).confirmedNow).toBe(true);
  });
});
