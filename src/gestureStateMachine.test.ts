import { describe, expect, it } from "vitest";
import {
  DEFAULT_VALIDATION_CONFIG,
  GestureValidationMachine,
  type GestureObservation,
} from "./gestureStateMachine";

const valid = (timestampMs: number, handId = "left-1"): GestureObservation => ({
  timestampMs,
  gestureName: "Open_Palm",
  confidence: 0.95,
  handId,
});

const invalid = (timestampMs: number): GestureObservation => ({
  timestampMs,
  gestureName: null,
  confidence: 0,
  handId: null,
});

const sustain = (
  machine: GestureValidationMachine,
  startMs: number,
  endMs: number,
  handId = "left-1",
) => {
  let result = machine.process(valid(startMs, handId));
  for (let timestampMs = startMs + 100; timestampMs <= endMs; timestampMs += 100) {
    result = machine.process(valid(timestampMs, handId));
  }
  return result;
};

describe("GestureValidationMachine", () => {
  it("confirms one sustained open palm at five seconds", () => {
    const machine = new GestureValidationMachine();
    expect(sustain(machine, 0, 4_900).confirmedNow).toBe(false);
    expect(machine.process(valid(5_000)).confirmedNow).toBe(true);
  });

  it("tolerates a short interruption", () => {
    const machine = new GestureValidationMachine();
    sustain(machine, 0, 2_000);
    machine.process(invalid(2_100));
    machine.process(valid(2_350));
    sustain(machine, 2_450, 4_950);
    expect(machine.process(valid(5_050)).confirmedNow).toBe(true);
  });

  it("resets after an interruption beyond tolerance", () => {
    const machine = new GestureValidationMachine();
    sustain(machine, 0, 1_900);
    machine.process(invalid(2_000));
    expect(machine.process(invalid(2_301)).phase).toBe("idle");
    expect(machine.process(valid(2_400)).elapsedMs).toBe(0);
    expect(sustain(machine, 2_500, 5_000).confirmedNow).toBe(false);
  });

  it("does not accumulate over a stale frame gap", () => {
    const machine = new GestureValidationMachine();
    machine.process(valid(0));
    machine.process(valid(200));
    const afterGap = machine.process(valid(1_000));
    expect(afterGap.elapsedMs).toBe(0);
    expect(sustain(machine, 1_100, 5_900).confirmedNow).toBe(false);
    expect(machine.process(valid(6_000)).confirmedNow).toBe(true);
  });

  it("ignores out-of-order frames", () => {
    const machine = new GestureValidationMachine();
    machine.process(valid(1_000));
    machine.process(valid(1_200));
    const stale = machine.process(valid(1_100));
    expect(stale.elapsedMs).toBe(200);
    expect(stale.confirmedNow).toBe(false);
  });

  it("restarts validation when the hand identity changes", () => {
    const machine = new GestureValidationMachine();
    sustain(machine, 0, 2_000, "hand-a");
    const changed = machine.process(valid(2_100, "hand-b"));
    expect(changed.elapsedMs).toBe(0);
    expect(sustain(machine, 2_200, 5_100, "hand-b").confirmedNow).toBe(false);
  });

  it("prevents duplicates until the gesture is released", () => {
    const machine = new GestureValidationMachine();
    expect(sustain(machine, 0, 5_000).confirmedNow).toBe(true);
    expect(sustain(machine, 5_100, 10_000).confirmedNow).toBe(false);
    expect(sustain(machine, 10_100, 15_000).phase).toBe("awaiting-release");
  });

  it("rearms only after a deliberate release", () => {
    const machine = new GestureValidationMachine();
    sustain(machine, 0, 5_000);
    machine.process(invalid(5_100));
    machine.process(invalid(5_200));
    machine.process(invalid(5_300));
    expect(machine.process(invalid(5_400)).phase).toBe("idle");
    expect(machine.process(valid(5_500)).phase).toBe("validating");
    expect(sustain(machine, 5_600, 10_500).confirmedNow).toBe(true);
  });

  it("enforces the configured confidence threshold", () => {
    const machine = new GestureValidationMachine(DEFAULT_VALIDATION_CONFIG);
    const belowThreshold = { ...valid(0), confidence: 0.79 };
    expect(machine.process(belowThreshold).phase).toBe("idle");
  });
});
