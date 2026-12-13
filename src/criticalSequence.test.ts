import { describe, expect, it } from "vitest";
import { CriticalSequenceMachine } from "./criticalSequence";
import type { GeometricHandPose } from "./handGeometry";

const hold = (
  machine: CriticalSequenceMachine,
  pose: GeometricHandPose,
  startMs: number,
  endMs: number,
  handId = "hand-a",
) => {
  let state = machine.process({ timestampMs: startMs, handId, pose });
  for (let timestampMs = startMs + 100; timestampMs <= endMs; timestampMs += 100) {
    state = machine.process({ timestampMs, handId, pose });
  }
  return state;
};

describe("CriticalSequenceMachine", () => {
  it("confirms a stable ordered open, thumb-folded, closed sequence", () => {
    const machine = new CriticalSequenceMachine();
    expect(hold(machine, "open-palm", 0, 400).stage).toBe("open-palm");
    expect(hold(machine, "thumb-folded", 500, 900).stage).toBe("thumb-folded");
    let confirmed = false;
    let completed = machine.process({ timestampMs: 1_000, handId: "hand-a", pose: "closed-fist" });
    for (let timestampMs = 1_100; timestampMs <= 1_400; timestampMs += 100) {
      completed = machine.process({ timestampMs, handId: "hand-a", pose: "closed-fist" });
      confirmed ||= completed.confirmedNow;
    }
    expect(confirmed).toBe(true);
    expect(completed.stage).toBe("completed");
  });

  it("never treats an ordinary closed fist as sufficient", () => {
    const machine = new CriticalSequenceMachine();
    const state = hold(machine, "closed-fist", 0, 2_000);
    expect(state.stage).toBe("idle");
    expect(state.confirmedNow).toBe(false);
  });

  it("rejects invalid order and requires the same hand", () => {
    const wrongOrder = new CriticalSequenceMachine();
    hold(wrongOrder, "open-palm", 0, 400);
    const rejected = hold(wrongOrder, "closed-fist", 500, 1_300);
    expect(rejected.stage).toBe("idle");
    expect(rejected.resetReason).toBe("thumb-stage-not-observed");

    const switchedHand = new CriticalSequenceMachine();
    hold(switchedHand, "open-palm", 0, 400, "hand-a");
    const switched = switchedHand.process({ timestampMs: 500, handId: "hand-b", pose: "thumb-folded" });
    expect(switched.stage).toBe("idle");
    expect(switched.resetReason).toBe("hand-changed");
  });

  it("times out an incomplete sequence", () => {
    const machine = new CriticalSequenceMachine(350, 1_000, 500);
    hold(machine, "open-palm", 0, 400);
    hold(machine, "open-palm", 500, 1_000);
    const timedOut = machine.process({ timestampMs: 1_100, handId: "hand-a", pose: "open-palm" });
    expect(timedOut.stage).toBe("idle");
    expect(timedOut.resetReason).toBe("sequence-timeout");
  });
});
