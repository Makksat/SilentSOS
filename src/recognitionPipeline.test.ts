import { describe, expect, it } from "vitest";
import {
  GestureRecognitionPipeline,
  type RecognitionResultLike,
} from "./recognitionPipeline";

const result = (
  gestureName: string | null,
  confidence: number,
  wristX = 0.5,
  handedness = "Left",
): RecognitionResultLike => ({
  gestures: gestureName ? [[{ categoryName: gestureName, score: confidence }]] : [],
  landmarks: gestureName ? [[{ x: wristX, y: 0.5 }]] : [],
  handedness: gestureName ? [[{ categoryName: handedness }]] : [],
});

describe("GestureRecognitionPipeline", () => {
  it("maps MediaPipe-shaped output into visible progress and one incident trigger", () => {
    const pipeline = new GestureRecognitionPipeline();
    const confidencePattern = [0.72, 0.69, 0.73, 0.66, 0.71, 0.68];
    let confirmations = 0;
    let lastProgress = 0;

    for (let frame = 0; frame <= 65; frame += 1) {
      const processed = pipeline.processResult(
        result("Open_Palm", confidencePattern[frame % confidencePattern.length] ?? 0.7),
        frame * 100,
      );
      lastProgress = processed.progress;
      if (processed.confirmedNow) confirmations += 1;
    }

    expect(confirmations).toBe(1);
    expect(lastProgress).toBe(1);
  });

  it("exposes raw mapping, smoothing, and hand continuity diagnostics", () => {
    const pipeline = new GestureRecognitionPipeline();
    const first = pipeline.processResult(result("Open_Palm", 0.72), 0);
    const second = pipeline.processResult(result("Open_Palm", 0.68, 0.52), 100);

    expect(first.rawGestureName).toBe("Open_Palm");
    expect(first.rawConfidence).toBe(0.72);
    expect(first.rawHandedness).toBe("Left");
    expect(first.handContinuity).toBe("new");
    expect(second.handContinuity).toBe("continued");
    expect(second.smoothedConfidence).toBeCloseTo(0.706, 3);
    expect(second.elapsedMs).toBe(100);
  });

  it("tolerates a handedness-label flicker when wrist continuity is strong", () => {
    const pipeline = new GestureRecognitionPipeline();
    pipeline.processResult(result("Open_Palm", 0.8, 0.5, "Left"), 0);
    const flicker = pipeline.processResult(result("Open_Palm", 0.8, 0.52, "Right"), 100);

    expect(flicker.handContinuity).toBe("continued");
    expect(flicker.elapsedMs).toBe(100);
  });

  it("confirms mirrored left and right observations symmetrically", () => {
    const leftPipeline = new GestureRecognitionPipeline();
    const rightPipeline = new GestureRecognitionPipeline();
    let leftConfirmations = 0;
    let rightConfirmations = 0;

    for (let frame = 0; frame <= 50; frame += 1) {
      const timestampMs = frame * 100;
      const left = leftPipeline.processResult(result("Open_Palm", 0.76, 0.25, "Left"), timestampMs);
      const right = rightPipeline.processResult(result("Open_Palm", 0.76, 0.75, "Right"), timestampMs);
      if (left.confirmedNow) leftConfirmations += 1;
      if (right.confirmedNow) rightConfirmations += 1;
      expect(left.elapsedMs).toBe(right.elapsedMs);
    }

    expect(leftConfirmations).toBe(1);
    expect(rightConfirmations).toBe(1);
  });

  it("resets when a spatially distinct opposite hand replaces the tracked hand", () => {
    const pipeline = new GestureRecognitionPipeline();
    for (let frame = 0; frame <= 20; frame += 1) {
      pipeline.processResult(result("Open_Palm", 0.8, 0.2, "Left"), frame * 100);
    }
    const switched = pipeline.processResult(result("Open_Palm", 0.8, 0.8, "Right"), 2_100);

    expect(switched.handContinuity).toBe("changed");
    expect(switched.lastResetReason).toBe("hand-changed");
    expect(switched.elapsedMs).toBe(0);
  });

  it("resets integration progress for a confidently recognized closed fist", () => {
    const pipeline = new GestureRecognitionPipeline();
    for (let frame = 0; frame <= 20; frame += 1) {
      pipeline.processResult(result("Open_Palm", 0.8), frame * 100);
    }
    const fist = pipeline.processResult(result("Closed_Fist", 0.92), 2_100);

    expect(fist.phase).toBe("idle");
    expect(fist.elapsedMs).toBe(0);
    expect(fist.lastResetReason).toBe("conflicting-gesture");
  });
});
