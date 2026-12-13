import { describe, expect, it } from "vitest";
import {
  GestureRecognitionPipeline,
  type RecognitionResultLike,
} from "./recognitionPipeline";
import { makeHandLandmarks, makeSpreadThumbPalmLandmarks } from "./handLandmarkFixtures";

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

const landmarkResult = (
  pose: "open-palm" | "thumb-folded" | "closed-fist" | "victory",
  gestureName: string,
  confidence: number,
  mirrored = false,
  handedness = "Left",
): RecognitionResultLike => ({
  gestures: [[{ categoryName: gestureName, score: confidence }]],
  landmarks: [makeHandLandmarks(pose, mirrored)],
  handedness: [[{ categoryName: handedness }]],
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

  it("does not use a handedness-label flip as hand identity during normal movement", () => {
    const pipeline = new GestureRecognitionPipeline();
    pipeline.processResult(result("Open_Palm", 0.8, 0.2, "Left"), 0);
    const moved = pipeline.processResult(result("Open_Palm", 0.8, 0.5, "Right"), 100);

    expect(moved.handContinuity).toBe("continued");
    expect(moved.elapsedMs).toBe(100);
  });

  it("prefers hand-relative world landmarks when MediaPipe provides them", () => {
    const pipeline = new GestureRecognitionPipeline();
    const input = landmarkResult("open-palm", "Open_Palm", 0.5);
    input.worldLandmarks = [makeHandLandmarks("open-palm")];
    const state = pipeline.processResult(input, 0, 4 / 3);

    expect(state.geometry.pose).toBe("open-palm");
    expect(state.geometry.source).toBe("world");
    expect(state.classifierAgreement).toBe("geometry-support");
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

  it("uses strong mirrored geometry to supplement weak open-palm classification", () => {
    const left = new GestureRecognitionPipeline();
    const right = new GestureRecognitionPipeline();
    let leftConfirmed = false;
    let rightConfirmed = false;
    for (let frame = 0; frame <= 50; frame += 1) {
      const timestampMs = frame * 100;
      const leftState = left.processResult(
        landmarkResult("open-palm", "Open_Palm", 0.5, false, "Left"),
        timestampMs,
      );
      const rightState = right.processResult(
        landmarkResult("open-palm", "Open_Palm", 0.5, true, "Right"),
        timestampMs,
      );
      leftConfirmed ||= leftState.confirmedNow;
      rightConfirmed ||= rightState.confirmedNow;
      expect(leftState.classifierAgreement).toBe("geometry-support");
      expect(leftState.elapsedMs).toBe(rightState.elapsedMs);
    }
    expect(leftConfirmed).toBe(true);
    expect(rightConfirmed).toBe(true);
  });

  it("does not let negative geometry supplement an unrelated gesture", () => {
    const pipeline = new GestureRecognitionPipeline();
    const state = pipeline.processResult(landmarkResult("victory", "Victory", 0.9), 0);
    expect(state.geometry.pose).toBe("uncertain");
    expect(state.phase).toBe("idle");
    expect(state.classifierAgreement).toBe("classifier-only");
  });

  it.each([
    { label: "unmirrored", mirrored: false, handedness: "Left" },
    { label: "mirrored", mirrored: true, handedness: "Right" },
  ])(
    "keeps the open-palm countdown when the thumb jitters near the fold threshold ($label hand)",
    ({ mirrored, handedness }) => {
      // Regression: a confident Open_Palm whose thumb geometry alternates between
      // extended and folded every 400 ms used to enter the critical thumb-folded
      // stage, override the standard signal, and reset the countdown repeatedly.
      const pipeline = new GestureRecognitionPipeline();
      let confirmations = 0;
      let maxProgress = 0;
      for (let timestampMs = 0; timestampMs <= 15_000; timestampMs += 100) {
        const pose = Math.floor(timestampMs / 400) % 2 === 0 ? "open-palm" : "thumb-folded";
        const state = pipeline.processResult(
          landmarkResult(pose, "Open_Palm", 0.85, mirrored, handedness),
          timestampMs,
        );
        maxProgress = Math.max(maxProgress, state.progress);
        if (state.confirmedNow) confirmations += 1;
        expect(state.criticalConfirmedNow).toBe(false);
      }
      expect(maxProgress).toBe(1);
      expect(confirmations).toBe(1);
    },
  );

  it.each([false, true])(
    "confirms a weakly classified relaxed palm with a spread thumb (mirrored: %s)",
    (mirrored) => {
      // Live left-hand frames: Open_Palm 0.65-0.67, thumb spread beside the index.
      const pipeline = new GestureRecognitionPipeline();
      let confirmations = 0;
      for (let timestampMs = 0; timestampMs <= 6_000; timestampMs += 100) {
        const state = pipeline.processResult({
          gestures: [[{ categoryName: "Open_Palm", score: 0.67 }]],
          landmarks: [makeSpreadThumbPalmLandmarks(mirrored)],
          handedness: [[{ categoryName: mirrored ? "Right" : "Left" }]],
        }, timestampMs);
        if (state.confirmedNow) confirmations += 1;
      }
      expect(confirmations).toBe(1);
    },
  );

  it.each([false, true])(
    "starts the critical sequence from a relaxed spread-thumb palm (mirrored: %s)",
    (mirrored) => {
      const pipeline = new GestureRecognitionPipeline();
      const frame = (landmarks: ReturnType<typeof makeHandLandmarks>, name: string, score: number) => ({
        gestures: [[{ categoryName: name, score }]],
        landmarks: [landmarks],
        handedness: [[{ categoryName: "Left" }]],
      });
      let timestampMs = 0;
      for (; timestampMs <= 500; timestampMs += 100) {
        pipeline.processResult(frame(makeSpreadThumbPalmLandmarks(mirrored), "Open_Palm", 0.67), timestampMs);
      }
      for (; timestampMs <= 1_000; timestampMs += 100) {
        pipeline.processResult(frame(makeHandLandmarks("thumb-folded", mirrored), "Open_Palm", 0.6), timestampMs);
      }
      let confirmed = false;
      for (; timestampMs <= 1_500; timestampMs += 100) {
        confirmed ||= pipeline.processResult(
          frame(makeHandLandmarks("closed-fist", mirrored), "Closed_Fist", 0.91),
          timestampMs,
        ).criticalConfirmedNow;
      }
      expect(confirmed).toBe(true);
    },
  );

  it.each([
    { label: "Open_Palm", score: 0.56, mirrored: false },
    { label: "Open_Palm", score: 0.56, mirrored: true },
    { label: "None", score: 0.62, mirrored: false },
  ])(
    "confirms a flat palm with the thumb against the fingers held for five seconds ($label, mirrored: $mirrored)",
    ({ label, score, mirrored }) => {
      const pipeline = new GestureRecognitionPipeline();
      let confirmations = 0;
      for (let timestampMs = 0; timestampMs <= 6_000; timestampMs += 100) {
        const state = pipeline.processResult(
          landmarkResult("thumb-folded", label, score, mirrored),
          timestampMs,
        );
        if (state.confirmedNow) confirmations += 1;
        expect(state.criticalConfirmedNow).toBe(false);
      }
      expect(confirmations).toBe(1);
    },
  );

  it("does not confirm a flat palm raised briefly near the face", () => {
    const pipeline = new GestureRecognitionPipeline();
    let confirmations = 0;
    let timestampMs = 0;
    for (let repeat = 0; repeat < 3; repeat += 1) {
      const raisedUntil = timestampMs + 3_000;
      for (; timestampMs <= raisedUntil; timestampMs += 100) {
        if (pipeline.processResult(landmarkResult("thumb-folded", "Open_Palm", 0.56), timestampMs).confirmedNow) {
          confirmations += 1;
        }
      }
      const loweredUntil = timestampMs + 1_000;
      for (; timestampMs <= loweredUntil; timestampMs += 100) {
        if (pipeline.processResult(result(null, 0), timestampMs).confirmedNow) confirmations += 1;
      }
    }
    expect(confirmations).toBe(0);
  });

  it("does not let flat-palm geometry override a confident different gesture", () => {
    const pipeline = new GestureRecognitionPipeline();
    let maxProgress = 0;
    for (let timestampMs = 0; timestampMs <= 6_000; timestampMs += 100) {
      const state = pipeline.processResult(landmarkResult("thumb-folded", "Thumb_Up", 0.8), timestampMs);
      maxProgress = Math.max(maxProgress, state.progress);
    }
    expect(maxProgress).toBe(0);
  });

  it("confirms the full critical sequence but not a standalone closed fist", () => {
    const pipeline = new GestureRecognitionPipeline();
    let timestampMs = 0;
    for (; timestampMs <= 400; timestampMs += 100) {
      pipeline.processResult(landmarkResult("open-palm", "Open_Palm", 0.85), timestampMs);
    }
    for (; timestampMs <= 900; timestampMs += 100) {
      pipeline.processResult(landmarkResult("thumb-folded", "Closed_Fist", 0.85), timestampMs);
    }
    let criticalConfirmed = false;
    for (; timestampMs <= 1_400; timestampMs += 100) {
      const state = pipeline.processResult(
        landmarkResult("closed-fist", "Closed_Fist", 0.9),
        timestampMs,
      );
      criticalConfirmed ||= state.criticalConfirmedNow;
      expect(state.confirmedNow).toBe(false);
    }
    expect(criticalConfirmed).toBe(true);

    const fistOnly = new GestureRecognitionPipeline();
    let falseCritical = false;
    for (let frame = 0; frame <= 20; frame += 1) {
      falseCritical ||= fistOnly.processResult(
        landmarkResult("closed-fist", "Closed_Fist", 0.95),
        frame * 100,
      ).criticalConfirmedNow;
    }
    expect(falseCritical).toBe(false);
  });
});
