import { describe, expect, it } from "vitest";
import { CalibrationTraceRecorder } from "./calibrationTrace";
import { GestureRecognitionPipeline, type RecognitionResultLike } from "./recognitionPipeline";
import { makeHandLandmarks } from "./handLandmarkFixtures";

describe("CalibrationTraceRecorder", () => {
  it("stores bounded numerical diagnostics without image data", () => {
    const recorder = new CalibrationTraceRecorder(2);
    const pipeline = new GestureRecognitionPipeline();
    const input: RecognitionResultLike = {
      gestures: [[{ categoryName: "Open_Palm", score: 0.68 }]],
      landmarks: [makeHandLandmarks("open-palm")],
      worldLandmarks: [makeHandLandmarks("open-palm")],
      handedness: [[{ categoryName: "Left" }]],
    };

    for (let frame = 0; frame < 3; frame += 1) {
      const state = pipeline.processResult(input, frame * 100, 4 / 3);
      recorder.record(input, state, frame * 100);
    }

    const exported = JSON.parse(recorder.toJson()) as {
      containsImages: boolean;
      entries: Array<{
        classifierAgreement: string;
        validation: { progress: number; smoothedConfidence: number };
      }>;
    };
    expect(exported.containsImages).toBe(false);
    expect(exported.entries[1]?.classifierAgreement).toBe("geometry-support");
    expect(exported.entries[1]?.validation.progress).toBeGreaterThan(0);
    expect(exported.entries[1]?.validation.smoothedConfidence).toBeGreaterThan(0.7);
    expect(exported.entries).toHaveLength(2);
    expect(recorder.toJson()).not.toContain("imageBase64");
  });
});
