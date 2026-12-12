import { describe, expect, it } from "vitest";
import {
  classifyHandGeometry,
} from "./handGeometry";
import { makeHandLandmarks, makeSpreadThumbPalmLandmarks } from "./handLandmarkFixtures";

describe("classifyHandGeometry", () => {
  it("recognizes an open palm symmetrically when mirrored and scaled", () => {
    const original = classifyHandGeometry(makeHandLandmarks("open-palm"));
    const mirrored = classifyHandGeometry(makeHandLandmarks("open-palm", true, 1.8));
    expect(original.pose).toBe("open-palm");
    expect(mirrored.pose).toBe("open-palm");
    expect(original.fingers).toEqual(mirrored.fingers);
  });

  it("corrects normalized image coordinates for camera aspect ratio", () => {
    const aspectRatio = 4 / 3;
    const normalizedImage = makeHandLandmarks("open-palm").map((point) => ({
      ...point,
      x: point.x / aspectRatio,
    }));
    const result = classifyHandGeometry(normalizedImage, { imageAspectRatio: aspectRatio });
    expect(result.pose).toBe("open-palm");
    expect(result.source).toBe("image");
  });

  it("recognizes thumb-folded and closed-fist geometry", () => {
    expect(classifyHandGeometry(makeHandLandmarks("thumb-folded")).pose).toBe("thumb-folded");
    expect(classifyHandGeometry(makeHandLandmarks("closed-fist")).pose).toBe("closed-fist");
  });

  it("accepts natural across-palm thumb placement without requiring exact palm center", () => {
    const landmarks = makeHandLandmarks("thumb-folded");
    landmarks[4] = { x: 0.45, y: 0.4, z: 0 };
    const result = classifyHandGeometry(landmarks);
    expect(result.thumbToPalmCenter).toBeGreaterThan(0.7);
    expect(result.pose).toBe("thumb-folded");
  });

  it.each([false, true])(
    "treats a thumb spread beside the index finger as extended (mirrored: %s)",
    (mirrored) => {
      // Real left-palm frames had the spread thumb only 0.83 palm sizes from the
      // palm center, which the distance-only rule classified as folded.
      const result = classifyHandGeometry(makeSpreadThumbPalmLandmarks(mirrored));
      expect(result.thumbToPalmCenter).toBeLessThan(0.95);
      expect(result.fingers.thumb).toBe("extended");
      expect(result.pose).toBe("open-palm");
    },
  );

  it("keeps a flat thumb laid along the index finger as folded", () => {
    const landmarks = makeHandLandmarks("open-palm");
    landmarks[4] = { x: -0.32, y: 0.15, z: 0 };
    expect(classifyHandGeometry(landmarks).pose).toBe("thumb-folded");
  });

  it("does not misclassify a two-finger gesture as an open palm", () => {
    const result = classifyHandGeometry(makeHandLandmarks("victory"));
    expect(result.pose).toBe("uncertain");
    expect(result.fingers.index).toBe("extended");
    expect(result.fingers.ring).toBe("folded");
  });

  it("stays uncertain when the full landmark set is unavailable", () => {
    expect(classifyHandGeometry([{ x: 0, y: 0 }]).available).toBe(false);
    expect(classifyHandGeometry([{ x: 0, y: 0 }]).pose).toBe("uncertain");
  });
});
