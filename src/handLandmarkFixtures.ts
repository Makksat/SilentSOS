import type { HandLandmark } from "./handGeometry";

export function makeHandLandmarks(
  pose: "open-palm" | "thumb-folded" | "closed-fist" | "victory",
  mirrored = false,
  scale = 1,
): HandLandmark[] {
  const points = Array.from({ length: 21 }, () => ({ x: 0, y: 0, z: 0 }));
  points[0] = { x: 0, y: 0.8, z: 0 };
  const fingerStarts = [5, 9, 13, 17];
  const fingerX = [-0.3, -0.1, 0.1, 0.3];
  fingerStarts.forEach((start, fingerIndex) => {
    const x = fingerX[fingerIndex] ?? 0;
    const extended = pose === "open-palm" || pose === "thumb-folded" ||
      (pose === "victory" && fingerIndex < 2);
    points[start] = { x, y: 0.4, z: 0 };
    if (extended) {
      points[start + 1] = { x, y: 0.15, z: 0 };
      points[start + 2] = { x, y: -0.05, z: 0 };
      points[start + 3] = { x, y: -0.25, z: 0 };
    } else {
      const direction = x <= 0 ? 1 : -1;
      points[start + 1] = { x, y: 0.2, z: 0 };
      points[start + 2] = { x: x + direction * 0.15, y: 0.3, z: 0 };
      points[start + 3] = { x: x + direction * 0.2, y: 0.42, z: 0 };
    }
  });

  points[1] = { x: -0.35, y: 0.58, z: 0 };
  points[2] = { x: -0.42, y: 0.48, z: 0 };
  if (pose === "thumb-folded" || pose === "closed-fist") {
    points[3] = { x: -0.16, y: 0.42, z: 0 };
    points[4] = { x: 0, y: 0.4, z: 0 };
  } else {
    points[3] = { x: -0.58, y: 0.32, z: 0 };
    points[4] = { x: -0.75, y: 0.2, z: 0 };
  }

  return points.map((point) => ({
    x: (mirrored ? -point.x : point.x) * scale,
    y: point.y * scale,
    z: (point.z ?? 0) * scale,
  }));
}

// A realistic relaxed open palm: the thumb is spread outward beside the index
// finger but its tip is closer than 0.95 palm sizes to the palm center. The
// longer wrist-to-middle-knuckle distance mirrors real hand proportions.
export function makeSpreadThumbPalmLandmarks(mirrored = false): HandLandmark[] {
  const points = makeHandLandmarks("open-palm");
  points[0] = { x: 0, y: 1.2, z: 0 };
  points[1] = { x: -0.3, y: 0.85, z: 0 };
  points[2] = { x: -0.45, y: 0.65, z: 0 };
  points[3] = { x: -0.55, y: 0.5, z: 0 };
  points[4] = { x: -0.6, y: 0.4, z: 0 };
  return points.map((point) => ({ x: mirrored ? -point.x : point.x, y: point.y, z: point.z ?? 0 }));
}
