export interface HandLandmark {
  x: number;
  y: number;
  z?: number;
}

export type FingerState = "extended" | "folded" | "uncertain";
export type GeometricHandPose = "open-palm" | "thumb-folded" | "closed-fist" | "uncertain";

export interface HandGeometryResult {
  pose: GeometricHandPose;
  confidence: number;
  fingers: {
    thumb: FingerState;
    index: FingerState;
    middle: FingerState;
    ring: FingerState;
    pinky: FingerState;
  };
  available: boolean;
  thumbToPalmCenter: number | null;
  palmScale: number | null;
  geometryQuality: number;
  source: "image" | "world" | "unavailable";
}

const FINGER_LANDMARKS = [
  [5, 6, 7, 8],
  [9, 10, 11, 12],
  [13, 14, 15, 16],
  [17, 18, 19, 20],
] as const;

export function classifyHandGeometry(
  landmarks: readonly HandLandmark[],
  options: { imageAspectRatio?: number; source?: "image" | "world" } = {},
): HandGeometryResult {
  if (landmarks.length < 21 || landmarks.some((point) => !isFinitePoint(point))) {
    return unavailableResult();
  }

  const aspectRatio = options.source === "world"
    ? 1
    : Math.max(0.5, Math.min(2.5, options.imageAspectRatio ?? 1));
  const normalized = landmarks.map((point) => ({
    x: point.x * aspectRatio,
    y: point.y,
    z: point.z,
  }));

  const wrist = normalized[0];
  const middleMcp = normalized[9];
  const indexMcp = normalized[5];
  const pinkyMcp = normalized[17];
  if (!wrist || !middleMcp || !indexMcp || !pinkyMcp) return unavailableResult();

  const palmScale = Math.max(
    distance(wrist, middleMcp),
    distance(indexMcp, pinkyMcp),
    0.0001,
  );
  const states = FINGER_LANDMARKS.map(([mcp, pip, dip, tip]) =>
    classifyFinger(normalized, mcp, pip, dip, tip, palmScale));
  const [index, middle, ring, pinky] = states;
  if (!index || !middle || !ring || !pinky) return unavailableResult();

  const palmCenter = averagePoint([indexMcp, middleMcp, normalized[13]!, pinkyMcp]);
  const thumbTip = normalized[4]!;
  const thumbTipToCenter = distance(thumbTip, palmCenter) / palmScale;
  // Position of the thumb tip along the index-to-pinky knuckle axis: 0 at the
  // index knuckle, 1 at the pinky knuckle, negative outside the index side.
  // Distance alone cannot separate a relaxed thumb spread beside the index
  // finger (real frames: 0.83 palm sizes, lateral -0.54) from one tucked
  // across the palm, so a thumb well outside the index side is extended.
  const thumbLateral = lateralPosition(thumbTip, indexMcp, pinkyMcp);
  const thumb: FingerState =
    thumbTipToCenter >= 1.05 || thumbLateral <= -0.4
      ? "extended"
      : thumbTipToCenter <= 0.95 && thumbLateral >= -0.3
        ? "folded"
        : "uncertain";

  const extendedCount = states.filter((state) => state === "extended").length;
  const foldedCount = states.filter((state) => state === "folded").length;
  const uncertainCount = states.filter((state) => state === "uncertain").length;
  let pose: GeometricHandPose = "uncertain";
  let confidence = Math.max(extendedCount, foldedCount) / 4;
  if (extendedCount >= 3 && foldedCount === 0 && thumb === "folded") {
    pose = "thumb-folded";
    confidence = (extendedCount + (uncertainCount > 0 ? 0.5 : 1)) / 5;
  } else if (extendedCount >= 3 && foldedCount === 0 && thumb !== "folded") {
    pose = "open-palm";
    confidence = (extendedCount + (thumb === "extended" ? 1 : 0.5)) / 5;
  } else if (foldedCount >= 3 && extendedCount === 0) {
    pose = "closed-fist";
    confidence = (foldedCount + (thumb === "folded" ? 1 : 0.5)) / 5;
  }

  return {
    pose,
    confidence,
    fingers: { thumb, index, middle, ring, pinky },
    available: true,
    thumbToPalmCenter: thumbTipToCenter,
    palmScale,
    geometryQuality: confidence,
    source: options.source ?? "image",
  };
}

function classifyFinger(
  landmarks: readonly HandLandmark[],
  mcpIndex: number,
  pipIndex: number,
  dipIndex: number,
  tipIndex: number,
  palmScale: number,
): FingerState {
  const mcp = landmarks[mcpIndex];
  const pip = landmarks[pipIndex];
  const dip = landmarks[dipIndex];
  const tip = landmarks[tipIndex];
  const wrist = landmarks[0];
  if (!mcp || !pip || !dip || !tip || !wrist) return "uncertain";

  const pipAngle = jointAngle(mcp, pip, dip);
  const dipAngle = jointAngle(pip, dip, tip);
  const tipDistance = distance(wrist, tip);
  const pipDistance = distance(wrist, pip);
  if (
    pipAngle >= 150 &&
    dipAngle >= 145 &&
    tipDistance >= pipDistance + 0.3 * palmScale
  ) {
    return "extended";
  }
  if (
    (pipAngle <= 145 || dipAngle <= 140) &&
    tipDistance <= pipDistance + 0.35 * palmScale
  ) {
    return "folded";
  }
  return "uncertain";
}

function lateralPosition(point: HandLandmark, start: HandLandmark, end: HandLandmark): number {
  const axis = vector(start, end);
  const lengthSquared = dot(axis, axis);
  if (lengthSquared <= Number.EPSILON) return 0;
  return dot(vector(start, point), axis) / lengthSquared;
}

function jointAngle(first: HandLandmark, vertex: HandLandmark, third: HandLandmark): number {
  const vectorA = vector(vertex, first);
  const vectorB = vector(vertex, third);
  const denominator = magnitude(vectorA) * magnitude(vectorB);
  if (denominator <= Number.EPSILON) return 0;
  const cosine = clamp(dot(vectorA, vectorB) / denominator, -1, 1);
  return Math.acos(cosine) * 180 / Math.PI;
}

function vector(from: HandLandmark, to: HandLandmark): [number, number, number] {
  return [to.x - from.x, to.y - from.y, (to.z ?? 0) - (from.z ?? 0)];
}

function dot(a: [number, number, number], b: [number, number, number]): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function magnitude(value: [number, number, number]): number {
  return Math.hypot(value[0], value[1], value[2]);
}

function distance(a: HandLandmark, b: HandLandmark): number {
  return Math.hypot(a.x - b.x, a.y - b.y, (a.z ?? 0) - (b.z ?? 0));
}

function averagePoint(points: readonly HandLandmark[]): HandLandmark {
  return {
    x: points.reduce((sum, point) => sum + point.x, 0) / points.length,
    y: points.reduce((sum, point) => sum + point.y, 0) / points.length,
    z: points.reduce((sum, point) => sum + (point.z ?? 0), 0) / points.length,
  };
}

function isFinitePoint(point: HandLandmark): boolean {
  return Number.isFinite(point.x) && Number.isFinite(point.y) &&
    (point.z === undefined || Number.isFinite(point.z));
}

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(maximum, Math.max(minimum, value));
}

function unavailableResult(): HandGeometryResult {
  return {
    pose: "uncertain",
    confidence: 0,
    fingers: {
      thumb: "uncertain",
      index: "uncertain",
      middle: "uncertain",
      ring: "uncertain",
      pinky: "uncertain",
    },
    available: false,
    thumbToPalmCenter: null,
    palmScale: null,
    geometryQuality: 0,
    source: "unavailable",
  };
}
