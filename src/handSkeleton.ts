import type { ValidationPhase } from "./gestureStateMachine";
import type { CriticalSequenceStage } from "./criticalSequence";

// Visual feedback only: draws the 21 MediaPipe landmarks the model already
// returns. Nothing here influences recognition, and the overlay canvas is never
// part of evidence capture.

export const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

export type SkeletonState = "detected" | "counting" | "confirmed" | "critical";

export const SKELETON_COLORS: Record<SkeletonState, string> = {
  detected: "#e6edf5",
  counting: "#41d6a3",
  confirmed: "#ffbe5c",
  critical: "#ff5b5e",
};

export interface Rect { x: number; y: number; width: number; height: number }

export function containedVideoRect(
  videoWidth: number,
  videoHeight: number,
  boxWidth: number,
  boxHeight: number,
): Rect {
  if (videoWidth <= 0 || videoHeight <= 0 || boxWidth <= 0 || boxHeight <= 0) {
    return { x: 0, y: 0, width: 0, height: 0 };
  }
  const scale = Math.min(boxWidth / videoWidth, boxHeight / videoHeight);
  const width = videoWidth * scale;
  const height = videoHeight * scale;
  return { x: (boxWidth - width) / 2, y: (boxHeight - height) / 2, width, height };
}

export function toCanvasPoints(
  landmarks: ReadonlyArray<{ x: number; y: number }>,
  rect: Rect,
): Array<{ x: number; y: number }> {
  return landmarks.map((point) => ({
    x: rect.x + point.x * rect.width,
    y: rect.y + point.y * rect.height,
  }));
}

// Inference runs every 100 ms; an overlay older than three frames no longer
// describes the live video and must be cleared.
export const SKELETON_MAX_AGE_MS = 300;

export function skeletonIsStale(
  lastDrawnAt: number | null,
  now: number,
  maxAgeMs = SKELETON_MAX_AGE_MS,
): boolean {
  return lastDrawnAt !== null && now - lastDrawnAt > maxAgeMs;
}

export function skeletonState(state: {
  phase: ValidationPhase;
  criticalStage: CriticalSequenceStage;
}): SkeletonState {
  if (state.criticalStage === "thumb-folded" || state.criticalStage === "completed") return "critical";
  if (state.phase === "awaiting-release") return "confirmed";
  if (state.phase === "validating") return "counting";
  return "detected";
}

export function drawHandSkeleton(
  canvas: HTMLCanvasElement,
  video: { videoWidth: number; videoHeight: number },
  landmarks: ReadonlyArray<{ x: number; y: number }> | null,
  state: SkeletonState,
): void {
  const pixelRatio = window.devicePixelRatio || 1;
  const width = Math.round(canvas.clientWidth * pixelRatio);
  const height = Math.round(canvas.clientHeight * pixelRatio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  if (!context) return;
  context.clearRect(0, 0, width, height);
  if (!landmarks || landmarks.length < 21) {
    // Hide the layer too: Firefox was seen keeping the last skeleton on screen
    // after clearRect alone, while every new result said "No detection".
    canvas.style.visibility = "hidden";
    return;
  }
  canvas.style.visibility = "visible";

  const rect = containedVideoRect(video.videoWidth, video.videoHeight, width, height);
  const points = toCanvasPoints(landmarks, rect);
  const color = SKELETON_COLORS[state];
  context.lineWidth = 3 * pixelRatio;
  context.lineCap = "round";
  context.strokeStyle = color;
  context.beginPath();
  for (const [from, to] of HAND_CONNECTIONS) {
    const a = points[from];
    const b = points[to];
    if (!a || !b) continue;
    context.moveTo(a.x, a.y);
    context.lineTo(b.x, b.y);
  }
  context.stroke();
  context.fillStyle = color;
  for (const point of points) {
    context.beginPath();
    context.arc(point.x, point.y, 3.5 * pixelRatio, 0, Math.PI * 2);
    context.fill();
  }
}
