import { describe, expect, it } from "vitest";
import {
  HAND_CONNECTIONS,
  drawHandSkeleton,
  containedVideoRect,
  skeletonIsStale,
  skeletonState,
  toCanvasPoints,
} from "./handSkeleton";

describe("hand skeleton overlay", () => {
  it("connects all 21 MediaPipe hand landmarks with 21 bones", () => {
    expect(HAND_CONNECTIONS).toHaveLength(21);
    const used = new Set(HAND_CONNECTIONS.flat());
    expect([...used].sort((a, b) => a - b)).toEqual(Array.from({ length: 21 }, (_, i) => i));
  });

  it("maps normalized landmarks into a letterboxed object-fit: contain video", () => {
    const rect = containedVideoRect(640, 480, 800, 400);
    expect(rect.width).toBeCloseTo(533.33, 1);
    expect(rect.height).toBe(400);
    expect(rect.x).toBeCloseTo(133.33, 1);
    expect(rect.y).toBe(0);
    const [center, corner] = toCanvasPoints([{ x: 0.5, y: 0.5 }, { x: 1, y: 1 }], rect);
    expect(center).toEqual({ x: 400, y: 200 });
    expect(corner?.x).toBeCloseTo(666.67, 1);
    expect(corner?.y).toBe(400);
  });

  it("returns an empty rectangle before the video has dimensions", () => {
    expect(containedVideoRect(0, 0, 800, 400)).toEqual({ x: 0, y: 0, width: 0, height: 0 });
  });

  it("colors the skeleton by recognition state", () => {
    expect(skeletonState({ phase: "idle", criticalStage: "idle" })).toBe("detected");
    expect(skeletonState({ phase: "validating", criticalStage: "open-palm" })).toBe("counting");
    expect(skeletonState({ phase: "awaiting-release", criticalStage: "idle" })).toBe("confirmed");
    expect(skeletonState({ phase: "validating", criticalStage: "thumb-folded" })).toBe("critical");
    expect(skeletonState({ phase: "idle", criticalStage: "completed" })).toBe("critical");
  });

  it("treats an overlay older than its frame budget as stale so it never outlives the hand", () => {
    // Regression (live check 2026-12-12): a skeleton stayed on the live video while
    // inference was paused/throttled and diagnostics already said "No detection".
    expect(skeletonIsStale(null, 1_000)).toBe(false);
    expect(skeletonIsStale(1_000, 1_250)).toBe(false);
    expect(skeletonIsStale(1_000, 1_301)).toBe(true);
    expect(skeletonIsStale(1_000, 1_600, 700)).toBe(false);
  });

  it("hides the overlay layer itself when there is no hand, not only its pixels", () => {
    // Regression (live check in Firefox, 2026-12-12): with "No detection" on every
    // message the last skeleton stayed visible; clearRect alone did not repaint.
    (globalThis as { window?: unknown }).window ??= { devicePixelRatio: 1 };
    const calls: string[] = [];
    const context = new Proxy({}, {
      get: (_target, name) => (typeof name === "string" && !["lineWidth", "lineCap", "strokeStyle", "fillStyle"].includes(name)
        ? () => calls.push(name)
        : undefined),
      set: () => true,
    });
    const canvas = {
      clientWidth: 800, clientHeight: 400, width: 800, height: 400,
      style: { visibility: "" },
      getContext: () => context,
    } as unknown as HTMLCanvasElement;
    const hand = Array.from({ length: 21 }, (_, i) => ({ x: i / 21, y: 0.5 }));

    drawHandSkeleton(canvas, { videoWidth: 640, videoHeight: 480 }, hand, "counting");
    expect(canvas.style.visibility).toBe("visible");
    expect(calls).toContain("stroke");

    calls.length = 0;
    drawHandSkeleton(canvas, { videoWidth: 640, videoHeight: 480 }, null, "detected");
    expect(calls).toEqual(["clearRect"]);
    expect(canvas.style.visibility).toBe("hidden");
  });
});
