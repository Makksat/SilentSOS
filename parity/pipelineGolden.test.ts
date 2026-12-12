// Cross-language parity for the Python core service.
//
// Generates seeded random MediaPipe-shaped frame sequences, runs them through
// the browser's TypeScript GestureRecognitionPipeline and compares the output
// with service/tests/fixtures/pipeline_golden.json. The Python test
// service/tests/test_parity_golden.py replays the same inputs through the
// ported pipeline and compares with the same expected outputs.
//
// Regenerate after an intentional behaviour change:
//   UPDATE_GOLDEN=1 npx vitest run parity
// Synthetic hands only; no real landmarks or biometric data.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { GestureRecognitionPipeline, type ProcessedRecognition, type RecognitionResultLike } from "../src/recognitionPipeline";
import { makeHandLandmarks, makeSpreadThumbPalmLandmarks } from "../src/handLandmarkFixtures";
import type { HandLandmark } from "../src/handGeometry";

const GOLDEN_PATH = resolve(dirname(fileURLToPath(import.meta.url)), "../service/tests/fixtures/pipeline_golden.json");
const SCENARIOS = 16;
const FRAMES_PER_SCENARIO = 240;
const SHAPE_COUNT = 64;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const round = (value: number, digits = 4) => Math.round(value * 10 ** digits) / 10 ** digits;

type ShapeKind = "open-palm" | "thumb-folded" | "closed-fist" | "victory" | "spread-thumb";

function buildShapes(random: () => number): Array<{ kind: ShapeKind; points: HandLandmark[] }> {
  const kinds: ShapeKind[] = ["open-palm", "thumb-folded", "closed-fist", "victory", "spread-thumb"];
  const shapes: Array<{ kind: ShapeKind; points: HandLandmark[] }> = [];
  for (let index = 0; index < SHAPE_COUNT; index += 1) {
    const kind = kinds[index % kinds.length]!;
    const mirrored = random() < 0.5;
    const base = kind === "spread-thumb" ? makeSpreadThumbPalmLandmarks(mirrored) : makeHandLandmarks(kind, mirrored);
    // Jitter grows with index so later shapes land near geometry thresholds.
    const jitter = index < kinds.length * 2 ? 0 : 0.01 + random() * 0.08;
    const scale = 0.12 + random() * 0.15; // normalized image units
    shapes.push({
      kind,
      points: base.map((point) => ({
        x: round(point.x * scale + (random() - 0.5) * jitter * scale),
        y: round(point.y * scale + (random() - 0.5) * jitter * scale),
        z: round((point.z ?? 0) * scale + (random() - 0.5) * jitter * scale),
      })),
    });
  }
  return shapes;
}

interface FrameInput {
  t: number;
  // null = no hand in frame
  hand: null | {
    shape: number;
    dx: number;
    dy: number;
    gesture: string;
    score: number;
    handedness: string;
    world: boolean;
  };
  aspect: number;
}

const GESTURES = ["Open_Palm", "Closed_Fist", "None", "Victory", "Thumb_Up", "Pointing_Up"];

function shapesOf(shapes: ReturnType<typeof buildShapes>, kind: ShapeKind): number[] {
  return shapes.flatMap((shape, index) => (shape.kind === kind ? [index] : []));
}

function buildScenario(random: () => number, shapes: ReturnType<typeof buildShapes>): FrameInput[] {
  const frames: FrameInput[] = [];
  let t = Math.floor(random() * 1_000);
  let dx = 0.3 + random() * 0.4;
  let dy = 0.3 + random() * 0.3;
  let handedness = random() < 0.5 ? "Left" : "Right";
  const aspect = random() < 0.7 ? 4 / 3 : 16 / 9;
  const pick = (list: number[]) => list[Math.floor(random() * list.length)]!;

  while (frames.length < FRAMES_PER_SCENARIO) {
    const mode = random();
    let length = 2 + Math.floor(random() * 30);
    let calm = false;
    let kind: ShapeKind | null;
    let gesture: string;
    let scoreBase: number;
    if (mode < 0.3) {
      kind = random() < 0.5 ? "open-palm" : "spread-thumb";
      gesture = random() < 0.85 ? "Open_Palm" : "None";
      scoreBase = 0.45 + random() * 0.5;
      if (random() < 0.6) {
        length = 45 + Math.floor(random() * 30); // long hold: can reach 5 s
        calm = random() < 0.7; // mostly undisturbed timing and tracking
      }
    } else if (mode < 0.45) {
      kind = "thumb-folded";
      gesture = pick([0, 1, 2]) === 0 ? "Open_Palm" : random() < 0.5 ? "None" : "Closed_Fist";
      scoreBase = 0.4 + random() * 0.5;
    } else if (mode < 0.58) {
      kind = "closed-fist";
      gesture = random() < 0.8 ? "Closed_Fist" : "None";
      scoreBase = 0.4 + random() * 0.55;
    } else if (mode < 0.66) {
      kind = "victory";
      gesture = GESTURES[3 + Math.floor(random() * 3)]!;
      scoreBase = 0.5 + random() * 0.45;
    } else if (mode < 0.76) {
      kind = null;
      gesture = "";
      scoreBase = 0;
    } else {
      // Scripted critical sequence attempt.
      const steps: Array<[ShapeKind, string, number]> = [
        ["open-palm", "Open_Palm", 3 + Math.floor(random() * 6)],
        ["thumb-folded", random() < 0.5 ? "Open_Palm" : "Closed_Fist", 2 + Math.floor(random() * 6)],
        ["closed-fist", "Closed_Fist", 2 + Math.floor(random() * 8)],
      ];
      for (const [stepKind, stepGesture, stepLength] of steps) {
        for (let i = 0; i < stepLength && frames.length < FRAMES_PER_SCENARIO; i += 1) {
          t += 90 + Math.floor(random() * 25);
          frames.push({
            t,
            hand: {
              shape: pick(shapesOf(shapes, stepKind)),
              dx: round(dx), dy: round(dy),
              gesture: stepGesture,
              score: round(0.5 + random() * 0.45),
              handedness,
              world: false,
            },
            aspect,
          });
        }
      }
      continue;
    }

    for (let i = 0; i < length && frames.length < FRAMES_PER_SCENARIO; i += 1) {
      const timing = calm ? 1 : random();
      if (timing < 0.03) t += 520 + Math.floor(random() * 400); // stale gap
      else if (timing < 0.05) t -= 30; // out-of-order frame
      else t += 80 + Math.floor(random() * 40);
      if (!calm && random() < 0.03) {
        dx = 0.15 + random() * 0.7; // wrist jump: possible hand change
        dy = 0.2 + random() * 0.5;
      } else {
        dx += (random() - 0.5) * 0.02;
        dy += (random() - 0.5) * 0.02;
      }
      if (random() < (calm ? 0.01 : 0.05)) handedness = handedness === "Left" ? "Right" : "Left";
      if (kind === null || (!calm && random() < 0.04)) {
        frames.push({ t, hand: null, aspect });
        continue;
      }
      frames.push({
        t,
        hand: {
          shape: pick(shapesOf(shapes, kind)),
          dx: round(dx), dy: round(dy),
          gesture,
          score: round(Math.min(0.99, Math.max(0.01, scoreBase + (random() - 0.5) * 0.12))),
          handedness,
          world: random() < 0.2,
        },
        aspect,
      });
    }
  }
  return frames;
}

function toResult(frame: FrameInput, shapes: ReturnType<typeof buildShapes>): RecognitionResultLike {
  if (!frame.hand) return { gestures: [], landmarks: [], handedness: [] };
  const { shape, dx, dy, gesture, score, handedness, world } = frame.hand;
  const points = shapes[shape]!.points;
  const result: RecognitionResultLike = {
    gestures: [[{ categoryName: gesture, score }]],
    landmarks: [points.map((point) => ({ x: point.x + dx, y: point.y + dy, z: point.z }))],
    handedness: [[{ categoryName: handedness }]],
  };
  if (world) result.worldLandmarks = [points.map((point) => ({ x: point.x, y: point.y, z: point.z }))];
  return result;
}

const FIELDS = [
  "phase", "elapsedMs", "progress", "confirmedNow", "smoothedConfidence", "lastResetReason",
  "rawGestureName", "rawConfidence", "rawHandedness", "handId", "handContinuity",
  "geometry.pose", "geometry.confidence", "geometry.fingers", "geometry.available",
  "geometry.thumbToPalmCenter", "geometry.palmScale", "geometry.geometryQuality", "geometry.source",
  "classifierAgreement", "criticalStage", "criticalPreviousStage", "criticalConfirmedNow",
  "criticalStageStabilityMs", "criticalSequenceRemainingMs", "criticalResetReason",
] as const;

// Floats are stored rounded to 1e-9; Python compares with a 1e-7 tolerance.
const num = (value: number | null) => (value === null ? null : round(value, 9));

function summarize(p: ProcessedRecognition) {
  const g = p.geometry;
  return [
    p.phase, num(p.elapsedMs), num(p.progress), p.confirmedNow, num(p.smoothedConfidence), p.lastResetReason,
    p.rawGestureName, num(p.rawConfidence), p.rawHandedness, p.handId, p.handContinuity,
    g.pose, num(g.confidence), [g.fingers.thumb, g.fingers.index, g.fingers.middle, g.fingers.ring, g.fingers.pinky].join(","),
    g.available, num(g.thumbToPalmCenter), num(g.palmScale), num(g.geometryQuality), g.source,
    p.classifierAgreement, p.criticalStage, p.criticalPreviousStage, p.criticalConfirmedNow,
    num(p.criticalStageStabilityMs), num(p.criticalSequenceRemainingMs), p.criticalResetReason,
  ];
}

function generate() {
  const random = mulberry32(20261212);
  const shapes = buildShapes(random);
  const scenarios = Array.from({ length: SCENARIOS }, () => {
    const frames = buildScenario(random, shapes);
    const pipeline = new GestureRecognitionPipeline();
    const expected = frames.map((frame) => summarize(pipeline.processResult(toResult(frame, shapes), frame.t, frame.aspect)));
    return { frames, expected };
  });
  return { version: 1, generator: "parity/pipelineGolden.test.ts", fields: FIELDS, shapes: shapes.map((shape) => shape.points), scenarios };
}

describe("pipeline golden parity (TypeScript side)", () => {
  const golden = generate();

  it("covers both standard and critical confirmations", () => {
    const all = golden.scenarios.flatMap((scenario) => scenario.expected);
    const column = (name: (typeof FIELDS)[number]) => FIELDS.indexOf(name);
    expect(all.filter((entry) => entry[column("confirmedNow")] === true).length).toBeGreaterThan(5);
    expect(all.filter((entry) => entry[column("criticalConfirmedNow")] === true).length).toBeGreaterThan(5);
    expect(new Set(all.map((entry) => entry[column("lastResetReason")])).size).toBeGreaterThan(5);
    expect(new Set(all.map((entry) => entry[column("classifierAgreement")])).size).toBe(5);
  });

  it("matches the committed golden file shared with the Python service", () => {
    if (process.env.UPDATE_GOLDEN === "1" || !existsSync(GOLDEN_PATH)) {
      mkdirSync(dirname(GOLDEN_PATH), { recursive: true });
      writeFileSync(GOLDEN_PATH, `${JSON.stringify(golden)}\n`);
    }
    const committed = JSON.parse(readFileSync(GOLDEN_PATH, "utf8"));
    expect(committed).toEqual(JSON.parse(JSON.stringify(golden)));
  });
});
